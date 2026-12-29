"""Exploratory context norm control, separate from the two pre-specified TV tests."""
from pathlib import Path

import numpy as np
import torch

from . import closing_perturb as cp
from .closing_summary import collapse, reduce_seeds, effects, csv_rows
from .final8 import save_csv, read, dump, digest

OUT=cp.OUT.parent/"context"
MODES=("absolute","relative")
TV_MAX=.25


def match(base,displacement,mode):
    """Shorten each ray to the smallest feasible L2 change at this target step."""
    if mode not in MODES:
        raise ValueError(mode)
    unit=base.norm(dim=-1).clamp_min(1e-9) if mode=="relative" else torch.ones_like(base[...,0])
    radii=displacement.norm(dim=-1)/unit
    common=radii.amin((0,1))
    fraction=(common/radii.clamp_min(1e-12)).clamp(0.,1.)
    moved=base+fraction.unsqueeze(-1)*displacement
    actual=(moved-base).norm(dim=-1)/unit
    return moved,fraction,actual,(actual-common).abs().amax()


@torch.inference_mode()
def batch_eval(nets,pairs,ids,batch):
    src,pre,y=cp.collate(pairs,ids,torch.device("cuda"))
    valid=y.ne(cp.PAD)
    states=[net.encode(src) for net in nets]
    mask=states[0][-1]
    rand=cp.noise(mask,batch)
    q,base,changes,cap=[],[],[],[]
    orig=[]
    targets=[]
    for model,state in zip(nets,states):
        query,p,z=cp.original(model,state,pre)
        orig.append(cp.loss(z,y)[valid])
        del z
        q.append(query[valid])
        base.append((p@state[0])[valid])
        keep=mask[:,None,:].expand_as(p)
        alt=[torch.cat((p[:,:1],p[:,:-1]),1),cp.shift(p,keep,True),cp.shift(p,keep,False),
             *(u[:,:p.size(1)] for u in rand)]
        dist=cp.tv(p[None],torch.stack(alt))
        cap.append(dist.amin(0))
        targets.append((p,alt,dist))
    budget=torch.stack(cap).amin(0).clamp_max(TV_MAX)
    assert (budget[:,0]==0).all()
    for mi,(p,alt,dist) in enumerate(targets):
        moves=[]
        for j,target in enumerate(alt):
            att=cp.interpolate(p,target,budget,dist[j])
            moves.append((att@states[mi][0])[valid]-base[mi])
        changes.append(torch.stack(moves))
    base=torch.stack(base).unsqueeze(1)
    changes=torch.stack(changes)
    cols={"baseline":torch.stack(orig),"label":y[valid],"tv":budget[valid],
          "original_l2":changes.norm(dim=-1)}
    for mode in MODES:
        moved,ratio,measured,error=match(base,changes,mode)
        assert float(error)<5e-6,(mode,float(error))
        cols[mode+"_error"]=error.view(1)
        cols[mode+"_norm"]=measured
        cols[mode+"_tv"]=ratio*budget[valid]
        for i,model in enumerate(nets):
            cols[f"{mode}_{i}_loss"]=torch.stack([
                cp.loss(cp.project(model,q[i].unsqueeze(0),a.unsqueeze(0)),y[valid].unsqueeze(0))[0]
                for a in moved[i]])
    return {k:x.cpu().numpy() for k,x in cols.items()}


def run(seed,pairs,plan):
    folder=cp.OUT/f"s{seed}"
    assert read(folder/"complete.json")["files"]["tokens.npz"]==digest(folder/"tokens.npz")
    saved=OUT/f"s{seed}.npz"
    marker=OUT/f"s{seed}.json"
    if marker.exists():
        state=read(marker)
        assert state["plan"]==plan and state["cache"]==digest(saved)
    else:
        nets=[cp.load(m,seed,torch.device("cuda"))[0] for m in cp.MODELS]
        batches=[batch_eval(nets,pairs,ids,b) for b,ids in enumerate(cp.batch_ids(pairs,cp.N))]
        data={k:np.concatenate([part[k] for part in batches],axis=-1) for k in batches[0]}
        np.savez_compressed(saved,**data)
    results=[]
    errors=[]
    with np.load(folder/"tokens.npz") as ref,np.load(saved) as data:
        score=~ref["first"]
        assert score.sum()==14637 and np.array_equal(ref["label"],data["label"])
        np.testing.assert_allclose(data["baseline"],ref["baseline"],rtol=0,atol=1e-5)
        np.testing.assert_allclose(data["tv"],np.minimum(TV_MAX,ref["cap"]),rtol=0,atol=2e-6)
        for i,v in enumerate(cp.MODELS):
            np.testing.assert_allclose(data["original_l2"][i],ref[f"{i}_25_ctx"],rtol=0,atol=5e-6)
            for mode in MODES:
                error=float(data[mode+"_error"].max())
                errors.append(error)
                norm=data[mode+"_norm"][i]
                tv=data[mode+"_tv"][i]
                delta=data[f"{mode}_{i}_loss"].astype(float)-ref["baseline"][i]
                assert error<5e-6 and np.isfinite(delta).all()
                assert np.max(np.abs(delta[:,~score]))<1e-4
                for j,a in enumerate(cp.ARMS):
                    results.append(dict(sample=mode,seed=seed,variant=v,dose=TV_MAX,arm=a,
                                        matched_norm=float(norm[j,score].mean(dtype=float)),
                                        tv=float(tv[j,score].mean(dtype=float)),
                                        delta_nll=float(delta[j,score].mean())))
    if not marker.exists():
        dump(marker,dict(plan=plan,cache=digest(saved),max_error=max(errors)))
    return results,max(errors)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    tv_design=cp.freeze()
    assert read(cp.OUT/"audit.json")["design"]==tv_design
    plan=dict(upstream=tv_design,code=digest(Path(__file__)),tv_ceiling=TV_MAX,test_used=False,
              seeds=list(cp.SEEDS),modes=list(MODES),post_hoc=True,
              method="Validation only. Teacher forcing. Keep original TV directions. For each target "
                     "step shrink all 12 changes in context to the shared minimum L2 norm, or the "
                     "shared minimum L2 norm divided by each native context norm. This gives two "
                     "alternative controls, each replacing exact TV matching. Include EOS, exclude "
                     "PAD and the unchanged first token. No additional significance tests.")
    dest=OUT/"design.json"
    if dest.exists():
        assert read(dest)==plan
    else:
        dump(dest,plan)
    pairs=cp.load_pairs(cp.tokenizer(),"val")
    rows=[]
    errors=[]
    for seed in cp.SEEDS:
        stop=OUT.parent/"pause.request"
        if stop.exists():
            stop.replace(OUT.parent/"pause.done")
            raise SystemExit(75)
        part,err=run(seed,pairs,digest(dest))
        rows.extend(part)
        errors.append(err)
        print(seed,"verified",flush=True)
    data=collapse(rows)
    existing=[dict(sample="all",variant=r["variant"],dose=TV_MAX,arm=r["arm"],
                   seed=int(r["seed"]),delta_nll=float(r["delta_nll"]))
              for r in csv_rows(cp.OUT/"teacher_seed.csv") if r["sample"]=="all" and r["dose"]=="0.25"]
    comparisons=effects(existing+data,[])
    save_csv(OUT/"by_seed.csv",data)
    save_csv(OUT/"summary.csv",reduce_seeds(data))
    save_csv(OUT/"effects.csv",comparisons)
    dump(OUT/"audit.json",dict(design=digest(dest),max_error=max(errors),steps=14637,test_used=False,
                               hashes={p.name:digest(p) for p in OUT.glob("*.csv")}))
    for r in comparisons:
        if r["term"].startswith("lag-"):
            print(r["sample"],r["term"],round(r["gap_S_minus_B"],6),r["pos"])


if __name__=="__main__":
    main()
