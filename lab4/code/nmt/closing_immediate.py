"""Single-step interventions on identical gold prefixes. Validation split only."""
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
import torch

from . import closing_perturb as cp
from . import closing_context as cc
from .final8 import digest, read, dump, save_csv

OUT=cp.OUT.parent/"immediate"
MODES=("tv10","tv25","tv50","absolute","relative")
ARMS=cp.ARMS
KEYS=("native",)+tuple(f"{mode}_{a}" for mode in MODES for a in ARMS)
TESTS=(("S","native"),("S","spatial"),("S","random"),("S-B","spatial"),("S-B","random"))


def eligible(a,b,c):
    return bool(re.fullmatch("▁[a-zA-Z]+",a) and re.fullmatch("▁[a-zA-Z]+",b)
                and a.casefold()!=b.casefold() and (c.startswith("▁") or c=="<eos>"))


def positions(pairs,sp):
    rows=[]
    offset=0
    for pair in pairs:
        ids=pair.target.tolist()
        pieces=["<eos>" if i==cp.EOS else sp.id_to_piece(i) for i in ids]
        for t in range(1,len(ids)-2):
            if eligible(*pieces[t:t+3]):
                rows.append(dict(line=pair.line,step=t+1,flat=offset+t,prev=ids[t],gold=ids[t+1],
                                 previous=pieces[t][1:],correct=pieces[t+1][1:],
                                 prefix=sp.decode(ids[1:t+1])))
        offset+=len(ids)-1
    return rows


def freeze(pairs,sp):
    assert cp.freeze()==read(cc.OUT/"design.json")["upstream"]
    assert digest(Path(cc.__file__))==read(cc.OUT/"design.json")["code"]
    assert read(cc.OUT/"audit.json")["design"]==digest(cc.OUT/"design.json")
    rows=positions(pairs,sp)
    assert len(rows)==8695 and len({r["line"] for r in rows})==1012
    assert len({r["flat"] for r in rows})==len(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/"positions.csv").exists():
        import csv
        with (OUT/"positions.csv").open(encoding="utf8",newline="") as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows]
    else:
        save_csv(OUT/"positions.csv",rows)
    design=dict(seeds=list(cp.SEEDS),models=list(cp.MODELS),order=list(KEYS),positions=digest(OUT/"positions.csv"),
                n=len(rows),sentences=1012,upstream=digest(cc.OUT/"design.json"),test_used=False,
                script=digest(Path(__file__)),primary_tests=[list(t) for t in TESTS],
                cohort="Gold adjacent words are distinct ignoring case, each one whole ASCII alphabetic "
                       "SentencePiece with initial U+2581. Next piece starts another word or is EOS. "
                       "Lookahead used only for eligibility. Position is 1-based output step.",
                design="Hold original German source and gold English history fixed. Only intervene on "
                       "the current source read. Unmodified GRU hidden states in every condition. "
                       "Use previous native read, one-slot left/right, three fixed Dirichlet draws. "
                       "TV limits 0.10, 0.25, 0.50 and two context-length controls derived from 0.25 "
                       "as defined in upstream. Preserve the original batches and random fields.",
                primary="Mean immediate probability of the exact previous word-start BPE, PAD and BOS "
                        "excluded, EOS allowed, TV <= .25. Within each seed pool positions equally, "
                        "average left/right and random replicates within controls. For the five specified "
                        "tests compare lag minus control in S, or the same contrast in S minus B. "
                        "Use two-sided exact sign tests, dropping ties, Holm adjustment over five. "
                        "Exploratory follow-up on existing validation set. All other outcomes descriptive.",
                outcomes="Also measure top-1 switches among previously non-repeat positions, correct minus "
                         "repeat probability, conditioning repeat on a non-gold token, case-fold sensitivity, "
                         "and exact previous BPE followed by new-word marker or EOS. For the latter, force "
                         "the previous BPE then resume native attention for exactly one step. Under these "
                         "GRUs the intervened context never enters the hidden transition. Strict word boundary "
                         "omits punctuation continuations. No free-running prefixes.")
    dest=OUT/"design.json"
    if dest.exists():
        assert read(dest)==design
    else:
        dump(dest,design)
    return rows,digest(dest)


def tables(sp,device):
    tokens=[sp.id_to_piece(i) for i in range(sp.vocab_size())]
    choices=defaultdict(list)
    for i,tok in enumerate(tokens):
        choices[tok.casefold()].append(i)
    n=max(map(len,choices.values()))
    groups=[]
    for tok in tokens:
        ix=choices[tok.casefold()]
        groups.append(ix+[cp.PAD]*(n-len(ix)))
    return (torch.tensor(groups,device=device),
            torch.tensor([t.startswith("▁") or i==cp.EOS for i,t in enumerate(tokens)],device=device))


def permitted(z):
    z=z.float().clone()
    z[:,[cp.PAD,cp.BOS]]=-torch.inf
    return z


def measure(z,previous,gold,aliases):
    """Raw NLL for replay. All other predictions use the generation mask."""
    row=torch.arange(len(gold),device=z.device)
    raw=torch.nn.functional.cross_entropy(z,gold,reduction="none")
    safe=permitted(z)
    probs=safe.softmax(-1)
    top=safe.argmax(-1)
    folded=probs.gather(1,aliases[previous]).sum(-1)
    safe[row,gold]=-torch.inf
    conditional=safe.softmax(-1)[row,previous]
    return dict(repeat=probs[row,previous],correct=probs[row,gold],folded=folded,
                conditional=conditional,top=top.int(),raw_nll=raw)


def continuation(net,state,pre,where,previous,boundary):
    """Full-prefix native replay, including one forced copy. No incremental kernel."""
    b,t=where
    scores=[]
    # Keep the same batch size and padded length as in teacher forcing. Stop reading
    # reference tokens at t; append a copy of pre[t] and pad the suffix.
    for group in torch.arange(len(b),device=b.device).split(len(pre)):
        n=len(group)
        if n<len(pre):
            group=torch.cat((group,group[-1:].expand(len(pre)-n)))
        rows=b[group]
        end=t[group]+1
        pos=torch.arange(pre.size(1),device=b.device)
        post=pre[rows].masked_fill(pos[None]>=end[:,None],cp.PAD)
        idx=torch.arange(len(post),device=b.device)
        post[idx,end]=previous[group]
        assert end.max()<pre.size(1)
        states=tuple(x[rows] for x in state)
        scores.append(net.decode(post,states)[idx,end][:n])
    z=permitted(torch.cat(scores))
    return z.softmax(-1)[:,boundary].sum(-1),boundary[z.argmax(-1)]

@torch.inference_mode()
def probe(nets,src,pre,y,chosen,batch,aliases,boundary):
    """Batch indices are unchanged from the archived TV and context experiments."""
    sel=chosen.nonzero(as_tuple=True)
    b,t=sel
    previous=pre[sel]
    gold=y[sel]
    assert (t>0).all() and (previous==y[b,t-1]).all() and (previous!=gold).all()
    states=[net.encode(src) for net in nets]
    valid=states[0][-1]
    assert torch.equal(valid,states[1][-1])
    rand=cp.noise(valid,batch)
    queries,base,natives,targets,dist=[],[],[],[],[]
    measures=[[],[]]
    boundaries,stops=[],[]
    for i,(net,state) in enumerate(zip(nets,states)):
        q,p,z=cp.original(net,state,pre)
        measures[i].append(measure(z[sel],previous,gold,aliases))
        del z
        pnext,stop=continuation(net,state,pre,sel,previous,boundary)
        boundaries.append(pnext)
        stops.append(stop)
        queries.append(q[sel])
        base.append((p@state[0])[sel])
        mask=valid[:,None,:].expand_as(p)
        alternatives=torch.stack([torch.cat([p[:,:1],p[:,:-1]],1),cp.shift(p,mask,True),
                                  cp.shift(p,mask,False),*(u[:,:p.size(1)] for u in rand)])
        assert torch.equal(alternatives[0,b,t],p[b,t-1])
        natives.append(p)
        targets.append(alternatives)
        dist.append(cp.tv(p[None],alternatives))
    cap=torch.stack(dist).amin((0,1))
    base=torch.stack(base)[:,None]
    norms,amounts,checks=[],[],[]
    for mode in MODES:
        if mode.startswith("tv"):
            dose=cap.clamp_max(int(mode[2:])/100.)
            moves=[]
            for i,(p,state) in enumerate(zip(natives,states)):
                w=cp.interpolate(p[None],targets[i],dose,dist[i])
                checks.append(cp.audit(w,valid[None,:,None,:],p[None],dose))
                moves.append(torch.stack([(a@state[0])[sel] for a in w]))
            ctx=torch.stack(moves)
            amt=dose[sel].expand(2,len(ARMS),-1)
            norm=(ctx-base).norm(dim=-1)
            if mode=="tv25":
                direction=ctx-base
                saved=amt
        else:
            ctx,fraction,norm,err=cc.match(base,direction,mode)
            assert float(err)<5e-6
            amt=saved*fraction
        norms.append(norm)
        amounts.append(amt)
        for i,net in enumerate(nets):
            for a in ctx[i]:
                z=cp.project(net,queries[i],a)
                measures[i].append(measure(z,previous,gold,aliases))
                del z
    data=dict(prev=previous,gold=gold,cap=cap[sel],stop_prob=torch.stack(boundaries),
              stop_top=torch.stack(stops),size=torch.stack(norms),tv=torch.stack(amounts))
    for k in measures[0][0]:
        data[k]=torch.stack([torch.stack([r[k] for r in group]) for group in measures])
    assert data["repeat"].size(1)==len(KEYS)
    return {k:x.cpu().numpy() for k,x in data.items()},torch.stack(checks).amax(0)


def verify_arrays(seed,rows,data):
    idx=np.array([r["flat"] for r in rows])
    assert all(np.isfinite(x).all() for x in data.values())
    assert all(np.array_equal(data[key],[r[key] for r in rows]) for key in ("prev","gold"))
    for k in ("repeat","correct","folded","conditional","stop_prob"):
        assert (data[k]>=0).all() and (data[k]<=1.000002).all()
    assert (data["folded"]+1e-7>=data["repeat"]).all()
    assert not np.isin(data["top"],[cp.PAD,cp.BOS]).any()
    old=cp.OUT/f"s{seed}"
    ctxfile=cc.OUT/f"s{seed}.npz"
    assert digest(old/"tokens.npz")==read(old/"complete.json")["files"]["tokens.npz"]
    assert digest(ctxfile)==read(cc.OUT/f"s{seed}.json")["cache"]
    with np.load(old/"tokens.npz") as ref,np.load(ctxfile) as c:
        assert np.array_equal(data["gold"],ref["label"][idx])
        assert np.array_equal(data["prev"],ref["label"][idx-1])
        np.testing.assert_allclose(data["cap"],ref["cap"][idx],atol=2e-6,rtol=0)
        expected=[ref["baseline"][:,None,idx]]
        for j,m in enumerate(MODES):
            if m.startswith("tv"):
                d=m[2:]
                expected.append(np.stack([ref[f"{i}_{d}_loss"][:,idx] for i in range(2)]))
                size=np.stack([ref[f"{i}_{d}_ctx"][:,idx] for i in range(2)])
                tv=np.broadcast_to(np.minimum(ref["cap"][idx],int(d)/100.),size.shape)
            else:
                expected.append(np.stack([c[f"{m}_{i}_loss"][:,idx] for i in range(2)]))
                size=c[m+"_norm"][:,:,idx]
                tv=c[m+"_tv"][:,:,idx]
            np.testing.assert_allclose(data["size"][j],size,atol=5e-6,rtol=0)
            np.testing.assert_allclose(data["tv"][j],tv,atol=5e-6,rtol=0)
        err=float(np.max(np.abs(np.concatenate(expected,axis=1)-data["raw_nll"])))
        assert err<1e-4,err
    return err


@torch.inference_mode()
def run(seed,pairs,rows,plan,tables_on_gpu):
    marker=OUT/f"s{seed}.json"
    f=OUT/f"s{seed}.npz"
    if marker.exists():
        done=read(marker)
        assert done["plan"]==plan and done["sha"]==digest(f)
        return
    device=torch.device("cuda")
    nets=[cp.load(model,seed,device)[0] for model in cp.MODELS]
    assert all(not net.training for net in nets)
    flags=torch.zeros((len(pairs),cp.N),dtype=torch.bool)
    for r in rows:
        flags[r["line"]-1,r["step"]-1]=True
    chunks,checks=[],[]
    for batch,ids in enumerate(cp.batch_ids(pairs,cp.N)):
        src,pre,y=cp.collate(pairs,ids,device)
        mask=flags[ids,:y.shape[1]].to(device)
        data,err=probe(nets,src,pre,y,mask,batch,*tables_on_gpu)
        chunks.append(data)
        checks.append(err)
    errs=torch.stack(checks).amax(0).tolist()
    assert max(errs)<cp.TOL
    arrays={k:np.concatenate([r[k] for r in chunks],axis=-1) for k in chunks[0]}
    replay=verify_arrays(seed,rows,arrays)
    np.savez_compressed(f,**arrays)
    dump(marker,dict(plan=plan,seed=seed,sha=digest(f),errors=errs,nll_replay_max=replay))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    sp=cp.tokenizer()
    pairs=cp.load_pairs(sp,"val")
    rows,plan=freeze(pairs,sp)
    lookup=tables(sp,torch.device("cuda"))
    for seed in cp.SEEDS:
        stop=OUT.parent/"pause.request"
        if stop.exists():
            stop.replace(OUT.parent/"pause.done")
            raise SystemExit(75)
        run(seed,pairs,rows,plan,lookup)
        print(time.strftime("%H:%M:%S"),seed,"verified",flush=True)


if __name__=="__main__":
    main()
