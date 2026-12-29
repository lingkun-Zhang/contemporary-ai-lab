"""Per-step TV-matched attention interventions, frozen B/S models, validation only."""
import csv
import json
import gzip
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import ROOT, BOS, PAD, EOS, bpe_hash, tokenizer, load_pairs, batch_ids, collate
from .core import objective
from .diagnostics import repeated_phrase
from .attention_lag import adjacent_word
from .final8 import load, OUT as ARCHIVE, SEEDS, dump, digest, read, rows_at
from .inference import generation_stats

OUT=ROOT/"results/closing/perturb"
MODELS=("B","S")
ARMS=("lag","left","right","noise1","noise2","noise3")
DOSES=(.10,.25,.50)
K=len(ARMS)
N=64
RNG=20261225
TOL=3e-6


def freeze():
    old=read(ARCHIVE/"design.json")
    assert digest(ARCHIVE/"design.json")==read(ARCHIVE/"started.json")["design_sha"]
    assert old["seeds"]==list(SEEDS) and old["tokenizer"]==bpe_hash()
    assert old["split_hashes"]["val"]==digest(ROOT/"data/multi30k/val.jsonl")
    plan=dict(models={m+str(s):old["models"][m+str(s)]["weights"] for m in MODELS for s in SEEDS},
              seeds=list(SEEDS),arms=list(ARMS),tv=list(DOSES),batch=N,max_len=N,rng=RNG,
              code=digest(Path(__file__)),val=old["split_hashes"]["val"],tokenizer=bpe_hash(),test_used=False,
              primary="At requested TV 0.25, average extra unsmoothed NLL per target step after step 1 "
              "(include EOS, exclude PAD), each seed weighted equally. Compare S-B extra loss for lag "
              "vs mean of left and right and vs mean of three random draws. Two two-sided paired "
              "exact sign tests with Holm correction. Other results descriptive.",
              matching="TV is half L1. Interpolate from native attention to the previous native row, "
              "one-position left/right shifts retaining mass at boundaries, or 3 Dirichlet(1) draws "
              "over non-PAD source positions including BOS/EOS. Shared random fields across runs. "
              "Each step's TV is min(requested, feasible across 2 models and all 6 arms). "
              "First step unchanged. Report full-dose coverage and the same feasible >=0.5 subset "
              "at all doses, exact-dose rows, plus excluding target EOS. Context L2 is a diagnostic.",
              greedy="Secondary. Decode each path on its own prefix, with matched TV across all "
              "still active arms and models at the same sentence, time and requested dose. "
              "No use of reference tokens or future steps. Compute individual corpus BLEU before "
              "averaging over arms. Nonintervened incremental decoding compared to archived baseline.")
    dest=OUT/"design.json"
    if dest.exists():
        assert read(dest)==plan
    else:
        dump(dest,plan)
    return digest(dest)


def noise(valid,batch):
    """Uniform simplex draws. CPU random field keyed by validation batch, fixed across seeds."""
    rng=torch.Generator(device="cpu").manual_seed(RNG+batch)
    u=torch.rand((3,len(valid),N,valid.size(1)),generator=rng).clamp_min(1.e-20)
    target=-u.log().to(valid.device)*valid[None,:,None,:]
    return target/target.sum(-1,keepdim=True)


def shift(p,valid,left):
    """Move mass by exactly one valid source slot. Reflect no mass across boundaries."""
    z=torch.zeros_like(p[...,:1])
    if left:
        out=torch.cat((p[...,1:],z),-1)
        out[...,0]+=p[...,0]
    else:
        out=torch.cat((z,p[...,:-1]),-1)
        last=valid.sum(-1,keepdim=True)-1
        out.scatter_add_(-1,last,p.gather(-1,last))
    return out*valid


def tv(x,y):
    return (x-y).abs().sum(-1)*.5


def interpolate(p,target,budget,feasible=None):
    d=tv(p,target) if feasible is None else feasible
    weight=(budget/d.clamp_min(1.e-12)).clamp(0.,1.)
    return p+(target-p)*weight.unsqueeze(-1)


def audit(weights,valid,p,dose):
    return torch.stack([(weights.sum(-1)-1).abs().amax(),(-weights).clamp_min(0).amax(),
                        (weights*~valid).abs().amax(),(tv(p,weights)-dose).abs().amax()])


def project(net,query,context):
    fused=torch.tanh(net.fusion(torch.cat((query,context),dim=-1)))
    return F.linear(fused,net.embedding.weight)


def attention(net,query,memory,valid):
    scores=torch.bmm(query,memory.transpose(1,2))*net.multiplier
    return scores.masked_fill(~valid[:,None,:],-torch.inf).softmax(-1)


def original(net,state,prefix):
    memory,initial,valid=state
    hidden=initial.transpose(0,1).contiguous()
    lower,_=net.decoder[0](net._embed(prefix),hidden[:1])
    query,_=net.decoder[1](lower,hidden[1:])
    p=attention(net,query,memory,valid)
    logits=project(net,query,p@memory)
    baseline,expected=net.decode(prefix,state,return_attention=True)
    torch.testing.assert_close(p,expected,rtol=0,atol=0)
    torch.testing.assert_close(logits,baseline,rtol=0,atol=0)
    return query,p,logits


def loss(logits,labels):
    return objective(logits,labels,reduction="none").view_as(labels)


@torch.inference_mode()
def teacher(nets,states,prefix,labels,rand):
    valid=states[0][-1]
    assert torch.equal(valid,states[1][-1]) and prefix.shape==labels.shape
    active=labels.ne(PAD)
    first=torch.arange(prefix.shape[1],device=valid.device)==0
    orig,queries,natives,lag=[],[],[],[]
    for net,st in zip(nets,states):
        q,p,z=original(net,st,prefix)
        orig.append(loss(z,labels))
        queries.append(q)
        natives.append(p)
        lag.append(loss(project(net,q,torch.cat((p[:,:1],p[:,:-1]),1)@st[0]),labels))
        del z
    p=torch.stack(natives)
    mask=valid[None,:,None,:].expand_as(p)
    targets=torch.stack([torch.cat((p[:,:,:1],p[:,:,:-1]),2),shift(p,mask,True),shift(p,mask,False),
                         *[u[None,:,:p.size(2),:].expand_as(p) for u in rand]],1)
    dist=tv(p[:,None],targets)
    cap=dist.amin((0,1)).masked_fill(first,0.)
    results=dict(label=labels[active],first=first.expand_as(active)[active],cap=cap[active],
                 baseline=torch.stack(orig)[:,active],full_lag=torch.stack(lag)[:,active])
    errors=[]
    for d in DOSES:
        dose=cap.clamp_max(d)
        changed=interpolate(p[:,None],targets,dose,dist)
        errors.append(audit(changed,mask[:,None],p[:,None],dose))
        for mi,(net,st,q) in enumerate(zip(nets,states,queries)):
            ctx0=p[mi]@st[0]
            costs,ctx,relative=[],[],[]
            for a in range(K):
                ctx1=changed[mi,a]@st[0]
                costs.append(loss(project(net,q,ctx1),labels)[active])
                change=(ctx1-ctx0).norm(dim=-1)
                ctx.append(change[active])
                relative.append((change/ctx0.norm(dim=-1).clamp_min(1e-9))[active])
            tag=f"{mi}_{int(100*d)}"
            results[tag+"_loss"]=torch.stack(costs)
            results[tag+"_ctx"]=torch.stack(ctx)
            results[tag+"_relative"]=torch.stack(relative)
    return {k:t.cpu().numpy() for k,t in results.items()},torch.stack(errors).amax(0)


def expand(x,h):
    return x.unsqueeze(0).expand(h,*x.shape).flatten(0,1).contiguous()


def greedy_targets(p,previous,rand,valid):
    # [2 models, doses, arms, batch, sources]
    two,doses,_,b,w=p.shape
    mask=valid[None,None,:,:].expand(two,doses,b,w)
    return torch.stack([previous[:,:,0],shift(p[:,:,1],mask,True),shift(p[:,:,2],mask,False),
                        *(u[None,None].expand(two,doses,b,w) for u in rand)],2)


@torch.inference_mode()
def greedy(nets,states,rand):
    """Synchronous, causal greedy paths. No teacher data used in this function."""
    valid=states[0][-1]
    dev=valid.device
    b,w=valid.shape
    levels=len(DOSES)
    h=levels*K+1  # last path is the unmodified control
    prev_id=torch.full((2,h,b),BOS,dtype=torch.long,device=dev)
    live=torch.ones_like(prev_id,dtype=torch.bool)
    req=torch.tensor(DOSES,device=dev)[:,None]
    memory=[expand(st[0],h) for st in states]
    hidden=[expand(st[1],h).transpose(0,1).contiguous() for st in states]
    masks=expand(valid,h)
    output=[]
    amounts=torch.zeros((2,h-1,b),device=dev)
    counts=torch.zeros_like(amounts)
    errors=[]
    for step in range(N):
        queries,natives=[],[]
        for i,net in enumerate(nets):
            z=net._embed(prev_id[i].reshape(-1,1))
            lower,lo=net.decoder[0](z,hidden[i][:1])
            q,hi=net.decoder[1](lower,hidden[i][1:])
            hidden[i]=torch.cat((lo,hi))
            queries.append(q)
            natives.append(attention(net,q,memory[i],masks).reshape(h,b,w))
        all_p=torch.stack(natives)
        p=all_p[:,:-1].reshape(2,levels,K,b,w)
        if step>0:
            target=greedy_targets(p,previous,rand[:,:,step],valid)
            dist=tv(p,target)
            active=live[:,:-1].reshape(2,levels,K,b)
            cap=dist.masked_fill(~active,1.).amin((0,2))
            dose=torch.minimum(req,cap)[None,:,None,:]*active
            mixed=interpolate(p,target,dose,dist)
            errors.append(audit(mixed,valid,p,dose))
            amounts+=dose.flatten(1,2)
            counts+=active.flatten(1,2)
            used=torch.cat((mixed.flatten(1,2),all_p[:,-1:]),1)
        else:
            used=all_p
        previous=p
        ids=[]
        for i,net in enumerate(nets):
            ctx=torch.bmm(used[i].reshape(-1,1,w),memory[i])
            logits=project(net,queries[i],ctx).view(h,b,-1)
            logits[:,:,[BOS,PAD]]=-torch.inf
            ids.append(logits.argmax(-1))
        prev_id=torch.stack(ids).masked_fill(~live,PAD)
        output.append(prev_id)
        live=live & prev_id.ne(EOS)
        if not live.any():
            break
    return (torch.stack(output,-1).cpu().tolist(),amounts.sum(-1).cpu().numpy(),
            counts.sum(-1).cpu().numpy(),torch.stack(errors).amax(0))


def unpack(tokens,sp,line):
    end=EOS in tokens
    ids=tokens[:tokens.index(EOS)] if end else tokens
    return dict(line=line,hypothesis=sp.decode(ids),tokens=len(ids),ended=end)


def run(seed,sp,pairs,device,design):
    dst=OUT/f"s{seed}"
    dst.mkdir(exist_ok=True)
    marker=dst/"complete.json"
    if marker.exists():
        done=read(marker)
        assert done["design"]==design and all(digest(dst/p)==h for p,h in done["files"].items())
        return
    nets=[load(v,seed,device)[0] for v in MODELS]
    assert all(not m.training and m.width==448 for m in nets)
    runs={v:v+str(seed) for v in MODELS}
    n=K*len(DOSES)
    outputs=[[[] for _ in range(n+1)] for _ in MODELS]
    total_tv,steps=np.zeros((2,n)),np.zeros((2,n))
    teacher_data=[]
    errors=[]
    for batch,ids in enumerate(batch_ids(pairs,N)):
        src,pre,labels=collate(pairs,ids,device)
        states=[net.encode(src) for net in nets]
        rand=noise(states[0][-1],batch)
        record,error=teacher(nets,states,pre,labels,rand)
        teacher_data.append(record)
        errors.append(error)
        generated,a,c,error=greedy(nets,states,rand)
        errors.append(error)
        total_tv+=a
        steps+=c
        for i in range(2):
            for j in range(n+1):
                outputs[i][j].extend(unpack(t,sp,pairs[k].line) for t,k in zip(generated[i][j],ids,strict=True))
    err=torch.stack(errors).amax(0).tolist()
    assert max(err)<TOL,err
    arrays={k:np.concatenate([r[k] for r in teacher_data],axis=-1) for k in teacher_data[0]}
    assert all(np.isfinite(r).all() for r in arrays.values())
    assert len(arrays["label"])==sum(len(r.target)-1 for r in pairs)
    assert arrays["first"].sum()==len(pairs)
    metrics=[]
    with gzip.open(dst/"greedy.jsonl.gz","wt",encoding="utf8") as f:
        for i,v in enumerate(MODELS):
            run=runs[v]
            record=read(ARCHIVE/"lag"/run/"complete.json")["records"]
            for key,tag in (("original","baseline"),("one_step_lag","full_lag")):
                reference,=[r for r in record if r["condition"]==key]
                assert abs(arrays[tag][i].mean(dtype=np.float64)-reference["val_nll"])<1e-5
            old=rows_at(ARCHIVE/"val"/run/"greedy")
            mismatches=sum(item['hypothesis']!=r['hypothesis'] for item,r in zip(outputs[i][-1],old,strict=True))
            assert mismatches<=2,(run,mismatches)
            for j,rows in enumerate(outputs[i]):
                assert [r['line'] for r in rows]==list(range(1,len(pairs)+1))
                tag=dict(variant=v,seed=seed,dose=DOSES[j//K] if j<n else 0,arm=ARMS[j%K] if j<n else "native")
                scored=generation_stats([dict(**r,reference=p.en) for p,r in zip(pairs,rows,strict=True)])
                metrics.append(dict(**tag,**scored,tv=total_tv[i,j]/steps[i,j] if j<n else 0.,
                                    adjacent=fmean_bool(rows,adjacent_word),repeat=fmean_bool(rows,repeated_phrase),
                                    replay_mismatches=mismatches if j==n else 0))
                for r in rows:
                    f.write(json.dumps(dict(**r,**tag),ensure_ascii=False)+"\n")
    np.savez_compressed(dst/"tokens.npz",**arrays)
    dump(dst/"metrics.json",metrics)
    dump(marker,dict(seed=seed,design=design,errors=err,files={
        k:digest(dst/k) for k in ("metrics.json","tokens.npz","greedy.jsonl.gz")}))


def fmean_bool(rows,fn):
    return sum(bool(fn(r['hypothesis'])) for r in rows)/len(rows)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    plan=freeze()
    sp=tokenizer()
    pairs=load_pairs(sp,"val")
    assert max(len(p.target)-1 for p in pairs)<=N and len(pairs)==1014
    for seed in SEEDS:
        request=OUT.parent/"pause.request"
        if request.exists():
            request.replace(OUT.parent/"pause.done")
            raise SystemExit(75)
        run(seed,sp,pairs,torch.device("cuda"),plan)
        print(time.strftime("%H:%M:%S"),seed,"verified",flush=True)


if __name__=="__main__":
    main()
