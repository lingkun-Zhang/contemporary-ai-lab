"""Single-decision restoration and induction during free translation. Validation only."""
import csv
import gzip
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from . import closing_perturb as cp
from .final8 import digest,read,dump
from .data import BOS,EOS,PAD

BASE=cp.OUT.parent
OUT=BASE/"restore"
L=cp.DOSES.index(.25)
K=cp.K
J=L*K
H=K*len(cp.DOSES)+1
N=cp.N
MODELS=cp.MODELS
SEEDS=cp.SEEDS
WORD=re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
CELLS=("NN","ND","DN","DD","observed_DD")


def csvrows(file):
    with file.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def freeze():
    upstream=cp.freeze()
    source=BASE/"new_lag_repetitions.csv"
    assert read(BASE/"events_audit.json")["output"][source.name]==digest(source)
    assert read(cp.OUT/"audit.json")["design"]==upstream
    assert K==6 and cp.ARMS[0]=="lag" and J==6 and H==19
    plan=dict(seeds=list(SEEDS),variants=list(MODELS),val_only=True,test_used=False,
              script=digest(Path(__file__)),upstream=upstream,previous_events=digest(source),
              cells=list(CELLS),tv_limit=.25,
              replay="Same 19 synchronized paths, same full validation order, weights, BPE, noise "
                     "and batch size as upstream. Compare native and delayed text, counts and EOS "
                     "for every sentence. Use generated token IDs, never re-encode translations.",
              target="For each previously recorded new lag repetition, locate the BPE "
                     "that starts the second word of the first adjacent pair, casefolded as upstream. "
                     "Use the observed delayed history. Only at this step replace the read with the "
                     "native one, then greedily continue with lag, holding the other synchronized "
                     "paths fixed and recomputing feasibility for the changed path. Report loss of the "
                     "first repeated word at its lexical slot, strict replacement with a different word, "
                     "early termination and freedom from any adjacent repeat separately. Oracle analysis, "
                     "not an implementable decoding improvement. Also report all lag repeats.",
              induction="At each step after the first where both trajectories are still active, apply "
                        "one step of lag on a native prefix, greedy native continuation. Dose is the "
                        "observed lag TV capped at the native prefix's feasible TV. On originally clean "
                        "native and reference sentences count new adjacent word pairs starting their "
                        "second word on that decision. Count decisions and distinct seed-line pairs.",
              matrix="N=normal, D=lag. First letter is actual generated history. Second is current read. "
                     "Within each model use identical sentence/step and shared feasible dose on both histories. "
                     "Require a single alphabetic word-start BPE immediately before t in both and room for "
                     "one follow-up. Record probability, argmax and a strict repeat (copy of previous ID "
                     "followed by new word or EOS under the same one-step native lookahead). No reference "
                     "prefix. Restored outcome on selected events uses actual DD, not dose reduced for matrix. "
                     "Counts over seed-line pairs, matrix rates averaged across eight seeds. "
                     "Two exploratory two-sided sign tests on S strict repeat rates, ND-NN and DD-DN, "
                     "Holm across two. Other comparisons descriptive.")
    dest=OUT/"design.json"
    if dest.exists():
        assert read(dest)==plan
    else:
        dump(dest,plan)
    return digest(dest)


def lexical(text):
    return [x.group() for x in WORD.finditer(text.casefold())]


def first_pair(text):
    words=lexical(text)
    return next((j for j in range(1,len(words)) if words[j]==words[j-1]),None)


def token_at(sp,ids,word_index):
    """Find the token responsible for the first character of the specified word."""
    text=sp.decode(ids).casefold()
    target=list(WORD.finditer(text))[word_index].start()
    for t in range(len(ids)):
        end=sp.decode(ids[:t+1]).casefold()
        if len(end)>target:
            assert text.startswith(end)
            return t
    raise AssertionError("Word not found")


def lookup(sp,device):
    w=[sp.id_to_piece(i) for i in range(sp.vocab_size())]
    return (torch.tensor([bool(re.fullmatch("▁[A-Za-z]+",x)) for x in w],device=device),
            torch.tensor([x.startswith("▁") or i==EOS for i,x in enumerate(w)],device=device))


def advance(net,last,h):
    lo,h0=net.decoder[0](net._embed(last[:,None]),h[:1])
    q,h1=net.decoder[1](lo,h[1:])
    return torch.cat((h0,h1)),q


def score(net,q,p,mem):
    z=cp.project(net,q,torch.bmm(p[:,None],mem))[:,0]
    z[:,[PAD,BOS]]=-torch.inf
    return z


@torch.inference_mode()
def replay(nets,states,rand,look):
    """Factual paths follow cp.greedy exactly. The four diagnostic reads never feed back."""
    valid=states[0][-1]
    assert torch.equal(valid,states[1][-1])
    dev=valid.device
    b,w=valid.shape
    req=torch.tensor(cp.DOSES,device=dev)[:,None]
    prev_id=torch.full((2,H,b),BOS,dtype=torch.long,device=dev)
    live=torch.ones_like(prev_id,dtype=torch.bool)
    memory=[cp.expand(st[0],H) for st in states]
    hidden=[cp.expand(st[1],H).transpose(0,1).contiguous() for st in states]
    masks=cp.expand(valid,H)
    heads=[H-1,J]
    traces=[]
    outputs=[]
    zero=torch.zeros((2,b),device=dev)
    errs=[]
    for t in range(N):
        queries,natives=[],[]
        for i,net in enumerate(nets):
            hidden[i],q=advance(net,prev_id[i].reshape(-1),hidden[i])
            queries.append(q)
            natives.append(cp.attention(net,q,memory[i],masks).reshape(H,b,w))
        all_p=torch.stack(natives)
        p=all_p[:,:-1].reshape(2,len(cp.DOSES),K,b,w)
        own=all_p[:,heads]
        if t:
            target=cp.greedy_targets(p,previous,rand[:,:,t],valid)
            dist=cp.tv(p,target)
            active=live[:,:-1].reshape(2,len(cp.DOSES),K,b)
            feasible=dist.masked_fill(~active,1.)
            cap=feasible.amin((0,2))
            dose=torch.minimum(req,cap)[None,:,None,:]*active
            mixed=cp.interpolate(p,target,dose,dist)
            errs.append(cp.audit(mixed,valid,p,dose))
            used=torch.cat((mixed.flatten(1,2),all_p[:,-1:]),1)
            other=feasible[:,L].reshape(2*K,b)
            # For a restored path, the other 11 paths remain exactly factual.
            ext=torch.stack([torch.cat((other[:k],other[k+1:])).amin(0).clamp_max(.25)
                             for k in (0,K)])
            logged=dose[:,L,0]
            shared=torch.minimum(logged,cp.tv(own[:,0],last_own[:,0]))
            alt=cp.interpolate(own,last_own,shared[:,None,:])
            observed=used[:,J]
            errs.append(cp.audit(alt,valid,own,shared[:,None,:].expand(2,2,b)))
            oracle=torch.minimum(ext,cp.tv(own[:,1],last_own[:,1]))*live[:,J]
            torch.testing.assert_close(logged,oracle,atol=2e-6,rtol=0)
        else:
            used=all_p
            observed=own[:,1]
            alt=own
            logged=shared=ext=zero
        ids=[]
        for i,net in enumerate(nets):
            z=score(net,queries[i],used[i].reshape(-1,w),memory[i])
            ids.append(z.argmax(-1).reshape(H,b))
            del z
        ids=torch.stack(ids).masked_fill(~live,PAD)
        combos=torch.stack((own[:,0],alt[:,0],own[:,1],alt[:,1],observed),1)
        top,prob,look_top,look_prob=[],[],[],[]
        states_t=[]
        for i,net in enumerate(nets):
            h=hidden[i].reshape(2,H,b,-1)[:,heads].permute(1,2,0,3).contiguous()
            states_t.append(h)
            q=h[[0,0,1,1,1],:,1].reshape(5*b,1,-1)
            z=score(net,q,combos[i].reshape(5*b,w),memory[i][:5*b])
            last=prev_id[i,heads]
            top.append(z.argmax(-1).reshape(5,b))
            cand=last[[0,0,1,1,1]].reshape(-1,1)
            prob.append(z.softmax(-1).gather(1,cand).reshape(5,b))
            del z
            # Same unmodified lookahead for both reads of a given history.
            _,next_q=advance(net,last.flatten(),h.reshape(2*b,2,-1).transpose(0,1).contiguous())
            next_p=cp.attention(net,next_q,memory[i][:2*b],masks[:2*b])[:,0]
            nz=score(net,next_q,next_p,memory[i][:2*b])
            look_top.append(look[1][nz.argmax(-1)].reshape(2,b))
            look_prob.append(nz.softmax(-1)[:,look[1]].sum(-1).reshape(2,b))
            del nz
        top=torch.stack(top)
        both=live[:,heads].all(1)
        original=top[:,[0,4]].masked_fill(~live[:,heads],PAD)
        traces.append(dict(ids=ids[:,heads],active=live[:,heads],prior=prev_id[:,heads],
                           p=own,h=torch.stack(states_t),prob=torch.stack(prob),top=top,
                           verify=original==ids[:,heads],word_end=torch.stack(look_top),
                           end_prob=torch.stack(look_prob),ext=ext,logged=logged,shared=shared,
                           feasible=both & look[0][prev_id[:,heads]].all(1)))
        outputs.append(ids)
        prev_id=ids
        live=live & ids.ne(EOS)
        previous=p
        last_own=own
        if not live.any():
            break
    data={k:torch.stack([r[k] for r in traces],1) for k in traces[0]}
    data["all"]=torch.stack(outputs,-1)
    data["error"]=torch.stack(errs).amax(0)
    return data


def prefix_ids(row):
    vals=row.tolist() if isinstance(row,np.ndarray) else list(row)
    if EOS in vals:
        return vals[:vals.index(EOS)]
    assert PAD not in vals
    return vals


@torch.inference_mode()
def branch(net,state,log,mi,history,jobs):
    """Branch after the current decision. Re-run the same policy from t+1."""
    dev=state[0].device
    b0=state[0].size(0)
    outs={}
    for offset in range(0,len(jobs),N):
        sub=jobs[offset:offset+N]
        b,t=torch.tensor(sub,device=dev).T
        choice=1 if history==0 else 2
        selected=log["top"][mi,t,choice,b]
        old=log["ids"][mi,t,history,b]
        assert torch.all(old!=selected)
        assert len(sub)<=N and b.max()<b0
        h=log["h"][mi,t,history,b].transpose(0,1).contiguous()
        mem=state[0][b]
        valid=state[-1][b]
        prev=log["p"][mi,t,history,b]
        tail=[selected]
        live=selected.ne(EOS)
        for j in range(1,N):
            s=t+j
            live=live&(s<N)
            if not live.any():
                break
            h,q=advance(net,tail[-1],h)
            native=cp.attention(net,q,mem,valid)[:,0]
            if history==1:
                nstep=log["ext"].size(1)
                bound=log["ext"][mi,s.clamp_max(nstep-1),b]
                bound=torch.where(s<nstep,bound,.25)
                now=cp.interpolate(native,prev,bound)
            else:
                now=native
            out=score(net,q,now,mem).argmax(-1).masked_fill(~live,PAD)
            live=live & out.ne(EOS)
            prev=native
            tail.append(out)
        for pos,seq in zip(sub,torch.stack(tail,1).cpu().tolist(),strict=True):
            seq=seq[:N-pos[1]]
            if EOS in seq:
                seq=seq[:seq.index(EOS)+1]
            assert PAD not in seq
            outs[pos]=seq
    return outs


def word_outcome(sp,seq,slot):
    text=sp.decode(prefix_ids(seq))
    words=lexical(text)
    return dict(revised=text,remaining=cp.adjacent_word(text),ended=EOS in seq,
                next_word=words[slot] if slot<len(words) else "",
                same_slot=bool(slot<len(words) and words[slot]==words[slot-1]))


def target_event(sp,seq):
    ids=prefix_ids(seq)
    text=sp.decode(ids)
    slot=first_pair(text)
    if slot is None:
        return None
    t=token_at(sp,ids,slot)
    assert t>0
    return t,slot,lexical(text)[slot]


def build_data(log,mi):
    # [sentence, time, cell] or [sentence, time]
    data={}
    for k in ("ids","active","prior","verify","top","prob","word_end","end_prob","feasible",
              "shared","logged","ext"):
        x=log[k][mi].cpu().numpy()
        data[k]=x.transpose(2,0,1) if x.ndim==3 else x.T
    return data


def collect(net,state,log,mi,sp,refs,pairs,seed,offset):
    variant=MODELS[mi]
    data=build_data(log,mi)
    top,ids=data["top"],data["ids"]
    b,steps,_=ids.shape
    assert data["verify"].all()
    masks=data["active"]
    both=masks.all(-1)
    both[:,0]=False
    if steps==N:
        data["feasible"][:,-1]=False
    assert not np.any(data["feasible"] & ~both)
    same=np.logical_and.accumulate(ids[:,:,0]==ids[:,:,1],axis=1)
    identical=np.column_stack([np.ones(b,dtype=bool),same[:,:-1]]) & both
    for a,c in ((0,2),(1,3),(1,4)):
        assert np.all(top[:,:,a][identical]==top[:,:,c][identical])
    at_dose=(np.abs(data["shared"]-data["logged"])<1e-8)&both
    assert np.all(top[:,:,3][at_dose]==top[:,:,4][at_dose])
    data.update(both=both,identical=identical)
    delayed=[]
    normal=[]
    events={}
    induction=[]
    clean=np.zeros(b,dtype=bool)
    for i in range(b):
        row=refs[offset+i]
        for a,name in enumerate(("native","lag")):
            hyp=cp.unpack(ids[i,:,a].tolist(),sp,offset+i+1)
            assert all(row[name][k]==v for k,v in hyp.items()),(variant,seed,offset+i+1,name)
        clean[i]=not (cp.adjacent_word(pairs[offset+i].en) or cp.adjacent_word(row["native"]["hypothesis"]))
        event=target_event(sp,ids[i,:,1])
        if event is not None:
            t,slot,word=event
            assert t<steps and masks[i,t,1]
            events[i]=(t,slot,word)
            if top[i,t,2]!=ids[i,t,1]:
                delayed.append((i,t))
        if clean[i]:
            for t in np.flatnonzero(both[i]&(ids[i,:,0]!=top[i,:,1])):
                normal.append((i,int(t)))
    data["clean"]=clean[:,None]
    restored=branch(net,state,log,mi,1,delayed)
    induced=branch(net,state,log,mi,0,normal)
    recovery=[]
    for i,(t,slot,word) in events.items():
        native,lag=refs[offset+i]["native"],refs[offset+i]["lag"]
        old=ids[i,:,1].tolist()
        original=prefix_ids(old)
        changed=(i,t) in restored
        seq=old[:t]+restored[i,t] if changed else old
        new=word_outcome(sp,seq,slot)
        intact=lexical(new["revised"])[:slot]==lexical(lag["hypothesis"])[:slot]
        if not changed:
            assert new["same_slot"] and lag["hypothesis"]==new["revised"]
        recovery.append(dict(variant=variant,seed=seed,line=offset+i+1,step=t+1,word=word,
                             new=bool(clean[i]),identical=bool(identical[i,t]),
                             native_live=bool(both[i,t]),tv=float(data["logged"][i,t]),
                             old_id=int(old[t]),new_id=int(seq[t]),changed=changed,intact=intact,
                             next_eos=seq[t]==EOS,native=native["hypothesis"],lag=lag["hypothesis"],
                             prefix=sp.decode(original[:t]),**new))
    for (i,t),tail in induced.items():
        seq=ids[i,:t,0].tolist()+tail
        event=target_event(sp,seq)
        if event is None or event[0]!=t:
            continue
        induction.append(dict(variant=variant,seed=seed,line=offset+i+1,step=t+1,word=event[2],
                              identical=bool(identical[i,t]),tv=float(data["shared"][i,t]),
                              native=refs[offset+i]["native"]["hypothesis"],induced=sp.decode(prefix_ids(seq)),
                              prefix=sp.decode(seq[:t]),ended=EOS in seq))
    return data,recovery,induction


def archive(seed):
    f=cp.OUT/f"s{seed}"/"greedy.jsonl.gz"
    marker=read(f.parent/"complete.json")
    assert marker["design"]==digest(cp.OUT/"design.json") and digest(f)==marker["files"][f.name]
    records={v:[{} for _ in range(1014)] for v in MODELS}
    with gzip.open(f,"rt",encoding="utf8") as inp:
        for line in inp:
            row=json.loads(line)
            if row["arm"]=="native" or (row["arm"]=="lag" and row["dose"]==.25):
                assert row["seed"]==seed
                records[row["variant"]][row["line"]-1][row["arm"]]=row
    return records


def padcat(arrays,key):
    vals=[]
    for data in arrays:
        x=data[key]
        if key=="clean":
            vals.append(x)
        else:
            spec=[(0,0)]*x.ndim
            spec[1]=(0,N-x.shape[1])
            vals.append(np.pad(x,spec))
    return np.concatenate(vals)


@torch.inference_mode()
def run(seed,sp,pairs,plan):
    out=OUT/f"s{seed}"
    out.mkdir(exist_ok=True)
    mark=out/"complete.json"
    if mark.exists():
        old=read(mark)
        assert old["plan"]==plan and all(digest(out/k)==v for k,v in old["files"].items())
        return
    refs=archive(seed)
    device=torch.device("cuda")
    models=[cp.load(v,seed,device)[0] for v in MODELS]
    assert all(not m.training for m in models)
    look=lookup(sp,device)
    errs=[]
    batches=[[],[]]
    regained,new=[],[]
    for j,ix in enumerate(cp.batch_ids(pairs,N)):
        src,_,_=cp.collate(pairs,ix,device)
        states=[net.encode(src) for net in models]
        field=cp.noise(states[0][-1],j)
        log=replay(models,states,field,look)
        errs.append(log["error"])
        for m,net in enumerate(models):
            data,events,induced=collect(net,states[m],log,m,sp,refs[MODELS[m]],pairs,seed,ix[0])
            batches[m].append(data)
            regained.extend(events)
            new.extend(induced)
        del log
    errors=torch.stack(errs).amax(0).tolist()
    assert max(errors)<cp.TOL
    old={(r["variant"],int(r["line"])):(r["native"],r["lag"])
         for r in csvrows(BASE/"new_lag_repetitions.csv") if int(r["seed"])==seed}
    assert old=={(r["variant"],r["line"]):(r["native"],r["lag"]) for r in regained if r["new"]}
    files=["recovery.json","induction.json"]
    for m,v in enumerate(MODELS):
        arrays={k:padcat(batches[m],k) for k in batches[m][0]}
        assert all(np.isfinite(x).all() for x in arrays.values())
        assert arrays["ids"].shape==(1014,N,2)
        path=out/f"{v}.npz"
        np.savez_compressed(path,**arrays)
        files.append(path.name)
    dump(out/files[0],regained)
    dump(out/files[1],new)
    dump(mark,dict(plan=plan,seed=seed,checked=4056,errors=errors,files={k:digest(out/k) for k in files}))


def main():
    torch.set_num_threads(2)
    sp=cp.tokenizer()
    pairs=cp.load_pairs(sp,"val")
    plan=freeze()
    for seed in SEEDS:
        req=BASE/"pause.request"
        if req.exists():
            req.replace(BASE/"pause.done")
            raise SystemExit(75)
        run(seed,sp,pairs,plan)
        print(time.strftime("%H:%M:%S"),seed,"verified",flush=True)


if __name__=="__main__":
    main()
