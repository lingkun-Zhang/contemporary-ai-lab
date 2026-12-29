"""Reference-free two-pass decoding for attention GRUs.

Normal greedy/beam output passes through unless adjacent whole words match.
The second pass generates an alternative, then compares candidate translations
using the unmodified translation model and overlap of per-word source reads.
"""
from dataclasses import dataclass
from math import log
import re

import torch
from torch.nn.utils.rnn import pad_sequence

from .data import BOS,EOS,PAD
from .search import generate

METHODS=("native","dedup","hard","fixed","adaptive")
WORD=re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
ALPHA=.6
FIXED=log(4.)
MAX_PENALTY=2*FIXED


@dataclass(frozen=True)
class Output:
    text: str
    ids: tuple
    ended: bool


def unpack(seq,sp):
    ended=EOS in seq
    ids=tuple(seq[:seq.index(EOS)]) if ended else tuple(seq)
    assert not any(i in (PAD,BOS,EOS) for i in ids)
    return Output(sp.decode(list(ids)),ids,ended)


def repeated(text):
    found=list(WORD.finditer(text))
    return [(left,right) for left,right in zip(found,found[1:])
            if left.group().casefold()==right.group().casefold()]


def collapse(text):
    # Remove the redundant word and its leading separator. Work from the right
    # so character offsets also work for runs of three or more identical words.
    for left,right in reversed(repeated(text)):
        text=text[:left.end()]+text[right.end():]
    return text


def token_spans(out,sp):
    """Map complete decoded word spans to the actual pieces, including split words."""
    pairs=repeated(out.text)
    if not pairs:
        return []
    stop=[0]
    for i in range(1,len(out.ids)+1):
        prefix=sp.decode(list(out.ids[:i]))
        if not out.text.startswith(prefix):
            raise ValueError("Tokenizer does not preserve decoded prefix offsets")
        stop.append(len(prefix))
    def span(word):
        ids=[i for i,(a,b) in enumerate(zip(stop,stop[1:])) if b>word.start() and a<word.end() and b>a]
        assert ids
        return (ids[0],ids[-1]+1)
    return [(span(a),span(b)) for a,b in pairs]


class PrefixBlock:
    """Re-decode once, excluding one piece only on the exact problematic prefix.

    The second search normalizes with that continuation masked. The final
    comparison always uses the original unmasked model.
    """
    def __init__(self,model,blocked):
        self.model=model
        self.blocked=blocked
        self.steps={len(prefix)+1 for prefix,token in blocked}

    def encode(self,src):
        assert len(self.blocked)==len(src)
        return (*self.model.encode(src),torch.arange(len(src),device=src.device))

    def decode(self,seq,state):
        z=self.model.decode(seq,state[:-1])
        if seq.size(1) in self.steps:
            for i,(prefix,token) in enumerate(self.blocked):
                if len(prefix)+1!=seq.size(1):
                    continue
                same=state[-1].eq(i)
                if prefix:
                    same=same & (seq[:,1:]==seq.new_tensor(prefix)).all(-1)
                z[same,-1,token]=-torch.inf
        return z


def overlap(att,content,spans):
    """Sum of min of averaged word attentions over real source pieces."""
    if not spans:
        return []
    values=[]
    for (i,j),(k,l) in spans:
        a,b=att[i:j].mean(0),att[k:l].mean(0)
        values.append(torch.minimum(a,b)[content].sum().clamp(0,1))
    return torch.stack(values).tolist()


def ranked(raw_logp,steps,overlaps):
    normalizer=((5+steps)/6)**ALPHA
    return dict(lm=raw_logp/normalizer,
                fixed=(raw_logp-FIXED*len(overlaps))/normalizer,
                adaptive=(raw_logp-MAX_PENALTY*sum(overlaps))/normalizer)


def select(options):
    clean=[k for k,item in options.items() if not item["overlaps"]]
    assert clean and "native" in options
    picks={"native":"native","dedup":"dedup",
           "hard":max(clean,key=lambda k:options[k]["lm"])}
    for method in ("fixed","adaptive"):
        picks[method]=max(options,key=lambda k:options[k][method])
    return picks


@torch.inference_mode()
def rescore(net,src,pool,sp):
    """Likelihood of candidate sequences, with a real EOS unless the cap was reached."""
    sequences=[torch.tensor([BOS,*o.ids,*([EOS] if o.ended else [])],device=src.device) for o in pool]
    pre=pad_sequence([s[:-1] for s in sequences],batch_first=True,padding_value=PAD)
    target=pad_sequence([s[1:] for s in sequences],batch_first=True,padding_value=PAD)
    z,att=net.decode(pre,net.encode(src),return_attention=True)
    z[:,:,[BOS,PAD]]=-torch.inf
    logp=z.log_softmax(-1).gather(2,target[:,:,None]).squeeze(-1)
    totals=logp.masked_fill(target.eq(PAD),0.).sum(-1,dtype=torch.float64)
    assert torch.isfinite(totals).all()
    content=(src!=BOS)&(src!=EOS)&(src!=PAD)
    scores=[]
    for j,(out,value) in enumerate(zip(pool,totals.tolist(),strict=True)):
        spans=token_spans(out,sp)
        masses=overlap(att[j],content[j],spans)
        n=len(sequences[j])-1
        scores.append(dict(text=out.text,raw=value,steps=n,overlaps=masses,**ranked(value,n,masses)))
    return scores


def cleaned(out,sp,cap):
    text=collapse(out.text)
    ids=tuple(sp.encode(text))
    # Deletion is a new completed hypothesis. If canonical segmentation expands
    # to the length limit, it is still evaluated but cannot be marked complete.
    if len(ids)>=cap:
        return unpack(list(ids[:cap]),sp)
    return Output(text,ids,True)


@torch.inference_mode()
def revise(net,src,originals,sp,beam,alpha,cap=64):
    """Batch of only triggered sources. No references, previous-run data or labels."""
    assert len(src)==len(originals) and not net.training
    blocked=[]
    for out in originals:
        start=token_spans(out,sp)[0][1][0]
        blocked.append((out.ids[:start],out.ids[start]))
    alternatives=generate(PrefixBlock(net,blocked),src,beam=beam,alpha=alpha,max_len=cap)
    groups=[]
    owners=[]
    flat=[]
    for i,(original,alt) in enumerate(zip(originals,alternatives.tolist(),strict=True)):
        pool={"native":original,"dedup":cleaned(original,sp,cap)}
        new=unpack(alt,sp)
        if new.text.strip() and new.ended and new.text!=original.text:
            pool["retry"]=new
            if repeated(new.text):
                pool["retry_dedup"]=cleaned(new,sp,cap)
        assert pool["dedup"].text.strip() and not repeated(pool["dedup"].text)
        groups.append(pool)
        owners.extend([i]*len(pool))
        flat.extend(pool.values())
    scores=[]
    for i in range(0,len(flat),32):
        scores.extend(rescore(net,src[owners[i:i+32]],flat[i:i+32],sp))
    results=[]
    offset=0
    for pool in groups:
        options=dict(zip(pool,scores[offset:offset+len(pool)],strict=True))
        chosen=select(options)
        results.append(({k:pool[pick] for k,pick in chosen.items()},dict(options=options,chosen=chosen)))
        offset+=len(pool)
    return results


@torch.inference_mode()
def decode(net,src,sp,beam=1,alpha=0.,cap=64,method="adaptive"):
    """Translate a padded source batch without reference text. Returns English strings."""
    if method not in METHODS or net.training:
        raise ValueError("Use an evaluation-mode attention GRU and a known method")
    raw=generate(net,src,beam=beam,alpha=alpha,max_len=cap)
    original=[unpack(t,sp) for t in raw.tolist()]
    output=[o.text for o in original]
    if method=="native":
        return output
    hits=[i for i,o in enumerate(original) if repeated(o.text)]
    if hits:
        edits=revise(net,src[hits],[original[i] for i in hits],sp,beam,alpha,cap)
        for i,(variants,_) in zip(hits,edits,strict=True):
            output[i]=variants[method].text
    return output
