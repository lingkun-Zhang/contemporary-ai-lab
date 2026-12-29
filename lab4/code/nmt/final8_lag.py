"""Frozen attention-timing interventions in original and scaled GRUs, validation only."""
import json
import time
from pathlib import Path
from statistics import fmean, stdev

import torch
from torch.nn import functional as F

from .attention_lag import CONDITIONS, DelayedReadout, adjacent_word, check_probe, mix_weights
from .core import objective
from .data import PAD, ROOT, batch_ids, bpe_hash, collate, load_pairs, tokenizer
from .diagnostics import repeated_phrase
from .inference import generation_stats, predict, save_rows
from .experiment_io import sign_p
from .experiment_io import save_csv, save_json
from .experiment_io import digest, read
from .final8 import OLD, folder

VARIANTS = ('B', 'S')
ATT = ('entropy', 'peak', 'tv')
METRICS = ('bleu4', 'val_nll', 'length_ratio', 'adjacent_rate', 'repeated_rate',
           'trunc_rate', 'empty_rate', *ATT, 'bleu_loss', 'nll_increase', 'adjacent_increase')
BATCH, MAX_LEN = 64, 64


class LagReadout(DelayedReadout):
    """Lag the native weights after softmax, keeping the correct B/S temperature."""

    def __init__(self, model, lag):
        super().__init__(model, lag)
        if model.variant not in VARIANTS or model.width != 448:
            raise ValueError("Only original-width readouts B and S are supported")
        if model.multiplier != (448**-.5 if model.variant == 'S' else 1.):
            raise ValueError("Unexpected score scaling")

    def decode(self, prefix, state, return_attention=False):
        m = self.base
        memory, initial, valid = state
        h = initial.transpose(0, 1).contiguous()
        lower, _ = m.decoder[0](m._embed(prefix), h[:1])
        query, _ = m.decoder[1](m.dropout(lower), h[1:])
        q, k, v, output_query = m.read_inputs(query, memory)
        scores = torch.bmm(q, k.transpose(1, 2))
        if m.multiplier != 1.:
            scores = scores * m.multiplier
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
        native = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
        weights = mix_weights(native, valid, self.lag)
        context = torch.bmm(weights, v)
        fused = torch.tanh(m.fusion(torch.cat((output_query, context), dim=-1)))
        logits = F.linear(m.dropout(fused), m.embedding.weight)
        return (logits, weights) if return_attention else logits


def token_stats(weights, valid, labels, losses):
    """Rows in source-file then reference-step order. The first row has no previous step."""
    w = weights.double()
    entropy = -torch.xlogy(w, w).sum(-1) / valid.sum(-1, keepdim=True).double().log()
    peak = w.amax(-1)
    tv = torch.zeros_like(peak)
    tv[:, 1:] = .5 * (w[:, 1:] - w[:, :-1]).abs().sum(-1)
    data = torch.stack([entropy, peak, tv, losses.view_as(labels).double()], dim=-1)
    return data[labels.ne(PAD)]


@torch.inference_mode()
def teacher(probe, pairs, device):
    batches = []
    for ids in batch_ids(pairs, BATCH):
        src, prefix, labels = collate(pairs, ids, device)
        state = probe.encode(src)
        logits, weights = probe.decode(prefix, state, return_attention=True)
        if probe.lag == 0:
            # Verify both scores and distributions against the actual saved architecture.
            native, original = probe.base.decode(prefix, state, return_attention=True)
            torch.testing.assert_close(logits, native, rtol=0, atol=0)
            torch.testing.assert_close(weights, original, rtol=0, atol=0)
            del native, original
        loss = objective(logits, labels, reduction="none")
        batches.append(token_stats(weights, state[2], labels, loss))
        del logits, weights
    data = torch.cat(batches).cpu()
    n = sum(len(p.target)-1 for p in pairs)
    if data.shape != (n, 4) or not torch.isfinite(data).all():
        raise ValueError("Invalid teacher-forced statistics")
    stats = dict(zip((*ATT, "val_nll"), data.mean(0).tolist()))
    stats['tv'] = data[:, 2].sum().item() / (n-len(pairs))
    return stats, data


def associations(native, delayed, lengths):
    """Within each sentence, do high-concentration steps suffer larger one-step losses?"""
    if len(native) != sum(lengths) or native.shape != delayed.shape or min(lengths) < 1:
        raise ValueError('Inconsistent reference segment boundaries')
    start = torch.tensor(lengths).cumsum(0) - torch.tensor(lengths)
    torch.testing.assert_close(native[start], delayed[start], atol=0, rtol=0)
    # TV=0 at the original first step. Exclude this step before centering in each sentence.
    data = torch.column_stack((native[:, :3], delayed[:, 3]-native[:, 3]))
    blocks = [b[1:] for b in data.split(lengths) if len(b) >= 3]
    centered = torch.cat([b-b.mean(0) for b in blocks])
    x, y = centered[:, :3], centered[:, 3:]
    norm = x.norm(dim=0)*y.norm()
    if (norm == 0).any():
        raise ValueError('Undefined concentration correlation')
    result = dict(zip(ATT, ((x*y).sum(0)/norm).tolist()))
    return dict(sentences=len(blocks), steps=len(centered), **result)


def read_rows(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f]


def references(v, seed, out):
    """Independent original training predictions and previous B-only interventions."""
    trained = folder(v, seed)
    refs = {'original': trained / 'predictions.jsonl'}
    path = out.parent / 'val' / f'{v}{seed}' / 'greedy' / 'predictions.jsonl'
    if path.exists() and read_rows(path) != read_rows(refs['original']):
        raise ValueError(f'Performance and training predictions differ for {v}{seed}')
    if v == 'B' and seed in OLD:
        for name in CONDITIONS:
            path = ROOT / 'results/attention_lag' / f's{seed}' / name / 'predictions.jsonl'
            if name == 'original':
                if read_rows(path) != read_rows(refs[name]):
                    raise ValueError('Different original predictions in previous timing study')
            else:
                refs[name] = path
    return refs


def verified(cache, identity, folder):
    if cache['identity'] != identity or [r['condition'] for r in cache['records']] != list(CONDITIONS):
        raise ValueError(f'Incompatible timing cache in {folder}')
    outputs = {f'{k}/predictions.{t}' for k in CONDITIONS for t in ('jsonl','txt')}
    if set(cache['files']) != outputs or any(digest(folder/p) != h for p,h in cache['files'].items()):
        raise ValueError(f'Damaged prediction file in {folder}')
    return cache


def evaluate(net, meta, pairs, sp, device, out, plan_hash):
    run, v, seed = meta['run'], meta['variant'], meta['seed']
    if run != f'{v}{seed}' or v != net.variant or len(pairs) != 1014:
        raise ValueError('Expected validation data and corresponding GRU')
    dest = out / run
    marker = dest / 'complete.json'
    refs = references(v, seed, out)
    identity = dict(run=run, weights=meta['weights'], plan=plan_hash,
                    references={name:digest(p) for name,p in refs.items()})
    if marker.is_file():
        return verified(read(marker), identity, dest)

    batch = collate(pairs, list(range(BATCH)), device)
    lengths = [len(p.target)-1 for p in pairs]
    results, hashes = [], {}
    for name, lag in CONDITIONS.items():
        probe = LagReadout(net, lag)
        check_probe(probe, *batch[:2])
        stats, tokens = teacher(probe, pairs, device)
        rows, _ = predict(probe, pairs, sp, BATCH, device, MAX_LEN)
        if [r['line'] for r in rows] != list(range(1, 1015)):
            raise ValueError('Predictions do not cover validation in file order')
        if name in refs and rows != read_rows(refs[name]):
            raise ValueError(f'Validation replay failed for {run} {name}')
        stats.update(generation_stats(rows))
        n = len(rows)
        adjacent = sum(adjacent_word(r['hypothesis']) for r in rows)
        repeated = sum(bool(repeated_phrase(r['hypothesis'])) for r in rows)
        record = dict(run=run, variant=v, seed=seed, condition=name, n=n, tokens=len(tokens),
                      weights=meta['weights'], epoch=meta['best_epoch'], **stats,
                      adjacent=adjacent, repeated=repeated, adjacent_rate=adjacent/n,
                      repeated_rate=repeated/n, trunc_rate=stats['truncated']/n,
                      empty_rate=stats['empty']/n)
        if name == 'original':
            if abs(stats['val_nll'] - meta['nll']) > 1e-5 or abs(stats['bleu4'] - meta['bleu4']) > 1e-5:
                raise ValueError(f'Validation metrics differ from frozen {run}')
            native, baseline = tokens, record
        if name == 'one_step_lag':
            assoc = dict(run=run, variant=v, seed=seed, **associations(native, tokens, lengths))
        record.update(bleu_loss=baseline['bleu4']-stats['bleu4'],
                      nll_increase=stats['val_nll']-baseline['val_nll'],
                      adjacent_increase=record['adjacent_rate']-baseline['adjacent_rate'])
        results.append(record)
        save_rows(dest/name, rows)
        for ext in ('jsonl','txt'):
            key = f'{name}/predictions.{ext}'
            hashes[key] = digest(dest/key)
    cache = dict(identity=identity, records=results, association=assoc, files=hashes)
    save_json(marker, cache)
    return verified(read(marker), identity, dest)


def averages(group, fields):
    vals = {}
    for k in fields:
        scores = [r[k] for r in group]
        vals[k] = fmean(scores)
        vals[k+'_sd'] = stdev(scores)
    return vals


def paired(rows, seeds):
    index = {(r['variant'],r['condition'],r['seed']):r for r in rows}
    if len(rows) != len(index) or len(index) != len(seeds)*len(CONDITIONS)*2:
        raise ValueError("Missing or duplicated lag results")
    contrasts = []
    for name in CONDITIONS:
        for m in METRICS:
            diffs = {f's{s}':index['S',name,s][m]-index['B',name,s][m] for s in seeds}
            d = list(diffs.values())
            contrasts.append(dict(condition=name, metric=m, seeds=len(d), mean=fmean(d), sd=stdev(d),
                                  increases=sum(x>1e-12 for x in d), decreases=sum(x< -1e-12 for x in d),
                                  p_sign=sign_p(d), **diffs))
    return contrasts


def summarize(caches, seeds, out):
    records = [r for c in caches for r in c['records']]
    contrasts = paired(records, seeds)
    associations_seed = [c['association'] for c in caches]
    results, corr = [], []
    for v in VARIANTS:
        corr_v = [r for r in associations_seed if r['variant']==v]
        corr.append(dict(variant=v,seeds=len(corr_v), **averages(corr_v, ATT)))
        for name in CONDITIONS:
            group = [r for r in records if r['variant']==v and r['condition']==name]
            results.append(dict(variant=v,condition=name,seeds=len(group),n=sum(r['n'] for r in group),
                                **averages(group, METRICS),
                                **{k+'_total':sum(r[k] for r in group)
                                   for k in ('adjacent','repeated','truncated','empty')}))
    for filename, rows in (('by_seed',records),('summary',results),('paired',contrasts),
                           ('associations_seed',associations_seed),('associations',corr)):
        save_csv(out/(filename+'.csv'), rows)


def main():
    from .final8 import OUT, SEEDS, load, pause
    out = OUT / 'lag'
    out.mkdir(exist_ok=True, parents=True)
    plan = dict(seeds=list(SEEDS), variants=list(VARIANTS), conditions=CONDITIONS,
                script=digest(Path(__file__)), tokenizer=bpe_hash(),
                validation=digest(ROOT/'data/multi30k/val.jsonl'), test_used=False,
                batch=BATCH, max_len=MAX_LEN, decoding='greedy', val_count=1014,
                lag='Mix current and unmodified previous weights, keeping step 1 intact. '
                    'Uniform replaces all steps. Query and decoder inputs remain native.',
                metrics='Teacher token means on non-pad targets including EOS. Entropy in nats '
                    'divided by log(non-pad source length including BOS and EOS). Peak is maximum '
                    'probability. TV is half the L1 distance from previous weights, excluding step 1. '
                    'Adjacent means any immediately repeated word. Repeated means 1-4 words '
                    'repeated at least three times. Both are fractions of greedy sentences.',
                changes='BLEU loss = original minus condition, NLL and adjacent increases = '
                        'condition minus original. Paired contrasts are S minus B for each field. '
                        'Two-sided sign tests omit ties and are exploratory, unadjusted.',
                associations='Within each model, correlate original reference-prefix attention '
                    'features and extra NLL from one-step delay. Exclude first step, center '
                    'each feature and extra NLL within sentence, pool residuals, then compute '
                    'Pearson r. Require at least two eligible steps. Report unweighted seed '
                    'means of r. These associations are descriptive.')
    file = out/'design.json'
    if file.exists() and read(file) != plan:
        raise ValueError('Timing design changed since the previous run')
    save_json(file, plan)
    torch.set_num_threads(2)
    device = torch.device('cuda')
    sp = tokenizer()
    pairs = load_pairs(sp, 'val')
    caches = []
    for seed in SEEDS:
        for v in VARIANTS:
            pause()
            net, info = load(v, seed, device)
            caches.append(evaluate(net, info, pairs, sp, device, out, digest(file)))
            del net
            print(time.strftime('%H:%M:%S'), 'lag', v, seed, 'verified', flush=True)
    summarize(caches, SEEDS, out)


if __name__ == '__main__':
    main()
