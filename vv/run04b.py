"""One-device, checkpointed live Pilot 04b. Replay latency is never imported."""
from collections import defaultdict
import fcntl
import json
from statistics import fmean
import sys
import traceback
from . import inference04b as live
from .freeze04b import ROOT, I, read, sha
from .run04 import (rotate, open_rgb, runtime, api_probe, outcome, put, status, memory)


def record_path(series,i,m,b,r):
    return ROOT/'records'/series/f'{i:05}-{m}-b{b}-r{r}.json'


def identical(first,second):
    return all(first[k]==second[k] for k in ('id','tile','origins','batches','detections','tp','fp','fn'))


def skip15(rt,skipped,exc):
    import torch
    skipped['15']=repr(exc)
    status('skipped_B15',skipped=skipped)
    torch.mps.empty_cache()


def warm(rt,modes,cfg,series,skipped):
    model,net,sync=rt
    for i in cfg['warmup']:
        rgb=open_rgb(i)
        for method,b in modes:
            if b==15 and '15' in skipped:continue
            try:
                live.detect(model,net,rgb,method,b)
                sync()
            except (RuntimeError,MemoryError,ValueError) as exc:
                if b!=15:raise
                skip15(rt,skipped,exc)
    status('warm',series=series,skipped=skipped,memory=memory())


def series_run(rt,cfg,name,ids,source,skipped):
    modes=cfg['series']['main' if name=='validation' else name]
    warm(rt,modes,cfg,name,skipped)
    modes=[m for m in modes if not (m[1]==15 and '15' in skipped)]
    diffs=[]
    for j,i in enumerate(ids):
        rgb=open_rgb(i)
        for r in range(1,cfg['repeats']+1):
            pairs={}
            for pos,(m,b) in enumerate(rotate(modes,j,r)):
                dest=record_path(name,i,m,b,r)
                if dest.exists():
                    row=read(dest)
                    if (row['series'],row['method'],row['batch'],row['repeat'],row['id'])!=(name,m,b,r,i):
                        raise ValueError(f'Bad checkpoint {dest}')
                elif b==15 and '15' in skipped:
                    continue
                else:
                    try:
                        ms,result=live.measure(*rt,rgb,m,b)
                    except (RuntimeError,MemoryError,ValueError) as exc:
                        if b!=15:raise
                        skip15(rt,skipped,exc)
                        continue
                    row=dict(outcome(source[i],result),series=name,method=m,batch=b,repeat=r,position=pos,ms=ms)
                    put(dest,row)
                if name=='thread':
                    pairs[m]=row
            if name=='thread':
                for m in ('six_support','six_support_edge'):
                    if not identical(pairs[m],pairs[m+'_thread']):
                        diffs.append(dict(id=i,repeat=r,method=m))
        if j==0 or (j+1)%10==0 or j+1==len(ids):
            status('timing',series=name,completed=j+1,frames=len(ids),memory=memory(),skipped=skipped,
                   thread_differences=len(diffs))
    return diffs


def select(rt,cfg,source,skipped):
    lock=ROOT/'selection.json'
    if lock.exists():
        x=read(lock)
        assert x['validation_ids']==cfg['validation_selection']
        return x
    ids=cfg['validation_selection']
    series_run(rt,cfg,'validation',ids,source,skipped)
    values=defaultdict(list)
    for file in sorted((ROOT/'records/validation').glob('*.json')):
        row=read(file)
        values[row['method'],row['batch']].append(row['ms'])
    chosen,means={},{}
    for m,valid in cfg['selection_candidates'].items():
        candidates=[b for b in valid if len(values[m,b])==len(ids)*cfg['repeats'] and str(b) not in skipped]
        assert 8 in candidates
        scores={b:fmean(values[m,b]) for b in candidates}
        means[m]=scores
        chosen[m]=min(scores,key=lambda b:(scores[b],b))
    result=dict(selected=chosen,validation_ids=ids,mean_ms=means)
    put(lock,result)
    status('validation_lock',**result)
    return result


def thread_validation(rt,cfg,source,skipped):
    model,net,sync=rt
    modes=cfg['series']['thread']
    warm(rt,modes,cfg,'thread_validation',skipped)
    mismatches=[]
    ids=cfg['validation_selection']
    for i in ids:
        rgb=open_rgb(i)
        results={}
        for pos,(m,b) in enumerate(modes):
            result=live.detect(model,net,rgb,m,b)
            sync()
            row=dict(outcome(source[i],result),series='thread_validation',method=m,batch=b,repeat=1,position=pos)
            results[m]=row
            put(record_path('thread_validation',i,m,b,1),row)
        for m in ('six_support','six_support_edge'):
            if not identical(results[m],results[m+'_thread']):
                mismatches.append(dict(id=i,method=m))
    result=dict(ok=not mismatches,ids=ids,mismatches=mismatches)
    put(ROOT/'thread_check.json',result)
    status('thread_validation',**result)
    return result['ok']


def main():
    for manifest in ('protocol.sha256','replay.sha256','measurement.sha256'):
        for line in (ROOT/manifest).read_text().splitlines():
            h,name=line.split('  ',1)
            assert sha(ROOT/name)==h, name
    cfg=read(ROOT/'config.json')
    order=read(I/'order.json')
    data={c:{s['id']:s for s in rows} for c,rows in read(I/'frames.json').items()}
    assert (ROOT/'replay.json').is_file()
    rt=runtime(cfg)
    assert all(p.device.type=='cpu' for p in rt[1].parameters())
    probes,skipped=[],{}
    for b in (8,15):
        try:
            probes.append(api_probe(rt,b,cfg['warmup'][0]))
            status('api_probe',**probes[-1])
        except (RuntimeError,MemoryError,ValueError) as exc:
            if b!=15:raise
            skip15(rt,skipped,exc)
    put(ROOT/'api.json',dict(probes=probes,skipped=skipped))
    select(rt,cfg,data['validation'],skipped)
    for name in ('main','edge'):
        series_run(rt,cfg,name,order['evaluation'],data['evaluation'],skipped)
        status('series_complete',series=name,skipped=skipped)
    try:
        if thread_validation(rt,cfg,data['validation'],skipped):
            diff=series_run(rt,cfg,'thread',order['evaluation'],data['evaluation'],skipped)
            put(ROOT/'thread_evaluation.json',dict(ok=not diff,mismatches=diff,frames=175,repeats=3))
            if diff:
                skipped['thread']='Different output on evaluation, keep sequential'
        else:
            skipped['thread']='Different output on validation, keep sequential'
    except Exception as exc:
        skipped['thread']=repr(exc)
        traceback.print_exc()
        if not (ROOT/'thread_check.json').exists():
            put(ROOT/'thread_check.json',dict(ok=False,ids=cfg['validation_selection'],mismatches=[],error=repr(exc)))
    status('inference_complete',skipped=skipped,memory=memory())


if __name__=='__main__':
    from .freeze04 import require_run
    require_run("config.json", "inputs/frames.json", "measurement.sha256")
    with (ROOT/'cache/device.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except BaseException as exc:
            status('interrupted',error=repr(exc))
            traceback.print_exc()
            sys.exit(1)
