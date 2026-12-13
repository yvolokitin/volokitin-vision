"""Resumable single-device diagnostic. All latency runs operate on fresh RGB crops."""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import random
import resource
import sys
import traceback

import numpy as np
from PIL import Image

from . import inference04 as live
from .compare import assignments
from .freeze04 import BASE, REF, ROOT, SRC, DATA, I, DETECTOR, NET, IMAGES, read, sha, PRIMARY
from .infer import device_sync, detect as previous
from .selector import load_weights


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    temp.replace(path)


def status(stage,**info):
    record=dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**info)
    put(ROOT/'status.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)


def dump_csv(file,rows):
    if not rows:return
    tmp=file.with_suffix('.partial')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def memory():
    import torch
    return dict(mps_live_bytes=torch.mps.current_allocated_memory(),
                mps_driver_bytes=torch.mps.driver_allocated_memory(),
                recommended_bytes=torch.mps.recommended_max_memory(),
                process_rss_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def rotate(modes,index,repeat):
    r=repeat-1
    shift=(index+r)%len(modes)
    order=modes[shift:]+modes[:shift]
    if (index//len(modes)+r)%2:order.reverse()
    return order


def open_rgb(i):
    with Image.open(IMAGES/f'{i:05}.jpg') as photo:
        return photo.convert('RGB')


def runtime(cfg):
    import vv
    if Path(vv.__file__).resolve()!=SRC/'vv/__init__.py':raise RuntimeError('Wrong import path')
    if sha(DETECTOR)!=cfg['detector_sha256'] or sha(NET)!=cfg['selector_sha256']:raise RuntimeError('Weight mismatch')
    sync=device_sync('mps')
    import torch
    torch.set_num_threads(cfg['torch_threads'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    os.environ['RF_HOME']=str(DETECTOR.parent)
    from rfdetr import RFDETRSmall
    net=load_weights(NET)
    model=RFDETRSmall(device='mps')
    if model.model.resolution!=512 or model.model.device.type!='mps':
        raise ValueError('Expected native 512 MPS')
    sync()
    status('runtime',pid=os.getpid(),vv=vv.__file__,python=sys.executable,device=str(model.model.device),
           resolution=int(model.model.resolution),memory=memory())
    return model,net,sync


def prediction_output(record):
    return np.asarray(record['detections'],dtype=float).reshape(-1,6)[:,:5]


def outcome(source,result):
    pred,side,origins,batches=result
    assigned=assignments(pred,source['boxes'])
    tp=int((assigned>=0).sum())
    return dict(id=source['id'],group=source['group'],tile=side,origins=[list(x) for x in origins],
                windows=len(origins),calls=len(batches),batches=batches,tp=tp,fp=len(pred)-tp,
                fn=len(source['boxes'])-tp,detections=[p.tolist()+[int(j)] for p,j in zip(pred,assigned)])


def api_probe(rt,batch,frame):
    """Observe actual input shapes on the native module. Hook removed before timing."""
    model,net,sync=rt
    image=open_rgb(frame)
    shapes=[]
    handle=model.model.model.register_forward_pre_hook(lambda module,args:shapes.append(list(args[0].shape)))
    try:
        result=live.detect(model,net,image,'grid',batch)
        sync()
    finally:
        handle.remove()
    pred,side,origins,sizes=result
    if shapes!=[[n,3,512,512] for n in sizes]:raise ValueError(f'not a real forward {shapes}, {sizes}')
    # Reverse a real batch to detect a misplaced image. Compare the returned *local*
    # coordinates for all classes before any per-window offset or NMS.
    subset=origins[:batch]
    crops=[image.crop((x,y,x+side,y+side)) for x,y in subset]
    first=model.predict(crops,threshold=.25)
    second=model.predict(crops[::-1],threshold=.25)
    reverse_ok=(len(first)==len(second)==len(crops) and all(
        a.xyxy.shape==b.xyxy.shape and np.allclose(a.xyxy,b.xyxy,rtol=0,atol=.001)
        and np.allclose(a.confidence,b.confidence,rtol=0,atol=.00001)
        and np.array_equal(a.class_id,b.class_id) for a,b in zip(first,second[::-1])))
    if not reverse_ok:raise ValueError('reversing a list did not reverse the results')
    details=dict(id=frame,batch=batch,grid_tensor_shapes=shapes,grid_calls=sizes,reverse_order=reverse_ok)
    if batch==1:
        for key in ('grid','pilot02'):
            out=live.detect(model,net,image,key,1)
            ref=previous(model,image,net if key=='pilot02' else None,grid=key=='grid')
            details[key+'_equals_original']=out[1:3]==ref[1:3] and np.array_equal(out[0],ref[0])
            if not details[key+'_equals_original']:raise ValueError('B1 mismatch in '+key)
    sync()
    return dict(details,memory=memory())


def warm(rt,modes,cfg,stage,bad):
    model,net,sync=rt
    for i in cfg['warmup']:
        image=open_rgb(i)
        for key,b in modes:
            if b in bad:continue
            try:
                live.detect(model,net,image,key,b)
                sync()
            except (RuntimeError,MemoryError,ValueError) as error:
                if b==1:raise
                bad[b]=repr(error)
                status('skip',phase=stage,batch=b,error=bad[b])
                import torch
                torch.mps.empty_cache()
    status('warm',phase=stage,unavailable=bad,memory=memory())


def measure_set(rt,cfg,cohort,ids,source,modes,branches,bad):
    folder=ROOT/'validation' if cohort=='validation' else ROOT/'records'/cohort
    folder.mkdir(parents=True,exist_ok=True)
    warm(rt,modes,cfg,cohort,bad)
    modes=[m for m in modes if m[1] not in bad]
    for j,i in enumerate(ids):
        rgb=open_rgb(i)
        for rep in range(1,cfg['repeats']+1):
            for pos,(method,batch) in enumerate(rotate(modes,j,rep)):
                dest=folder/f'{i:05}-{method}-b{batch}-r{rep}.json'
                if dest.exists():
                    row=read(dest)
                    if (row['method'],row['batch'],row['repeat'],row['id'])!=(method,batch,rep,i):
                        raise RuntimeError(f'Corrupt checkpoint {dest}')
                    continue
                if batch in bad:continue
                try:
                    ms,result=live.measure(*rt,rgb,method,batch)
                except (RuntimeError,MemoryError,ValueError) as exc:
                    if batch==1:raise
                    bad[batch]=repr(exc)
                    status('skip',phase=cohort,batch=batch,error=repr(exc))
                    import torch
                    torch.mps.empty_cache()
                    continue
                output=outcome(source[i],result)
                put(dest,dict(output,cohort=cohort,method=method,batch=batch,repeat=rep,
                              position=pos,ms=ms,branch=branches.get(i,'validation')))
        if j==0 or (j+1)%5==0 or j+1==len(ids):
            status('timing',cohort=cohort,completed=j+1,frames=len(ids),memory=memory(),skipped=bad)
    return folder


def select(rt,cfg,source,bad):
    path=ROOT/'selection.json'
    if path.exists():return read(path)
    modes=[m for m in cfg['evaluation'] if m[0] in PRIMARY]
    ids=cfg['validation_selection']
    folder=measure_set(rt,cfg,'validation',ids,source,modes,{},bad)
    values=defaultdict(list)
    for file in sorted(folder.glob('*.json')):
        r=read(file)
        values[r['method'],r['batch']].append(r['ms'])
    valid=all(len(values[k,b])==len(ids)*cfg['repeats'] for k,b in modes)
    means={k:{b:float(np.mean(values[k,b])) for b in (1,8) if values[k,b]} for k in PRIMARY}
    chosen={k:min(means[k],key=lambda b:(means[k][b],b)) for k in PRIMARY} if valid else {}
    selection=dict(selected=chosen,validation_ids=ids,mean_ms=means)
    put(path,selection)
    status('validation_lock',**selection)
    return selection


def reproduce(rt,cfg,frames,order):
    """An extra untimed B=1 replay before the new comparisons on old evaluation data."""
    model,net,sync=rt
    ref={f['id']:f for f in read(I/'frozen25.json')['frames']}
    folder=ROOT/'replica'
    warm(rt,[('grid',1),('pilot02',1)],cfg,'replication',{})
    stats={key:Counter() for key in ('grid','pilot02')}
    discrepancies=[]
    for j,i in enumerate(order):
        rgb=open_rgb(i)
        for key in stats:
            dest=folder/f'{i:05}-{key}.json'
            if not dest.is_file():
                out=live.detect(model,net,rgb,key,1)
                sync()
                put(dest,outcome(frames[i],out))
            row=read(dest)
            saved=ref[i]['results'][key]
            a,b=prediction_output(row),prediction_output(saved)
            test=dict(identical=row['detections']==saved['detections'],
                      close=a.shape==b.shape and np.allclose(a,b,rtol=0,atol=1e-4),
                      same_matching=[x[5] for x in row['detections']]==[x[5] for x in saved['detections']],
                      same_plans=row['origins']==saved['origins'] and row['tile']==saved['tile'])
            if not all(test.values()):discrepancies.append(dict(id=i,method=key,**test))
            stats[key].update(dict(frames=1,tp=row['tp'],fp=row['fp'],fn=row['fn'],**{k:int(v) for k,v in test.items()}))
        if (j+1)%25==0:status('replication',completed=j+1)
    result=dict(stats=stats,discrepancies=discrepancies,exact=not discrepancies)
    put(ROOT/'replication.json',result)
    status('replication_complete',stats=stats,discrepancies=len(discrepancies))


def main():
    cfg=read(ROOT/'config.json')
    order=read(I/'order.json')
    frames={key:{x['id']:x for x in rows} for key,rows in read(I/'frames.json').items()}
    ref={x['id']:x['results']['pilot02']['tile'] for x in read(I/'frozen25.json')['frames']}
    ref.update({x['id']:x['dynamic']['tile'] for x in read(BASE/'comparisons/songdo02-pilot/report.json')['frames']})
    branches={i:'weak' if side==1536 else 'strong' for i,side in ref.items()}
    for line in (ROOT/'before.sha256').read_text().splitlines():
        checksum,name=line.split('  ',1)
        if sha(ROOT/name)!=checksum:raise ValueError('Changed after registration: '+name)
    rt=runtime(cfg)
    bad={}
    probes=[]
    for b in (1,2,4,8,15):
        try:
            probes.append(api_probe(rt,b,cfg['warmup'][0]))
            status('api_probe',**probes[-1])
        except (RuntimeError,MemoryError,ValueError) as exc:
            if b==1:raise
            bad[b]=repr(exc)
            status('skip',batch=b,error=repr(exc))
            import torch
            torch.mps.empty_cache()
    put(ROOT/'api.json',dict(probes=probes,skipped=bad))
    select(rt,cfg,frames['validation'],bad)
    measure_set(rt,cfg,'pilot01',order['pilot01'],frames['pilot01'],cfg['pilot01'],branches,bad)
    reproduce(rt,cfg,frames['evaluation'],order['evaluation'])
    measure_set(rt,cfg,'evaluation',order['evaluation'],frames['evaluation'],cfg['evaluation'],branches,bad)
    profile=[]
    for i in cfg['validation_profile']:
        rgb=open_rgb(i)
        for key,b in cfg['evaluation']:
            if b not in bad:
                profile.append(dict(id=i,method=key,batch=b,**live.profile(*rt,rgb,key,b),**memory()))
    dump_csv(ROOT/'profile.csv',profile)
    status('latency_complete',skipped=bad)
    from .audit04 import run_audit
    run_audit(rt,cfg,frames,order)
    status('inference_complete',skipped=bad)


if __name__=='__main__':
    from .freeze04 import require_run
    require_run("config.json", "inputs/frames.json", "before.sha256")
    try:main()
    except Exception as error:
        status('error',error=repr(error))
        traceback.print_exc()
        sys.exit(1)
