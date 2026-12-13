"""Non-timed diagnostic replay with the same crop sequence and batch boundaries."""
from collections import defaultdict, Counter
import csv
from pathlib import Path

import numpy as np
from . import inference04 as live
from .compare import assignments
from .metrics03 import classify,xyxy
from .freeze04 import ROOT,read
from .selector import heatmap


def trace_row(row,source,heat,raw,matched_pred):
    """Provide one row per missed GT. No annotation can influence window selection."""
    key=row['method']
    support=key in live.SUPPORT
    floor=float(np.float32(.15 if support else .25))
    final,merged,clean=live.postprocess(raw[raw[:,4]>floor],row['origins'],row['tile'],
                                       (source['width'],source['height']),heat,support)
    matches=assignments(final,source['boxes'])
    from_raw=final.shape==matched_pred.shape and np.allclose(final,matched_pred,atol=.0001,rtol=0)
    stored=np.array([p[5] for p in row['detections']],dtype=int)
    same=bool(from_raw and np.array_equal(matches,stored))
    ids=np.setdiff1d(np.arange(len(source['boxes'])),stored)
    gt=xyxy(source['boxes'])
    info=list(classify(gt,row['origins'],row['tile'],raw,merged,clean,matched_pred,stored,floor))
    if not same:
        # Never present a filter diagnosis as certain on a non-reproducible pass.
        for r in info:
            r['reason']='unresolved'
            r['detail']='replay_mismatch'
    if set(ids)!=set(r['gt_index'] for r in info) or len(info)!=row['fn']:
        raise ValueError(f"Unaccounted FN {row['id']}, {key}")
    return same,info


def run_audit(rt,cfg,frames,order):
    from .run04 import open_rgb,put,status,prediction_output
    model,net,sync=rt
    errors=[]
    totals=Counter()
    for cohort in ('pilot01','evaluation'):
        files=defaultdict(list)
        for file in sorted((ROOT/'records'/cohort).glob('*.json')):
            files[int(file.name.split('-')[0])].append(file)
        for j,i in enumerate(order[cohort]):
            out=ROOT/'audit'/cohort/f'{i:05}.json'
            if out.exists() and read(out)['records']==len(files[i]):
                data=read(out)
            else:
                rgb=open_rgb(i)
                heat=heatmap(net,rgb)
                source=frames[cohort][i]
                views={}
                traces={}
                data=dict(records=len(files[i]),misses=[],errors=[],checked=0,exact=0)
                for file in files[i]:
                    row=read(file)
                    method,batch=row['method'],row['batch']
                    side,origins=live.plan04(method,*rgb.size,heat)
                    if side!=row['tile'] or [list(o) for o in origins]!=row['origins']:
                        raise ValueError(f'Plan mismatch {file}')
                    plan=(side,tuple(origins),batch)
                    if plan not in views:
                        views[plan],actual=live.collect(model,rgb,side,origins,batch,0.)
                        sync()
                        if actual!=row['batches']:raise ValueError(f'Batch mismatch {file}')
                    prefix={key:row[key] for key in ('cohort','id','group','branch','method','batch','repeat')}
                    info_key=(plan,method,tuple(map(tuple,row['detections'])))
                    if info_key not in traces:
                        traces[info_key]=trace_row(row,source,heat,views[plan],prediction_output(row))
                    same,info=traces[info_key]
                    data['checked']+=1
                    data['exact']+=int(same)
                    if not same:data['errors'].append(prefix)
                    for item in info:
                        x,y,w,h=source['boxes'][item['gt_index']]
                        data['misses'].append(dict(**prefix,x=x,y=y,w=w,h=h,**item))
                data['unique_plans']=len(views)
                put(out,data)
            for k in ('records','checked','exact','unique_plans'):totals[k]+=data[k]
            errors.extend(data['errors'])
            if j%10==0 or j+1==len(order[cohort]):
                status('audit',cohort=cohort,completed=j+1,rows=totals['records'],discrepancies=len(errors))
    tmp=ROOT/'misses.partial'
    with tmp.open('w',newline='') as f:
        cols=('cohort id group branch method batch repeat x y w h gt_index reason detail visible '
              'best_iou best_matching_score above_floor after_nms after_seam after_support').split()
        writer=csv.DictWriter(f,fieldnames=cols,lineterminator='\n')
        writer.writeheader()
        for file in sorted((ROOT/'audit').glob('*/*.json')):
            writer.writerows(read(file)['misses'])
    tmp.replace(ROOT/'misses.csv')
    put(ROOT/'audit.json',dict(totals=totals,errors=errors,atol=.0001,rtol=0))
