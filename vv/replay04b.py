"""Post-hoc geometry on stored first passes. No inherited latency."""
from collections import Counter
import json
import numpy as np
from .compare import assignments
from .freeze04b import ROOT, PARENT, I, read
from .inference04b import removed_indices
from .run04 import dump_csv, put, prediction_output


def replay(row, source, rounded=False):
    pred = prediction_output(row)
    if rounded:
        pred = np.array([[round(x,2),round(y,2),round(x2,2),round(y2,2),round(s,5)]
                         for x,y,x2,y2,s in pred],dtype=float).reshape(-1,5)
    removed = removed_indices(pred,row['origins'],row['tile'],(source['width'],source['height']))
    keep = np.delete(np.arange(len(pred)),removed)
    old = np.array([d[-1] for d in row['detections']],dtype=int)
    if not rounded and not np.array_equal(old,assignments(pred,source['boxes'])):
        raise ValueError('Unreproducible parent matching')
    new = assignments(pred[keep],source['boxes'])
    dropped_tp = int((old[removed]>=0).sum())
    tp = int((new>=0).sum())
    a,b = set(old[old>=0]),set(new[new>=0])
    stats = dict(removed=len(removed),removed_tp=dropped_tp,removed_fp=len(removed)-dropped_tp,
                 tp=tp,fp=len(new)-tp,fn=len(source['boxes'])-tp,original_tp=row['tp'],original_fp=row['fp'],
                 gained=len(b-a),lost=len(a-b),reassigned=int((new!=old[keep]).sum()))
    return dict(stats=stats,removed=removed.tolist(),kept=keep.tolist(),assigned=new.tolist(),
                gained_ids=sorted(map(int,b-a)),lost_ids=sorted(map(int,a-b)))


def main():
    cfg=read(ROOT/'config.json')
    frames=read(I/'frames.json')['evaluation']
    rows,details,changes,totals=[],[],[],{}
    for method in cfg['replay_methods']:
        total,rounded_total=Counter(),Counter()
        diffs=[]
        for f in frames:
            i=f['id']
            row=read(PARENT/'records/evaluation'/f'{i:05}-{method}-b1-r1.json')
            assert row['id']==i and row['batch']==row['repeat']==1
            r=replay(row,f)
            h=replay(row,f,True)
            tag=dict(method=method,id=i,group=f['group'])
            rows.append(dict(**tag,**r['stats'],gained_ids=json.dumps(r['gained_ids']),
                             lost_ids=json.dumps(r['lost_ids']),rounded_same=r==h))
            if r!=h:
                diffs.append(dict(id=i,full=r,rounded=h))
            total.update(r['stats'])
            rounded_total.update(h['stats'])
            for k in r['removed']:
                x,y,x2,y2,score,j=row['detections'][k]
                details.append(dict(**tag,rank=k,x=x,y=y,x2=x2,y2=y2,score=score,previous_gt=j))
            for k,j in zip(r['kept'],r['assigned'],strict=True):
                previous=row['detections'][k][-1]
                if previous!=j:
                    changes.append(dict(**tag,rank=k,previous_gt=previous,new_gt=j))
            put(ROOT/'replay'/f'{i:05}-{method}.json',dict(**tag,**r))
        expected=cfg['expected_replay'].get(method,{})
        totals[method]=dict(full=total,rounded=rounded_total,differences=diffs,expected=expected,
                            matches_expectation=all(total[k]==v for k,v in expected.items()) if expected else None)
        print(method,dict(total),'rounded differences:',[x['id'] for x in diffs],flush=True)
    for name,data in [('replay_frames',rows),('replay_removed',details),('replay_reassigned',changes)]:
        dump_csv(ROOT/(name+'.csv'),data)
    put(ROOT/'replay.json',totals)


if __name__=='__main__':
    from .freeze04 import require_run
    require_run("config.json", "inputs/frames.json", "replay.sha256")
    main()
