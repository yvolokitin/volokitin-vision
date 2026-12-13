"""Recompute the B=1 replay independently, including raw GT matches and live equality."""
from pathlib import Path
import argparse, csv, json, os
from collections import Counter
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def edge_hit(d,frame,w,h):
    x,y,x2,y2,score=d[:5]
    if not .15 < score <= .25:
        return False
    for u,v in frame['origins']:
        r=u+frame['tile']
        b=v+frame['tile']
        if u<=x<x2<=r and v<=y<y2<=b:
            if ((u!=0 and x-u<=4) or (v!=0 and y-v<=4) or
                (r!=w and r-x2<=4) or (b!=h and b-y2<=4)):
                return True
    return False


def assign(pred,boxes):
    gt=np.asarray(boxes,float).reshape(-1,4)
    if not len(gt):
        return [-1]*len(pred)
    left,top,w,h=gt.T
    result=[]
    free=np.ones(len(gt),dtype=bool)
    for x1,y1,x2,y2,*_ in pred:
        common=(np.minimum(x2,left+w)-np.maximum(x1,left)).clip(min=0)*(
                np.minimum(y2,top+h)-np.maximum(y1,top)).clip(min=0)
        overlap=common/(w*h+(x2-x1)*(y2-y1)-common)
        overlap[~free]=0
        j=int(np.argmax(overlap))
        if overlap[j]>=.5:
            free[j]=False
            result.append(j)
        else:
            result.append(-1)
    return result


def verify(run,compare_live):
    base=Path(os.environ.get('BASE',run.parents[1]/'pilot04/20261212T234025Z-m4'))
    totals=read(run/'replay.json')
    frames=read(run/'inputs/frames.json')['evaluation']
    output={}
    rows={}
    removed={}
    swaps={}
    for m in ['six_support','pilot04','grid_support']:
        summary=Counter()
        lost=[]
        changed=[]
        for f in frames:
            i=f['id']
            row=read(base/'records/evaluation'/f'{i:05}-{m}-b1-r1.json')
            det=row['detections']
            truth=f['boxes']
            old=assign(det,truth)
            assert old==[p[5] for p in det]
            take=[edge_hit(d,row,f['width'],f['height']) for d in det]
            keep=[k for k,z in enumerate(take) if not z]
            gone=[k for k,z in enumerate(take) if z]
            for k in gone:removed[m,i,k]=det[k]
            new=assign([det[k] for k in keep],truth)
            for k,j in zip(keep,new,strict=True):
                if old[k]!=j:
                    swaps[m,i,k]=old[k],j
            expected=[det[k][:5]+[j] for k,j in zip(keep,new,strict=True)]
            if compare_live:
                measured=read(run/'records/edge'/f'{i:05}-{m}_edge-b8-r1.json')
                if expected!=measured['detections']:
                    changed.append(i)
            a=set(old)-{-1}
            b=set(new)-{-1}
            lost.extend((i,j) for j in sorted(a-b))
            snapshot=read(run/'replay'/f'{i:05}-{m}.json')
            assert snapshot['removed']==gone and snapshot['kept']==keep and snapshot['assigned']==new
            assert snapshot['lost_ids']==sorted(a-b) and snapshot['gained_ids']==sorted(b-a)
            stats=dict(removed=len(gone),removed_tp=sum(old[k]>=0 for k in gone),removed_fp=sum(old[k]==-1 for k in gone),
                       tp=len(b),fp=new.count(-1),fn=len(truth)-len(b),original_tp=len(a),original_fp=old.count(-1),
                       gained=len(b-a),lost=len(a-b),reassigned=sum(new[j]!=old[k] for j,k in enumerate(keep)))
            assert stats==snapshot['stats']
            summary.update(stats)
            rows[m,i]=stats
        assert dict(summary)==totals[m]['full']
        output[m]=dict(summary=summary,lost=lost,live_B8_changed_frames=changed if compare_live else None)
    for name,expected in [('replay_removed',removed),('replay_reassigned',swaps),('replay_frames',rows)]:
        with (run/(name+'.csv')).open() as stream:
            for r in csv.DictReader(stream):
                key=(r['method'],int(r['id']))
                if name=='replay_frames':
                    assert all(int(r[k])==v for k,v in expected.pop(key).items())
                else:
                    values=expected.pop((*key,int(r['rank'])))
                    fields=('x','y','x2','y2','score','previous_gt') if name=='replay_removed' else ('previous_gt','new_gt')
                    assert list(values)==[float(r[k]) for k in fields]
        assert not expected
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--live',action='store_true')
    a=p.parse_args()
    print(json.dumps(verify(a.run.resolve(),a.live),indent=2))
