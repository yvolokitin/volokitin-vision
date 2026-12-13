"""Verify live, counterbalanced follow-up against records; no inherited latency."""
from pathlib import Path
import math
import csv
import json
import sys
import numpy as np
import verify04 as core
from verify04b import inspect_row

root=Path(sys.argv[1]).resolve()
out=root/'cross'
assert core.load(out/'status.json')['stage']=='complete'
frames={f['id']:f for f in core.load(root/'inputs/frames.json')['evaluation']}
order=core.load(root/'inputs/order.json')['evaluation']
modes={'grid':('main',15),'pilot04':('main',8),'six_support_edge_thread':('thread',8)}
data={}
raw=[]
changes=[]


def write(name,items):
    tmp=out/(name+'.partial')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=items[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(items)
    tmp.replace(out/(name+'.csv'))


for p in sorted((out/'records').glob('*.json')):
    r=core.load(p)
    i,m,rep=r['id'],r['method'],r['repeat']
    assert (i,m,rep) not in data and i in frames and rep in (1,2,3) and m in modes
    s,b=modes[m]
    assert p.name==f'{i:05}-{m}-b{b}-r{rep}.json' and r['batch']==b
    j=order.index(i)
    pos=(list(modes).index(m)-j-rep+1)%3
    assert (2-pos if j%2 else pos)==r['position']
    inspect_row(r,frames[i])
    old=core.load(root/'records'/s/p.name)
    if any(old[k]!=r[k] for k in ('detections','origins','batches','tile')):
        changes.append(p.name)
    data[i,m,rep]=r
    raw.append({k:r[k] for k in ('id','group','method','batch','repeat','position','windows','calls','batches','tp','fp','fn','ms')})
assert len(data)==1575
write('timings',raw)
rows=[]
pooled={}
for i in frames:
    for m in modes:
        rr=[data[i,m,k] for k in (1,2,3)]
        assert sorted(r['position'] for r in rr)==[0,1,2]
        row=rr[0]
        record={k:row[k] for k in ('id','group','method','batch','windows','calls','tp','fp','fn')}
        record['mean_ms']=sum(r['ms'] for r in rr)/3
        pooled[i,m]=record
        rows.append(record)
write('frames',rows)
stats=[]
groups=sorted({r['group'] for r in frames.values()})
for scope,group in [('all','all')]+[(s,g) for s in ('group','leave_one_out') for g in groups]:
    ids=[i for i in frames if scope=='all' or (frames[i]['group']==group)==(scope=='group')]
    for m,(s,b) in modes.items():
        obs=[pooled[i,m] for i in ids]
        a=core.aggregate(obs)
        if m=='grid':
            ref=a
        ratio=core.relative(a,ref)
        twice=sum(pooled[i,'grid']['mean_ms']>=2*pooled[i,m]['mean_ms'] for i in ids)
        times=np.array([[data[i,m,k]['ms'] for k in (1,2,3)] for i in ids])
        values=times.mean(axis=1)
        assert np.allclose([a['mean_ms'],a['median_ms'],a['p95_ms']],[np.mean(values),np.median(values),np.percentile(values,95)],rtol=0,atol=1e-10)
        if not changes:
            original='summary.csv' if scope=='all' else 'groups.csv'
            [base]=[row for row in core.rows(root/original) if row['method']==m and int(row['batch'])==b and row['series']==s and row.get('scope','all')==scope and row.get('group','all')==group]
            for k in ('tp','fp','fn','total_windows','total_calls'):
                assert a[k]==int(base[k])
        stats.append(dict(method=m,batch=b,scope=scope,group=group,**a,**ratio,frames_2x=twice,
                          **{'mean_r'+str(k+1):float(z) for k,z in enumerate(times.mean(axis=0))}))
write('summary',stats)
print(json.dumps(dict(records=len(raw),modes=len(modes),balanced=True,changed=changes,all=[r for r in stats if r['scope']=='all']),indent=2))
