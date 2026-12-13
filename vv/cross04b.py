"""Prespecified interleaved timing check, independent of the primary CSVs."""
import fcntl
import json
from datetime import datetime,timezone
import sys
import traceback
from . import run04
from . import inference04b as live
from .freeze04b import ROOT, I, read, sha
from .run04b import identical, record_path

OUT=ROOT/'cross'
MODES=[('main','grid',15),('main','pilot04',8),('thread','six_support_edge_thread',8)]


def status(stage,**kw):
    d=dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**kw)
    run04.put(OUT/'status.json',d)
    print(json.dumps(d),flush=True)


def main():
    for manifest in ('protocol.sha256','replay.sha256','measurement.sha256','cross/before.sha256'):
        for line in (ROOT/manifest).read_text().splitlines():
            h,name=line.split('  ',1)
            assert sha(ROOT/name)==h
    assert read(ROOT/'selection.json')['selected']['grid']==15
    assert read(ROOT/'thread_evaluation.json')['ok']
    cfg=read(ROOT/'config.json')
    order=read(I/'order.json')['evaluation']
    source={f['id']:f for f in read(I/'frames.json')['evaluation']}
    run04.status=status
    rt=run04.runtime(cfg)
    for i in cfg['warmup']:
        rgb=run04.open_rgb(i)
        for _,m,b in MODES:
            live.detect(*rt[:2],rgb,m,b)
            rt[2]()
    diffs=[]
    for j,i in enumerate(order):
        rgb=run04.open_rgb(i)
        for r in (1,2,3):
            offset=(j+r-1)%3
            block=MODES[offset:]+MODES[:offset]
            if j%2:block.reverse()
            for pos,(s,m,b) in enumerate(block):
                path=OUT/'records'/f'{i:05}-{m}-b{b}-r{r}.json'
                if not path.exists():
                    ms,result=live.measure(*rt,rgb,m,b)
                    row=dict(run04.outcome(source[i],result),method=m,batch=b,repeat=r,position=pos,ms=ms)
                    run04.put(path,row)
                row=read(path)
                assert (row['method'],row['batch'],row['repeat'],row['position'])==(m,b,r,pos)
                if not identical(row,read(record_path(s,i,m,b,r))):
                    diffs.append(dict(id=i,method=m,repeat=r))
        if j==0 or (j+1)%10==0 or j+1==len(order):
            status('cross',frames=j+1,changed=len(diffs))
    status('complete',frames=len(order),differences=diffs)


if __name__=='__main__':
    from .freeze04 import require_run
    require_run("config.json", "inputs/frames.json", "cross/before.sha256")
    with (ROOT/'cache/device.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except BaseException as e:
            status('error',error=repr(e))
            traceback.print_exc()
            sys.exit(1)
