"""One-GPU comparison using the unchanged Pilot 04 Mac inference path."""
import csv, hashlib, json, os, random, sys
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
import numpy as np
from PIL import Image
from vv import inference04 as live
from vv.compare import assignments
from vv.selector import load_weights

OLD = Path.home() / "vv-rtx03"
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
IMAGES = OLD / "data/songdo-v2/train/images"
NET = ROOT / "inputs/baseline02/runs/m4-selector108/selector.pt"
WEIGHT = ROOT / "weights/rf-detr-small.pth"
METHODS = ("grid", "fixed", "six", "pilot02", "pilot04", "pilot02_strict",
           "pilot04_strict", "grid_support", "six_support")
MODES = [(k,b) for b in (1,8) for k in METHODS]

def check(test,msg):
    if not test: raise RuntimeError(msg)

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))

def read(name): return json.loads((ROOT/name).read_bytes())

def verify():
    cfg=read('experiments/config04.json')
    paths={'mac_config':('experiments/config04.json','5c21438d53c7c47be5e3f2a121a10b50d3e04da9130331eb5a5dae33e1b6a632'),
           'inference04':('vv/inference04.py','8339bec871d3731b4fcd6d5054b9c06182d7a08e5934246a837cd2ac43ff0e06'),
           'manifest':('inputs/manifest.json','1fcd3e1144a9af778b64921f69c1910331500d05b88dbb3012834bf1520f1db0'),
           'selector':(NET,cfg['selector_sha256']),'detector':(WEIGHT,cfg['detector_sha256'])}
    for path,expected in paths.values(): check(sha(ROOT/path)==expected, f'Checksum mismatch {path}')
    check(Path(live.__file__).resolve()==ROOT/'vv/inference04.py','Unexpected imports')
    check(asdict(live.dynamic.Policy())==cfg['policy'],'Unexpected policy')
    manifest=read('inputs/manifest.json')
    check(sha(ROOT/'inputs/index1000.json')==manifest['index_sha256'],'JPEG index mismatch')
    images={r["file"]:r['jpeg_sha256'] for r in read('inputs/index1000.json')}
    rows={x['id']:x for x in manifest['frames']}
    order=[i for i,f in rows.items() if f['split']=='evaluation']
    check(len(order)==175 and sum(len(rows[i]['boxes']) for i in order)==6212,'Unexpected split')
    order=np.random.default_rng(42).permutation(order).tolist()
    warm=cfg['warmup']
    prof=cfg['validation_profile']
    check(all(rows[i]['split']=='validation' for i in warm+prof),'Unexpected validation frame')
    for i in order+warm+prof:
        name=rows[i]['file_name']
        check(sha(IMAGES/name)==images[name], 'JPEG mismatch '+name)
    with ZipFile(OLD/'results.zip') as z:
        old=json.loads(z.read('frozen25/report.json'))
        points=json.loads(z.read('frozen25/points.json'))
        env=json.loads(z.read('environment.json'))
    check(env['device']=='cuda' and points['thresholds']=={'grid':.25,'pilot02':.25},'Unexpected reference')
    ref={f['id']:f for f in old['frames']}
    check(set(ref)==set(order) and all(all(rows[i][k]==ref[i][k] for k in rows[i]) for i in order),'Reference IDs/GT mismatch')
    check(sum(f['results']['pilot02']['tile']==1536 for f in ref.values())==65,'Reference fallback mismatch')
    cfg={k:cfg[k] for k in ('seed','model','torch_threads','resolution','threshold','floor','gate','gate_size','nms_iou','iou','policy','grids','repeats','quality_repeat','warmup','validation_profile','speedup','max_abs_precision_pp','min_recall_pp')}
    cfg.update(modes=MODES,order=order,sha256={k:h for k,(p,h) in paths.items()},device='cuda',
               input='RGB, excluding decode, metrics and profiling',reference='RTX03 frozen25')
    return cfg,rows,ref

def rgb(f):
    with Image.open(IMAGES/f['file_name']) as im: return im.convert('RGB')

def runtime(cfg):
    import torch
    from rfdetr import RFDETRSmall
    expected={'torch':'2.14.1+cu126','torchvision':'0.29.1+cu126','rfdetr':'1.13.2','supervision':'0.33.2','Pillow':'13.0.0','numpy':'2.5.5'}
    packages={p:version(p) for p in expected}
    check(expected==packages and np.__version__==expected['numpy'],str(packages))
    check(torch.cuda.is_available() and torch.cuda.device_count()==1 and '3090' in torch.cuda.get_device_name(0),'Expected one visible RTX 3090')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    net=load_weights(NET)
    model=RFDETRSmall(device='cuda')
    check(model.model.resolution==512 and model.model.device.type=='cuda','Expected CUDA, 512')
    cfg.update(gpu=torch.cuda.get_device_name(0),python=sys.version,versions=packages,cuda=torch.version.cuda)
    return model,net,torch.cuda.synchronize

def probe(rt,cfg,rows):
    model,net,sync=rt
    observed={}
    for i in cfg['warmup']:
        im=rgb(rows[i])
        for method,b in MODES:
            dims=[]
            hook=None
            if method=='grid' and i==cfg['warmup'][0]:
                hook=model.model.model.register_forward_pre_hook(lambda module,args:dims.append(list(args[0].shape)))
            try:
                result=live.detect(model,net,im,method,b)
                sync()
            finally:
                if hook is not None: hook.remove()
            if hook is not None:
                check(dims==[[n,3,512,512] for n in result[3]],'Batch mismatch '+str(dims))
                observed[str(b)]=dims
    return observed

def compact(x): return json.dumps(x,separators=(',',':'),allow_nan=False)

def sample(f,k,b,rep,pos,ms,result,ref):
    pred,tile,origins,batches=result
    check(sum(batches)==len(origins) and max(batches)<=b and np.isfinite(pred).all() and np.isfinite(ms) and ms>0,'Invalid measurement')
    idx=assignments(pred,f['boxes'])
    hits=sorted(int(v) for v in idx if v>=0)
    fp=len(pred)-len(hits)
    plan=[list(map(int,p)) for p in origins]
    branch='fallback' if ref['pilot02']['tile']==1536 else 'main'
    flags=dict(ref_plan='',ref_outcome='',ref_close='')
    if b==1 and k in ('grid','pilot02'):
        old=ref[k]
        det=np.asarray(old['detections']).reshape(-1,6)
        ids=sorted(int(v) for v in det[:,5] if v>=0)
        flags=dict(ref_plan=int(old['tile']==tile and old['origins']==plan),
                   ref_outcome=int(hits==ids and fp==len(det)-len(ids)),
                   ref_close=int(len(pred)==len(det) and np.allclose(pred,det[:,:5],rtol=0,atol=1e-4)))
    return dict(id=f['id'],group=f['group'],branch=branch,method=k,batch=b,repeat=rep,position=pos,
                ms=ms,tile=tile,windows=len(origins),calls=len(batches),batches=compact(batches),
                origins=compact(plan),tp=len(hits),fp=fp,fn=len(f['boxes'])-len(hits),matched=compact(hits),**flags)

def write_table(name,rows):
    with (OUT/name).open('x',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def measure(rt,cfg,rows,refs):
    data={}
    with (OUT/'frames.csv').open('x',newline='') as fp:
        writer=None
        for j,i in enumerate(cfg['order']):
            im=rgb(rows[i])
            for rep in range(1,4):
                shift=(j+rep-1)%len(MODES)
                order=MODES[shift:]+MODES[:shift]
                if (j//len(MODES)+rep-1)%2:order.reverse()
                for pos,(k,b) in enumerate(order):
                    ms,result=live.measure(*rt,im,k,b)
                    row=sample(rows[i],k,b,rep,pos,ms,result,refs[i]['results'])
                    data[k,b,rep,i]=row
                    if writer is None:
                        writer=csv.DictWriter(fp,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            fp.flush()
            if j==0 or (j+1)%5==0:print(f'Готово {j+1}/{len(cfg["order"])}',flush=True)
    return data

def outcome(row):return row['matched'],row['fp']

def summary(data,cfg):
    ids=cfg['order']
    stats={}
    checks={}
    lines=['Pilot 04 · 175 кадров · три повтора · качество по первому',
           'Метод             B     мс    ускор.   TP   FP   FN   ΔR п.п.  ΔP п.п.  цель']
    for k,b in MODES:
        first=[data[k,b,1,i] for i in ids]
        allrows=[data[k,b,r,i] for r in (1,2,3) for i in ids]
        tp,fp,fn=[sum(x[f] for x in first) for f in ('tp','fp','fn')]
        check(tp+fn==6212,'Unexpected GT count')
        ts=[x['ms'] for x in allrows]
        ms=float(np.mean(ts))
        P=tp/(tp+fp) if tp+fp else 0
        R=tp/(tp+fn)
        grid=stats.get(('grid',b),dict(mean_ms=ms,precision=P,recall=R))
        speed=grid['mean_ms']/ms
        dp=(P-grid['precision'])*100
        dr=(R-grid['recall'])*100
        passed=speed>=2 and abs(dp)<=1 and dr>=-2
        changes=sum(outcome(row)!=outcome(data[k,b,1,row['id']]) for row in allrows)
        bt=sum(outcome(row)!=outcome(data[k,1,1,row['id']]) for row in first)
        stats[k,b]=dict(method=k,batch=b,tp=tp,fp=fp,fn=fn,precision=P,recall=R,mean_ms=ms,
                        median_ms=float(np.median(ts)),p95_ms=float(np.percentile(ts,95)),fps=1000/ms,
                        windows=float(np.mean([x['windows'] for x in first])),speedup=speed,
                        delta_recall_pp=dr,delta_precision_pp=dp,goal=passed,
                        repeat_outcome_changes=changes,batch_outcome_changes=bt,
                        **{f'rep{r}_ms':float(np.mean([data[k,b,r,i]['ms'] for i in ids])) for r in (1,2,3)})
        if b==1 and k in ('grid','pilot02'):
            checks[k]={key:sum(1 for x in first if x[key]!=1) for key in ('ref_plan','ref_outcome','ref_close')}
        lines.append(f'{k:16} {b}  {ms:6.2f}   {speed:4.2f}x {tp:4} {fp:4} {fn:4}  {dr:7.2f}  {dp:7.2f}  '+('да' if passed else '—'))
    lines.append('Расхождения с frozen25 B=1 по первому повтору '+compact(checks))
    repeat=sum(r['repeat_outcome_changes'] for r in stats.values())
    lines.append(f'Изменений в повторах по ID или FP {repeat}')
    if repeat or any(c['ref_plan'] or c['ref_outcome'] for c in checks.values()):
        lines.append('ВНИМАНИЕ. Проверить расхождения перед выводами.')
    write_table('summary.csv',list(stats.values()))
    dump('audit.json',dict(frozen25_mismatches_first_repeat=checks,repeated_outcome_changes=repeat,rows=len(data)))
    text='\n'.join(lines)+'\n'
    (OUT/'summary.txt').write_text(text)
    print(text,flush=True)

def main():
    from datetime import datetime, timezone
    from time import perf_counter
    OUT.mkdir()
    cfg,rows,refs=verify()
    def utc(): return datetime.now(timezone.utc).isoformat()
    ledger=dict(experiment='VV-RTX04',devices=1,started_utc=utc(),phase_wall_s={},
                metric='One GPU job elapsed time. Includes model initialization, CPU work, warmup and profiling. Not kernel-active time. RGB timings are a subset.')
    start=last=perf_counter()
    def tick(phase):
        nonlocal last
        now=perf_counter()
        ledger['phase_wall_s'][phase]=now-last
        last=now
    ok=False
    try:
        rt=runtime(cfg)
        tick('init')
        cfg['observed_grid_shapes']=probe(rt,cfg,rows)
        dump('config.json',cfg)
        (ROOT/'READY').touch()
        tick('warmup')
        data=measure(rt,cfg,rows,refs)
        tick('paired')
        ledger['measured_rgb_to_output_s'] = sum(float(x['ms']) for x in data.values())/1000
        ledger['measurements']=len(data)
        summary(data,cfg)
        tick('summary')
        profile=[]
        try:
            for i in cfg['validation_profile']:
                im=rgb(rows[i])
                for k,b in MODES:
                    profile.append(dict(id=i,method=k,batch=b,**live.profile(*rt,im,k,b)))
            write_table('profile.csv',profile)
        except Exception as exc:
            # Keep the complete paired measurements even when an optional hook fails.
            import traceback
            traceback.print_exc()
            msg=f'Профиль неполный ({len(profile)} из {len(MODES)*len(cfg["validation_profile"])} строк). Основной замер завершён. {exc!r}'
            with (OUT/'summary.txt').open('a') as fp: print(msg,file=fp)
            audit=read('out/audit.json')
            dump('audit.json',dict(audit,profile_error=msg))
            if not (OUT/'profile.csv').exists():
                write_table('profile.csv',profile or [dict(error=repr(exc))])
        rt[2]()
        tick('profile')
        ok=True
    finally:
        sec=perf_counter()-start
        ledger.update(ended_utc=utc(),job_wall_s=sec,job_gpu_hours=sec/3600,completed=ok,kernel_active_s=None)
        dump('gpu_time.json',ledger)
        if ok:
            message=f'Время задания на одной RTX 3090 с учётом CPU и прогрева {sec/60:.2f} мин ({sec/3600:.4f} GPU·ч).'
            print(message,flush=True)
            with (OUT/'summary.txt').open('a') as f: print(message,file=f)

if __name__=='__main__': main()
