"""Pilot 04c. Exploratory, paired comparison of frozen policies on one CUDA device."""
import csv, hashlib, json, os, random, sys
from pathlib import Path
from zipfile import ZipFile
from statistics import mean
from vv import fast04c as live_c
from vv import inference04b as previous
from vv.prepare import windows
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
METHODS=('native_grid','native_six','linear_grid','linear_six','area_grid','area_six','area_small','linear_small')
GRIDS=('native_grid','linear_grid','area_grid')
GEOMETRY={'grid':(1024,832,15),'six':(1408,1216,6),'small':(1344,1248,6)}
CHOICES={m:([8,15] if m in GRIDS else [8]) for m in METHODS}
VALIDATION=[(m,b) for m in METHODS for b in CHOICES[m]]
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
    prof=cfg['validation_selection']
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
    mac=read('experiments/config04b.json')
    for key in ('warmup','validation_selection','model','detector_sha256','selector_sha256','policy','grids','threshold','floor','gate','gate_size','seed','repeats','quality_repeat'):
        check(mac[key]==cfg[key], 'Reference mismatch '+key)
    check(len(set(prof))==12 and not set(warm)&set(prof),'Bad validation subsets')
    cfg={k:cfg[k] for k in ('seed' ,'model','torch_threads','resolution','threshold','floor','gate','gate_size','nms_iou','iou','policy','grids','repeats','quality_repeat','warmup','validation_selection','speedup','max_abs_precision_pp','min_recall_pp')}
    cfg.update(series={'validation':VALIDATION},selection_candidates=CHOICES,band_px=mac['band_px'],geometry=GEOMETRY,
               code_sha256={str(p.relative_to(ROOT)):sha(p) for p in list((ROOT/'vv').glob('*.py'))+[ROOT/'bench.py',ROOT/'experiments/config04b.json']},
               order=order,sha256={k:h for k,(p,h) in paths.items()},device='cuda',
               input='RGB, excluding decode, metrics and profiling',reference='RTX03 frozen25')
    return cfg,rows

def rgb(f):
    with Image.open(IMAGES/f['file_name']) as im: return im.convert('RGB')

def runtime(cfg):
    import torch
    cfg['resize']=live_c.configure_resize()
    print('Resize backend',cfg['resize'],flush=True)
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

def write_table(name,rows):
    with (OUT/name).open('x',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def compact(x):return json.dumps(x,separators=(',',':'),allow_nan=False)
def warm(rt,modes,cfg,rows):
    for i in cfg['warmup']:
        im=rgb(rows[i])
        for method,b in modes:
            live_c.detect(*rt[:2],im,method,b)
            rt[2]()


def geometry(method,batch,w,h,result):
    pred,tile,origins,batches=result
    side,stride,n=GEOMETRY[method.split('_')[1]]
    exp=windows(w,h,side,stride)
    check(sorted((w,h))==[2160,3840] and len(exp)==n and tile==side and
          np.array_equal(np.asarray(origins),np.asarray(exp)),f'Window mismatch for {method}')
    check(list(batches)==[min(batch,n-j) for j in range(0,n,batch)],f'Invalid batches in {method}')
    check(pred.ndim==2 and pred.shape[1]==5 and np.isfinite(pred).all(),'Invalid boxes')
    check((pred[1:,4]<=pred[:-1,4]).all() and (pred[:,2:4]>pred[:,:2]).all() and
          (pred[:,:2]>=0).all() and (pred[:,2:4]<=[w,h]).all(),f'Invalid output order or size for {method}')
    if method in GRIDS:
        check((pred[:,4]>.25).all(),'Unexpected weak detections on grid')
    else:
        check((pred[:,4]>.15).all() and len(previous.removed_indices(pred,origins,tile,(w,h)))==0,'Unexpected weak edge boxes')

def probe(rt,cfg,rows):
    model,net,sync=rt
    check(all(x.device.type=='cpu' for x in net.parameters()),'Selector must stay on CPU')
    im=rgb(rows[cfg['warmup'][0]])
    for method,b in VALIDATION:
        dims=[]
        def record(module,args):
            check(args[0].device.type=='cuda','Expected CUDA batch')
            dims.append(list(args[0].shape))
        hook=model.model.model.register_forward_pre_hook(record)
        try:
            result=live_c.detect(model,net,im,method,b)
            sync()
        finally:hook.remove()
        geometry(method,b,*im.size,result)
        check(dims==[[n,3,512,512] for n in result[3]],f'Network batch mismatch {dims}')
        cfg.setdefault('observed_batches',{})[method+'_'+str(b)]=dims
        if method in ('native_six','native_grid'):
            old=previous.detect(model,net,im,'grid' if method in GRIDS else 'six_support_edge',b)
            sync()
            check(all(np.array_equal(a,b) for a,b in zip(result,old,strict=True)),f'Native vs 04b check failed {method}')
    cfg['native_reference_probe']='strict and sequential support+edge agree exactly'

def rotate(modes,j,rep):
    shift=(j+rep-1)%len(modes)
    order=modes[shift:]+modes[:shift]
    reverse=(j//len(modes)+rep-1)%2
    return order[::-1] if reverse else order

def observe(f,series,key,rep,pos,ms,result):
    method,b=key
    pred,tile,origins,batches=result
    check(batches==[min(b,len(origins)-j) for j in range(0,len(origins),b)] and batches and
          np.isfinite(pred).all() and np.isfinite(ms) and ms>0,'Invalid measurement')
    idx=assignments(pred,f['boxes'])
    hits=sorted(int(v) for v in idx if v>=0)
    det=np.column_stack((pred,idx)).tolist()
    origins=[list(map(int,p)) for p in origins]
    fingerprint=hashlib.sha256(compact([tile,origins,batches,det]).encode()).hexdigest()
    return dict(series=series,method=method,batch=b,id=f['id'],group=f['group'],repeat=rep,position=pos,
                gt=len(f['boxes']),tp=len(hits),fp=len(pred)-len(hits),fn=len(f['boxes'])-len(hits),
                ms=ms,tile=tile,windows=len(origins),calls=len(batches),batches=compact(batches),
                origins=compact(origins),matched=compact(hits),sha256=fingerprint,
                detections=compact(det))

def series_run(rt,cfg,rows,s,ids,modes):
    print(f'{s} · {len(modes)} режимов · {len(ids)} кадров',flush=True)
    warm(rt,modes,cfg,rows)
    out={}
    with (OUT/(s+'.csv')).open('x',newline='') as fp:
        writer=None
        for j,i in enumerate(ids):
            im=rgb(rows[i])
            for rep in (1,2,3):
                for pos,(m,b) in enumerate(rotate(modes,j,rep)):
                    ms,res=live_c.measure(*rt,im,m,b)
                    geometry(m,b,*im.size,res)
                    row=observe(rows[i],s,(m,b),rep,pos,ms,res)
                    out[s,m,b,i,rep]=row
                    if writer is None:
                        writer=csv.DictWriter(fp,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            fp.flush()
            if j==0 or (j+1)%10==0 or j+1==len(ids):
                print(f'{s} · готово {j+1}/{len(ids)}',flush=True)
    check(len(out)==3*len(ids)*len(modes),'Incomplete series')
    return out

def select(cfg,val):
    selected,means={},{}
    for method,bs in cfg['selection_candidates'].items():
        means[method]={b:mean(val['validation',method,b,i,r]['ms'] for i in cfg['validation_selection'] for r in (1,2,3)) for b in bs}
        selected[method]=min(bs,key=lambda b:(means[method][b],b))
    fastest=min(GRIDS,key=lambda m:(means[m][selected[m]],m))
    dump('selection.json',dict(selected=selected,mean_ms=means,ids=cfg['validation_selection'],fastest_grid=fastest))
    print('Validation · выбор пакета',selected,'· самая быстрая строгая сетка',fastest,flush=True)
    return selected,fastest

def stats(data,key,ids):
    first=[data[*key,i,1] for i in ids]
    tp,fp,fn,gt=[sum(x[f] for x in first) for f in ('tp','fp','fn','gt')]
    check(tp+fn==gt and gt>0,'Invalid GT')
    ms=[mean(data[*key,i,r]['ms'] for r in (1,2,3)) for i in ids]
    return dict(series=key[0],method=key[1],batch=key[2],frames=len(ids),gt=gt,tp=tp,fp=fp,fn=fn,
                precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/gt,
                windows=mean(x['windows'] for x in first),calls=mean(x['calls'] for x in first),
                mean_ms=mean(ms),median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),fps=1000/mean(ms),
                **{f'mean_r{r}':mean(data[*key,i,r]['ms'] for i in ids) for r in (1,2,3)}),ms

def audit_repeat(data):
    def changes(m):
        rows=[(row,data[s,m,b,i,1]) for (s,k,b,i,r),row in data.items() if k==m and r!=1]
        return dict(checks=len(rows),outputs=sum(x['sha256']!=base['sha256'] for x,base in rows),
                    outcomes=sum((x['matched'],x['fp'])!=(base['matched'],base['fp']) for x,base in rows))
    return {m:changes(m) for m in METHODS}

def summarize(cfg,rows,data,val,selected,fastest):
    ids=cfg['order']
    audit=dict(validation=audit_repeat(val),evaluation=audit_repeat(data),
               records=len(data),validation_records=len(val),ordered_interleaving=True,
               methods=list(METHODS),candidate_selection='none, exploratory')
    check(len(data)==4200 and len(val)==396,'Incomplete timing coverage')
    for s,src,frames in [('validation',val,cfg['validation_selection']),('evaluation',data,ids)]:
        for i in frames:
            for r in (1,2,3):
                check(all(src[s,m,b,i,r]['position']==p for p,(m,b) in enumerate(rotate(cfg['series'][s],frames.index(i),r))),'Bad order')
    audit['valid']=not any(x['outputs'] for name in ('validation','evaluation') for x in audit[name].values())
    dump('audit.json',audit)
    groups=sorted({rows[i]['group'] for i in ids})
    check(len(groups)==4,'Group count mismatch')
    scopes=[('all','all',ids)]+[(s,g,[i for i in ids if (rows[i]['group']==g)==(s=='group')])
        for g in groups for s in ('group','leave_one_out')]
    out=[]
    for scope,g,subset in scopes:
        res={m:stats(data,('evaluation',m,b),subset) for m,b in selected.items()}
        for name,(a,ts) in res.items():
            eq=name.split('_')[0]+'_grid'
            row=dict(a,scope=scope,group=g,matched_grid=eq,fastest_grid=fastest,
                     output_changes=audit['evaluation'][name]['outputs'] if scope=='all' else '',
                     outcome_changes=audit['evaluation'][name]['outcomes'] if scope=='all' else '')
            tests=[]
            for suffix,base in [('',eq),('_fastest',fastest),('_native_grid','native_grid'),('_native_six','native_six')]:
                z,bt=res[base]
                dp=(a['precision']-z['precision'])*100
                dr=(a['recall']-z['recall'])*100
                speed=z['mean_ms']/a['mean_ms']
                compatible=abs(dp)<=1 and dr>=-2
                gate=speed>=2 and compatible
                metrics=dict(base_batch=z['batch'],speedup=speed,delta_precision_pp=dp,delta_recall_pp=dr,
                    delta_tp=a['tp']-z['tp'],delta_fp=a['fp']-z['fp'],delta_ms=a['mean_ms']-z['mean_ms'],
                    frames_2x=sum(u>=2*v for u,v in zip(bt,ts,strict=True)),quality_ok=compatible,meets_goal=gate)
                row.update({k+suffix:v for k,v in metrics.items()})
                if base!='native_six':tests.append(gate)
            row['strong_goal']=all(tests) and name not in GRIDS
            row['consistent']=audit['valid']
            out.append(row)
    write_table('summary.csv',[r for r in out if r['scope']=='all'])
    write_table('groups.csv',[r for r in out if r['scope']!='all'])
    write_table('validation_summary.csv',[stats(val,('validation',m,b),cfg['validation_selection'])[0] for m,b in VALIDATION])
    lines=['Pilot 04c · одна RTX 3090 · 175 знакомых кадров · 3 повтора. Поиск, без выбора победителя.',
           'Resize backend '+compact(cfg['resize']), 'Validation · строгие сетки '+compact({k:selected[k] for k in GRIDS})+
           f' · быстрейшая по validation {fastest}.',
           'x1, ΔP1, ΔR1 — к сетке с той же обработкой. x2 — к быстрейшей. ΔP0, ΔR0 — к native_grid.',
           'Метод          B     мс    TP    FP    FN     x1    ΔP1    ΔR1    x2    ΔP0    ΔR0  сильный критерий']
    for a in out:
        if a['scope']!='all':continue
        lines.append('{method:13} {batch:2} {mean_ms:6.2f} {tp:5} {fp:5} {fn:5} {speedup:6.3f} {delta_precision_pp:6.2f} {delta_recall_pp:6.2f} {speedup_fastest:6.3f} {delta_precision_pp_native_grid:6.2f} {delta_recall_pp_native_grid:6.2f}   '.format(**a)+('да' if a['strong_goal'] else '—'))
    lines.append('Сильный критерий · ≥2×, |ΔP| ≤1 п.п. и ΔR ≥−2 п.п. одновременно к трём сеткам сравнения.')
    lines.append('По группам · результаты к сетке с той же обработкой, ΔP и ΔR в п.п.')
    for a in out:
        if a['scope']=='group' and a['method'] not in GRIDS:
            lines.append('{method:13} {group:24} {speedup:.3f}x    ΔP {delta_precision_pp:+.2f}    ΔR {delta_recall_pp:+.2f}'.format(**a))
    lines.append('Совпадение повторов по рамкам и результатам: '+('да' if audit['valid'] else 'НЕТ. До выводов проверить audit.json.'))
    text='\n'.join(lines)+'\n'
    (OUT/'summary.txt').write_text(text)
    print(text,flush=True)

def main():
    from datetime import datetime, timezone
    from time import perf_counter
    OUT.mkdir()
    cfg,rows=verify()
    def utc():return datetime.now(timezone.utc).isoformat()
    ledger=dict(experiment='VV-RTX04c',devices=1,started_utc=utc(),phase_wall_s={},
        metric='Wall time of one GPU job from model initialization, including warmup and CPU. Not kernel active seconds.')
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
        probe(rt,cfg,rows)
        dump('config.json',cfg)
        tick('probe')
        val=series_run(rt,cfg,rows,'validation',cfg['validation_selection'],VALIDATION)
        selected,fastest=select(cfg,val)
        cfg['series']['evaluation']=list(selected.items())
        cfg['fastest_validation_grid']=fastest
        dump('config.json',cfg)
        tick('validation')
        (ROOT/'READY').touch()
        data=series_run(rt,cfg,rows,'evaluation',cfg['order'],cfg['series']['evaluation'])
        tick('evaluation')
        ledger.update(measurements=len(data),validation_measurements=len(val),
                      measured_rgb_to_output_s=sum(x['ms'] for x in data.values())/1000,
                      validation_rgb_to_output_s=sum(x['ms'] for x in val.values())/1000)
        summarize(cfg,rows,data,val,selected,fastest)
        rt[2]()
        tick('summary')
        ok=True
    finally:
        sec=perf_counter()-start
        ledger.update(ended_utc=utc(),job_wall_s=sec,job_gpu_hours=sec/3600,completed=ok,kernel_active_s=None)
        dump('gpu_time.json',ledger)
        if ok:
            message=f'Время задания на одной RTX 3090 с учётом CPU и прогрева {sec/60:.2f} мин ({sec/3600:.4f} GPU·ч).'
            print(message,flush=True)
            with (OUT/'summary.txt').open('a') as f:print(message,file=f)

if __name__=='__main__':main()
