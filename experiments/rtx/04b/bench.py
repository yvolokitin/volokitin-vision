"""Pilot 04b, same inference code as Mac. Fresh measurements on one CUDA GPU."""
import csv, hashlib, json, os, random, sys
from pathlib import Path
from zipfile import ZipFile
from statistics import mean
from vv import inference04b as method04b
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
CAND='six_support_edge_thread'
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
    cfg.update(series=mac['series'],selection_candidates=mac['selection_candidates'],band_px=mac['band_px'],
               code_sha256={str(p.relative_to(ROOT)):sha(p) for p in list((ROOT/'vv').glob('*.py'))+[ROOT/'bench.py',ROOT/'experiments/config04b.json']},
               order=order,sha256={k:h for k,(p,h) in paths.items()},device='cuda',
               input='RGB, excluding decode, metrics and profiling',reference='RTX03 frozen25')
    return cfg,rows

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
            method04b.detect(*rt[:2],im,method,b)
            rt[2]()

def probe(rt,cfg,rows):
    model,net,sync=rt
    check(all(x.device.type=='cpu' for x in net.parameters()),'Selector must stay on CPU')
    im=rgb(rows[cfg['warmup'][0]])
    for method,b in [('grid',8),('grid',15),(CAND,8)]:
        dims=[]
        hook=model.model.model.register_forward_pre_hook(lambda module,args:dims.append(list(args[0].shape)))
        try:
            result=method04b.detect(model,net,im,method,b)
            sync()
        finally:hook.remove()
        check(dims==[[n,3,512,512] for n in result[3]],f'Network batch mismatch {dims}')
        cfg.setdefault('observed_batches',{})[method+'_'+str(b)]=dims
    for i in cfg['validation_selection']:
        im=rgb(rows[i])
        for method in ('six_support','six_support_edge'):
            outputs=[]
            for key in (method,method+'_thread'):
                res=method04b.detect(model,net,im,key,8)
                sync()
                outputs.append(res)
            a,b=outputs
            check(np.array_equal(a[0],b[0]) and a[1:]==b[1:],f'Selector mismatch in validation {method} {i}')
    cfg['thread_validation_pairs']=2*len(cfg['validation_selection'])

def rotate(modes,j,rep,cross):
    shift=(j+rep-1)%len(modes)
    order=modes[shift:]+modes[:shift]
    reverse=j%2 if cross else (j//len(modes)+rep-1)%2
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
                detections=compact(det) if rep==1 else '')

def series_run(rt,cfg,rows,s,ids,modes):
    print(f'{s} · {len(modes)} режимов · {len(ids)} кадров',flush=True)
    warm(rt,modes,cfg,rows)
    out={}
    with (OUT/(s+'.csv')).open('x',newline='') as fp:
        writer=None
        for j,i in enumerate(ids):
            im=rgb(rows[i])
            for rep in (1,2,3):
                for pos,(m,b) in enumerate(rotate(modes,j,rep,s=='cross')):
                    ms,res=method04b.measure(*rt,im,m,b)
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
    dump('selection.json',dict(selected=selected,mean_ms=means,ids=cfg['validation_selection']))
    print('Validation · строгая сетка B=',selected['grid'],flush=True)
    return selected

def same(data,key1,key2,ids):
    return sum(data[*key1,i,r]['sha256']!=data[*key2,i,r]['sha256'] for i in ids for r in (1,2,3))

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

def summarize(cfg,rows,data,selected,audit):
    ids=cfg['order']
    keys=[(s,m,b) for s,modes in cfg['series'].items() for m,b in modes]
    groups=sorted({rows[i]['group'] for i in ids})
    check(len(groups)==4,'Group count mismatch')
    scopes=[('all','all',ids)]+[(s,g,[i for i in ids if (rows[i]['group']==g)==(s=='group')])
        for g in groups for s in ('group','leave_one_out')]
    out=[]
    base=('main','grid',selected['grid'])
    for scope,g,subset in scopes:
        res={k:stats(data,k,subset) for k in keys}
        for key,(a,ts) in res.items():
            baseline=('cross','grid',selected['grid']) if key[0]=='cross' else base
            z,bt=res[baseline]
            dp=(a['precision']-z['precision'])*100
            dr=(a['recall']-z['recall'])*100
            speed=z['mean_ms']/a['mean_ms']
            same_edge=res['edge','grid_support_edge',8][0]
            strict8=res['main','grid',8][0]
            out.append(dict(a,scope=scope,group=g,base_series=baseline[0],grid_batch=baseline[2],
                            speedup=speed,delta_precision_pp=dp,delta_recall_pp=dr,
                            meets_goal=speed>=2 and abs(dp)<=1 and dr>=-2,
                            frames_2x=sum(u>=2*v for u,v in zip(bt,ts,strict=True)),
                            main_grid8_ratio=strict8['mean_ms']/a['mean_ms'] if key[0]!='cross' else '',
                            edge_grid_ratio=same_edge['mean_ms']/a['mean_ms'] if key[0]=='edge' else ''))
    write_table('summary.csv',[r for r in out if r['scope']=='all' and r['series']!='cross'])
    write_table('groups.csv',[r for r in out if r['scope']!='all' and r['series']!='cross'])
    write_table('cross_summary.csv',[r for r in out if r['series']=='cross'])
    audit['repeat_output_changes']=sum(row['sha256']!=data[s,m,b,i,1]['sha256'] for (s,m,b,i,r),row in data.items())
    audit['repeat_outcome_changes']=sum((row['matched'],row['fp'])!=(data[s,m,b,i,1]['matched'],data[s,m,b,i,1]['fp']) for (s,m,b,i,r),row in data.items())
    audit['cross_changes']={m:same(data,('cross',m,b),('thread' if m==CAND else 'main',m,b),ids)
                            for m,b in cfg['series']['cross']}
    audit['valid']=not (audit['repeat_output_changes'] or sum(audit['cross_changes'].values()) or sum(audit['thread_mismatches'].values()))
    audit['eval_records']=len(data)
    dump('audit.json',audit)
    lines=[f'Pilot 04b · одна RTX 3090 · 175 знакомых кадров · 3 повтора. Сетка по validation B={base[2]}.',
           'Серия    Метод                         B      мс    ускор.   TP   FP   FN  ΔR п.п.  ΔP п.п.  цель']
    for a in out:
        if a['scope']!='all':continue
        lines.append('{series:8} {method:28} {batch:2}  {mean_ms:6.2f}   {speedup:4.2f}x {tp:4} {fp:4} {fn:4} {delta_recall_pp:7.2f} {delta_precision_pp:7.2f}  '.format(**a)+('да' if a['meets_goal'] else '—'))
    lines.append('Cross · шесть окон, карта в потоке, край · изменение относительно строгой сетки той же серии')
    for a in out:
        if a['series']=='cross' and a['method']==CAND and a['scope']!='leave_one_out':
            lines.append('{group:26} {speedup:.3f}x   ΔP {delta_precision_pp:+.3f}   ΔR {delta_recall_pp:+.3f}   кадров ≥2× {frames_2x}/{frames}'.format(**a))
    lines.extend(['Проверки '+compact(audit),'Cross сравнивает методы внутри кадра. Для остальных серий время базы взято из main.'])
    if not audit['valid']:lines.append('ВНИМАНИЕ. Обнаружены различия выходов. Проверить audit.json до выводов.')
    text='\n'.join(lines)+'\n'
    (OUT/'summary.txt').write_text(text)
    print(text,flush=True)

def main():
    from datetime import datetime, timezone
    from time import perf_counter
    OUT.mkdir()
    cfg,rows=verify()
    def utc():return datetime.now(timezone.utc).isoformat()
    ledger=dict(experiment='VV-RTX04b',devices=1,started_utc=utc(),phase_wall_s={},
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
        val=series_run(rt,cfg,rows,'validation',cfg['validation_selection'],cfg['series']['main'])
        selected=select(cfg,val)
        cfg['series']['cross']=[['grid',selected['grid']],['pilot04',8],[CAND,8]]
        dump('config.json',cfg)
        tick('validation')
        (ROOT/'READY').touch()
        data={}
        for s in ('main','edge','thread','cross'):
            data.update(series_run(rt,cfg,rows,s,cfg['order'],cfg['series'][s]))
            tick(s)
        audit=dict(thread_validation_pairs=cfg['thread_validation_pairs'],thread_pairs=len(cfg['order'])*3*2,
                   thread_mismatches={m:same(data,('thread',m,8),('thread',m+'_thread',8),cfg['order'])
                                       for m in ['six_support','six_support_edge']})
        for i in cfg['order']:
            for m,b in cfg['series']['cross']:
                check(sorted(data['cross',m,b,i,r]['position'] for r in (1,2,3))==[0,1,2],'Cross ordering error')
        audit['cross_positions_checked']=True
        ledger.update(measurements=len(data),validation_measurements=len(val),
                      measured_rgb_to_output_s=sum(x['ms'] for x in data.values())/1000,
                      validation_rgb_to_output_s=sum(x['ms'] for x in val.values())/1000)
        summarize(cfg,rows,data,selected,audit)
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
