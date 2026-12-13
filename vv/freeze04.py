"""Resolve the source cohorts, freeze the protocol and audit original files read-only."""
from pathlib import Path
import os, json, hashlib, subprocess, sys, platform, importlib.metadata as md
from dataclasses import asdict
import numpy as np
from .paths import DATA
from .dynamic import Policy
from .selector import training_rows

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'src'
REPO=Path(os.environ.get('REPO') or Path.cwd())
I=ROOT/'inputs'
P3=DATA/'pilot03'
BASE=P3/'baseline02'
REF=P3/'m4'
IMAGES=DATA/'songdo-v2/train/images'
DETECTOR=DATA/'weights/rf-detr-small.pth'
NET=BASE/'runs/m4-selector108/selector.pt'
PRIMARY=['grid','fixed','six','pilot02','pilot04']
FILTERS=['pilot02_strict','pilot04_strict','grid_support','six_support']


def require_run(*files):
    """Refuse to write to a checkout parent or an installed Python prefix."""
    if not __debug__:
        raise SystemExit("The historical runners require Python assertions. Remove -O.")
    if (Path(__file__).resolve().parent != SRC / "vv" or
            not all((ROOT / name).is_file() for name in files) or
            not (ROOT / "inputs").is_dir() or not (ROOT / "cache").is_dir()):
        raise SystemExit("Expected an isolated Pilot 04 run with RUN/src/vv and RUN/inputs. "
                         "See experiments/pilot04/README.md.")


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def save(file,value):
    raw=(json.dumps(value,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode()
    if file.exists():
        if file.read_bytes()!=raw: raise ValueError(f'Cannot change {file}')
    else:
        with file.open('xb') as f:f.write(raw)


def command(*args):
    return subprocess.check_output(args,cwd=REPO,text=True).strip()


def inventory():
    files=[REPO/os.fsdecode(name) for name in (I/'source-files.z').read_bytes().split(b'\0') if name]
    for folder in (BASE,REF,DATA/'runs',DATA/'comparisons',P3/'split',DATA/'weights'):
        files.extend(p for p in folder.rglob('*') if p.is_file() and p.name!='.DS_Store')
    files.extend([P3/'manifest.json',P3/'index1000.json',IMAGES.parent/'coco_annotations.json'])
    files.extend(IMAGES/r['file'] for r in read(P3/'index1000.json'))
    pkg=Path(md.distribution('rfdetr').locate_file('rfdetr'))
    files.extend([pkg/'detr.py',pkg/'_prediction/core.py'])
    return {str(p):sha(p) for p in sorted(set(files))}


def check_originals():
    expected=read(I/'sha256.json')
    observed=inventory()
    altered=[p for p in set(observed)|set(expected) if expected.get(p)!=observed.get(p)]
    status=command('git','--no-optional-locks','status','--porcelain=v1','-uall')
    unchanged=(I/'git-before.txt').read_text().strip()==status
    result=dict(files=len(observed),differences=sorted(altered),git_status_unchanged=unchanged,
                same_head=(I/'head.txt').read_text().strip()==command('git','rev-parse','HEAD'))
    print(json.dumps(result,ensure_ascii=False))
    if altered or not unchanged or not result['same_head']:raise RuntimeError('Originals differ')


def freeze():
    import vv,torch
    assert Path(vv.__file__).resolve()==SRC/'vv/__init__.py'
    actual=inventory()
    for path in (ROOT/'snapshot').rglob('*'):
        if path.is_file():
            rel=path.relative_to(ROOT/'snapshot')
            assert sha(path)==actual[str(REPO/rel)]==sha(SRC/rel)
    for folder in (BASE,REF):
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            checksum,name=line.split('  ',1)
            assert actual[str(folder/name)]==checksum,name
    for r in read(P3/'index1000.json'):
        assert actual[str(IMAGES/r['file'])]==r['jpeg_sha256']
    save(I/'sha256.json',actual)
    base=read(BASE/'baseline.json')
    assert sha(NET)==base['selectors']['m4-selector108']['sha256']==sha(DATA/'runs/m4-selector108/selector.pt')
    assert sha(DETECTOR)==base['detector_sha256']
    for src,dst in [('report.json','frozen25.json'),('misses.csv','frozen25-misses.csv')]:
        p=I/dst
        if not p.exists(): p.write_bytes((REF/'frozen25'/src).read_bytes())
        assert sha(p)==actual[str(REF/'frozen25'/src)]
    p01=read(BASE/'prepared/pilot1024/manifest.json')['sources']
    trained={x['id'] for x in training_rows(p01,250)}
    assert trained==set(base['selectors']['m4-pilot01-selector']['ids'])
    ids=base['datasets']['songdo02-pilot']['frame_ids']
    groups={}
    for name in ('m4-pilot01-adaptive-1024','m4-pilot01-buffer-1024','songdo02-pilot'):
        groups[name]=[s['id'] for s in read(BASE/'comparisons'/name/'report.json')['frames']]
    assert ids==groups['songdo02-pilot'] and len(ids)==len(set(ids))==26
    assert set(ids)=={x['id'] for x in p01}-trained==set(groups['m4-pilot01-adaptive-1024']+groups['m4-pilot01-buffer-1024'])
    manifest=read(P3/'manifest.json')['frames']
    lookup={s['id']:s for s in manifest}
    for x in p01:assert lookup[x['id']]['boxes']==x['boxes']
    frames={key:[x for x in manifest if x['split']==key] for key in ('validation','evaluation')}
    frames['pilot01']=[lookup[i] for i in ids]
    ref=read(I/'frozen25.json')['frames']
    assert len(ref)==len(frames['evaluation'])==175 and len(frames['validation'])==126
    assert all(all(x[k]==y[k] for k in ('id','boxes','group','file_name')) for x,y in zip(frames['evaluation'],ref,strict=True))
    assert sum(len(s['boxes']) for s in frames['evaluation'])==6212
    assert sum(x['results']['pilot02']['tile']==1536 for x in ref)==65
    save(I/'pilot01-proof.json',dict(**groups,excluded_selector_ids=sorted(trained)))
    save(I/'frames.json',frames)
    order={k:np.random.default_rng(42).permutation([r['id'] for r in rows]).tolist() for k,rows in frames.items()}
    save(I/'order.json',order)
    env=dict(executable=sys.executable,vv=vv.__file__,python=sys.version,os=platform.platform(),
             chip=command('sysctl','-n','machdep.cpu.brand_string'),ram=command('sysctl','-n','hw.memsize'),
             disk=command('df','-h',str(ROOT)),power=command('pmset','-g','batt'),mps=torch.backends.mps.is_available(),
             dependencies={p:md.version(p) for p in ['rfdetr','supervision','torch','torchvision','numpy','pillow']})
    save(I/'environment.json',env)
    config=dict(seed=42,device='mps',torch_threads=4,mps_fallback=True,model='RF-DETR Small COCO',
        detector_sha256=sha(DETECTOR),selector_sha256=sha(NET),resolution=512,threshold=.25,floor=.15,
        gate=.05,gate_size=3,nms_iou=.5,iou=.5,seams=True,policy=asdict(Policy()),repeats=3,
        grids={'grid':[1024,832],'fixed':[1280,1040],'six':[1408,1216],'fallback02':[1536,1152],'fallback04':[1408,1216]},
        pilot01=[[k,b] for b in [1,2,4,8,15] for k in ['grid','pilot02']],
        evaluation=[[k,b] for b in [1,8] for k in PRIMARY]+[[k,1] for k in FILTERS],
        warmup=order['validation'][:2],validation_selection=order['validation'][2:14],
        selection_candidates=[1,8],validation_profile=order['validation'][14:20],
        speedup=2,max_abs_precision_pp=1,min_recall_pp=-2,quality_repeat=1)
    save(ROOT/'config.json',config)
    print(env)
    print('originals',len(actual),'old 26:',ids,'GT',sum(len(x['boxes']) for x in frames['pilot01']))


if __name__=='__main__':
    check_originals() if '--verify' in sys.argv else freeze()
