"""Read-only inventory and input lock for the isolated Pilot 04b copy."""
from .freeze04 import (ROOT, SRC, REPO, DATA, IMAGES, NET, DETECTOR, I,
                       read, sha, save, command)
from pathlib import Path
import importlib.metadata as md
import sys, json, os, platform
from collections import Counter
import numpy as np

PARENT = Path(os.environ.get("BASE", DATA/"pilot04/20261212T234025Z-m4"))
MAIN = ["grid","grid_support","fixed","fixed_support","six","six_support","pilot04_strict","pilot04"]
EDGE = ["grid_support","fixed_support","six_support","pilot04"]
THREAD = ["six_support","six_support_thread","six_support_edge","six_support_edge_thread"]


def original_hashes(inventory, paths, root):
    """Match the entire file set under one old root, even for common names."""
    relative = {p: p.relative_to(root).as_posix() for p in paths}
    suffix = "/" + next(iter(relative.values()))
    prefixes = {key[:-len(suffix)] for key in inventory if key.endswith(suffix)}
    matches = [base for base in prefixes if all(base + "/" + key in inventory for key in relative.values())]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous source location for {root}")
    return {path: inventory[matches[0] + "/" + name] for path, name in relative.items()}


def check():
    import vv
    assert Path(vv.__file__).resolve()==SRC/"vv/__init__.py"
    assert ROOT.is_relative_to(DATA/"pilot04b") and PARENT!=ROOT
    assert sha(PARENT/'SHA256SUMS')==sha(I/'pilot04.sha256')
    parent = {}
    for line in (I/'pilot04.sha256').read_text().splitlines():
        h, name = line.split('  ',1)
        assert sha(PARENT/name)==h, name
        if name.startswith('src/'):
            assert sha(ROOT/name)==h,name
        parent[name]=h
    assert read(PARENT/'status.json')['overall']=='verified'
    for name in ('frames.json','order.json'):
        assert sha(I/name)==parent['inputs/'+name]
    assert sha(I/'pilot04.json')==parent['config.json']
    assert command('git','rev-parse','HEAD')==(I/'head.txt').read_text().strip()
    assert command('git','--no-optional-locks','status','--porcelain=v1','-uall')==(I/'git-before.txt').read_text().strip()
    files=[REPO/os.fsdecode(name) for name in (PARENT/'inputs/source-files.z').read_bytes().split(b'\0') if name]
    original=read(PARENT/'inputs/sha256.json')
    for f, expected in original_hashes(original, files, REPO).items():
        assert sha(f)==expected,str(f)
    cfg=read(I/'pilot04.json')
    frames,order=read(I/'frames.json'),read(I/'order.json')
    images = [IMAGES/f['file_name'] for group in ('evaluation', 'validation') for f in frames[group]]
    inputs = original_hashes(original, [NET, DETECTOR, *images], DATA)
    assert sha(NET)==cfg['selector_sha256']==inputs[NET]
    assert sha(DETECTOR)==cfg['detector_sha256']==inputs[DETECTOR]
    seen=set()
    checksums={}
    for cohort,n in [('evaluation',175),('validation',126)]:
        ids=[s['id'] for s in frames[cohort]]
        assert n==len(ids)==len(set(ids)) and not seen.intersection(ids)
        assert np.random.default_rng(42).permutation(ids).tolist()==order[cohort]
        seen.update(ids)
        for f in frames[cohort]:
            assert f['file_name']==f"{f['id']:05}.jpg" and f['split']==cohort
            file=IMAGES/f['file_name']
            checksums[str(file)]=sha(file)
            assert checksums[str(file)]==inputs[file]
    checksums.update({str(f):sha(f) for f in files+[NET,DETECTOR]})
    assert sum(len(s["boxes"]) for s in frames['evaluation'])==6212
    assert cfg['validation_selection']==read(PARENT/'selection.json')['validation_ids']==order['validation'][2:14]
    assert cfg['warmup']==order['validation'][:2]
    items=dict(source=vv.__file__,pilot04_files=len(parent),repo_files=len(files),images=len(seen),
               groups=Counter(f['group'] for f in frames['evaluation']),git_unchanged=True,weights_ok=True)
    save(I/'source_sha256.json',checksums)
    print(json.dumps(items))


def freeze():
    check()
    import torch,vv
    config=read(I/'pilot04.json')
    for key in ('pilot01','evaluation','selection_candidates','validation_profile'):config.pop(key)
    config.update(series={
        'main':[[m,8] for m in MAIN]+[['grid',15],['grid_support',15]],
        'edge':[[m+suffix,8] for m in EDGE for suffix in ('','_edge')],
        'thread':[[m,8] for m in THREAD]},
        selection_candidates={m:([8,15] if m in MAIN[:2] else [8]) for m in MAIN},
        band_px=4, replay_methods=['pilot04','six_support','grid_support'],
        comparison_base=['main','grid',8],thread_validation='validation_selection',
        expected_replay={'pilot04':{'tp':5778,'fp':2541,'removed':76,'removed_fp':73,'removed_tp':3},
                         'six_support':{'tp':5767,'fp':2718}})
    env=dict(executable=sys.executable,vv=vv.__file__,python=sys.version,os=platform.platform(),
             chip=command('sysctl','-n','machdep.cpu.brand_string'),ram=command('sysctl','-n','hw.memsize'),
             disk=command('df','-h',str(ROOT)),power=command('pmset','-g','batt'),mps=torch.backends.mps.is_available(),
             dependencies={p:md.version(p) for p in ['rfdetr','supervision','torch','torchvision','numpy','pillow']})
    assert env['mps'] and config['seed']==42 and env['dependencies']==read(PARENT/'inputs/environment.json')['dependencies']
    save(ROOT/'config.json',config)
    save(I/'environment.json',env)
    print(json.dumps(env))


if __name__=='__main__':
    check() if '--verify' in sys.argv else freeze()
