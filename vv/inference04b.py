"""Fresh RGB-to-box inference. No record IDs or annotations enter this module."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
from .inference04 import plan04, collect, postprocess
from .selector import heatmap


def removed_indices(pred, origins, side, size):
    """Check all fully containing windows, without assuming proposal provenance."""
    ids = np.flatnonzero((pred[:, 4] > .15) & (pred[:, 4] <= .25))
    if not len(ids):
        return ids
    w, h = size
    x, y = np.asarray(origins, dtype=float).T
    left, top, right, bottom = pred[ids, :4].T[:, :, None]
    gaps = np.stack((left-x, top-y, (x+side)-right, (y+side)-bottom))
    internal = np.stack((x>0, y>0, x+side<w, y+side<h))
    contains = (gaps>=0).all(axis=0)
    near = ((gaps<=4) & internal[:, None, :]).any(axis=0)
    return ids[(contains & near).any(axis=1)]


def reject(pred, origins, side, size):
    ids = removed_indices(pred, origins, side, size)
    return np.delete(pred, ids, axis=0) if len(ids) else pred


def map_worker(net, rgb):
    import torch
    with torch.inference_mode():
        return heatmap(net, rgb)


def detect(model, net, rgb, method, batch):
    parallel = method.endswith('_thread')
    edge = '_edge' in method
    base = method.removesuffix('_thread').removesuffix('_edge')
    if base not in ('grid','fixed','six','pilot04_strict','grid_support','fixed_support','six_support','pilot04'):
        raise ValueError(method)
    support = base.endswith('_support') or base=='pilot04'
    if (parallel and base!='six_support') or (edge and not support):
        raise ValueError(method)
    if parallel:
        # Never share a PIL object's mutable state, and pay for both copy and
        # executor lifetime here. The worker model and its inputs stay on CPU.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='vv04b-map') as pool:
            future = pool.submit(map_worker,net,rgb.copy())
            side,origins = plan04(base,*rgb.size,None)
            raw,calls = collect(model,rgb,side,origins,batch,.15)
            heat = future.result()
    else:
        heat = heatmap(net,rgb) if support or base=='pilot04_strict' else None
        side,origins = plan04(base,*rgb.size,heat)
        raw,calls = collect(model,rgb,side,origins,batch,.15 if support else .25)
    final = postprocess(raw,origins,side,rgb.size,heat,support)[0]
    if edge:
        final = reject(final,origins,side,rgb.size)
    return final,side,origins,calls


def measure(model,net,sync,rgb,method,batch):
    sync()
    start=perf_counter()
    result=detect(model,net,rgb,method,batch)
    sync()
    return (perf_counter()-start)*1000,result
