"""One RGB frame per call. No annotation or source identifier reaches this module."""
from collections import Counter
from time import perf_counter
import numpy as np
from . import dynamic
from .compare import nms
from .prepare import windows
from .seams import filter_seams
from .selector import heatmap

GRIDS={'grid':(1024,832),'fixed':(1280,1040),'six':(1408,1216)}
SUPPORT={'grid_support','six_support','pilot02','pilot04'}


def needs_heat(method):
    return method in SUPPORT or method in ('pilot02_strict','pilot04_strict')


def plan04(method,w,h,heat):
    key=method.removesuffix('_support').removesuffix('_strict')
    if key in GRIDS:
        side,stride=GRIDS[key]
        return side, windows(w,h,side,stride)
    if key not in ('pilot02','pilot04') or heat is None:
        raise ValueError(method)
    # Even the auxiliary axis tables are reset for this diagnostic.
    dynamic._geometry.cache_clear()
    if key=='pilot04' and sorted((w,h))==[2160,3840] and heat.sum()<12.:
        return 1408, windows(w,h,1408,1216)
    return dynamic.choose_crops(heat,w,h)


def restore_car(det,x,y,w,h):
    names=det.data.get('class_name')
    mask=(np.asarray(names)=='car') if names is not None else (det.class_id==3)
    boxes=det.xyxy[mask]+np.array([x,y,x,y])
    boxes=np.clip(boxes,0,[w,h,w,h])
    valid=(boxes[:,2:]>boxes[:,:2]).all(axis=1)
    return np.column_stack((boxes,det.confidence[mask]))[valid]


def collect(model,rgb,side,origins,batch,threshold,mark=None):
    if batch<1 or not origins:raise ValueError('Empty plan or invalid batch')
    pred,actual=[],[]
    for start in range(0,len(origins),batch):
        xy=origins[start:start+batch]
        crops=[rgb.crop((x,y,x+side,y+side)) for x,y in xy]
        if mark:mark('crop')
        result=model.predict(crops[0] if batch==1 else crops,threshold=threshold)
        if mark:mark('predict')
        if batch==1:
            result=[result]
        elif not isinstance(result,(tuple,list)):
            raise ValueError('RF-DETR did not preserve the list container')
        if len(result)!=len(xy):raise ValueError('RF-DETR batch length mismatch')
        actual.append(len(result))
        pred.extend(restore_car(d,x,y,*rgb.size) for (x,y),d in zip(xy,result,strict=True))
        if mark:mark('restore')
    raw=np.concatenate(pred)
    return raw[np.argsort(-raw[:,4],kind='stable')],actual


def postprocess(raw,origins,side,size,heat,support,mark=None):
    merged=nms(raw)
    if mark:mark('nms')
    clean=filter_seams(merged,origins,side,*size)
    final=dynamic.supported(clean,heat,*size,.25,.05) if support else clean
    if mark:mark('seams_support')
    return final,merged,clean


def detect(model,net,rgb,method,batch,mark=None):
    heat=heatmap(net,rgb) if needs_heat(method) else None
    if mark:mark('selector')
    side,origins=plan04(method,*rgb.size,heat)
    if mark:mark('plan')
    support=method in SUPPORT
    raw,calls=collect(model,rgb,side,origins,batch,.15 if support else .25,mark)
    if mark:mark('sort')
    final=postprocess(raw,origins,side,rgb.size,heat,support,mark)[0]
    return final,side,origins,calls


def measure(model,net,sync,rgb,method,batch):
    sync()
    start=perf_counter()
    result=detect(model,net,rgb,method,batch)
    sync()
    return (perf_counter()-start)*1000,result


def profile(model,net,sync,rgb,method,batch):
    # Separate diagnostic pass only. Native predict spans preprocessing through decoding.
    times=Counter()
    def mark(name):
        nonlocal start
        sync()
        finish=perf_counter()
        times[name]+=(finish-start)*1000
        start=finish
    before=model.model.model.register_forward_pre_hook(lambda module,args:mark('predict_pre'))
    after=model.model.model.register_forward_hook(lambda module,args,out:mark('forward'))
    try:
        sync()
        start=perf_counter()
        final,side,origins,calls=detect(model,net,rgb,method,batch,mark)
    finally:
        before.remove()
        after.remove()
    times['predict_post']=times.pop('predict')
    return dict(times,windows=len(origins),calls=len(calls),detections=len(final))
