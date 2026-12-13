"""Experimental single-frame CUDA inputs. No frame identity or annotations.

One conversion from RGB, source-aligned square crops, resize before RF-DETR
and exact coordinate rescaling. Every preprocessing method has its own Grid.
"""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
from PIL import Image
from . import inference04b as previous
from .inference04 import postprocess
from .prepare import windows

_RESOLUTION = 512
_GEOMETRY = {'grid': (1024, 832, 15), 'six': (1408, 1216, 6), 'small': (1344, 1248, 6)}
_CV = None
_BACKEND = None

def configure_resize():
    """Initialize outside the timing loop. Fall back only if OpenCV is unavailable."""
    global _CV, _BACKEND
    if _BACKEND is not None:
        return dict(_BACKEND)
    try:
        import cv2
        cv2.setNumThreads(1)
        if hasattr(cv2,'ocl'):
            cv2.ocl.setUseOpenCL(False)
        for kind in (cv2.INTER_LINEAR, cv2.INTER_AREA):
            test = cv2.resize(np.zeros((12,12,3), np.uint8), (4,4), interpolation=kind)
            if test.shape!=(4,4,3):
                raise ValueError('Unexpected OpenCV RGB output')
        _CV = cv2
        _BACKEND = dict(backend='OpenCV',version=str(cv2.__version__),linear='INTER_LINEAR',
                        area='INTER_AREA',threads=1,execution='CPU')
    except (ImportError, OSError, AttributeError) as exc:
        _CV = None
        _BACKEND = dict(backend='Pillow fallback',reason=type(exc).__name__,
                        linear='PIL BILINEAR',area='PIL BOX',execution='CPU')
    return dict(_BACKEND)

def _crop(pixels,x,y,side,kind):
    # All data are RGB. Neither a channel swap nor normalization is needed.
    size=(_RESOLUTION,_RESOLUTION)
    if _CV is not None:
        kernel = _CV.INTER_AREA if kind=='area' else _CV.INTER_LINEAR
        arr = _CV.resize(pixels[y:y+side,x:x+side],size,interpolation=kernel)
        return Image.fromarray(arr)
    kernel=Image.Resampling.BOX if kind=='area' else Image.Resampling.BILINEAR
    return pixels.crop((x,y,x+side,y+side)).resize(size,kernel)

def _restore(det,x,y,side,w,h):
    names=det.data.get('class_name')
    mask=(np.asarray(names)=='car') if names is not None else (det.class_id==3)
    boxes=np.asarray(det.xyxy[mask],dtype=np.float64)*(side/_RESOLUTION)
    boxes+=np.asarray([x,y,x,y])
    boxes=np.clip(boxes,0,[w,h,w,h])
    valid=(boxes[:,2:]>boxes[:,:2]).all(axis=1)
    return np.column_stack((boxes,det.confidence[mask]))[valid]

def _collect(model,pixels,size,side,origins,batch,kind,threshold):
    pred,calls=[],[]
    for start in range(0,len(origins),batch):
        xy=origins[start:start+batch]
        crops=[_crop(pixels,x,y,side,kind) for x,y in xy]
        results=model.predict(crops,threshold=threshold)
        if not isinstance(results,(list,tuple)) or len(results)!=len(crops):
            raise ValueError('RF-DETR did not preserve the crop batch')
        calls.append(len(xy))
        pred.extend(_restore(d,x,y,side,*size) for d,(x,y) in zip(results,xy,strict=True))
    raw=np.concatenate(pred)
    if not np.isfinite(raw).all():
        raise ValueError('Non-finite RF-DETR output')
    return raw[np.argsort(-raw[:,4],kind='stable')],calls

def detect(model,net,rgb,method,batch):
    if method in ('native_grid','native_six'):
        mode='grid' if method=='native_grid' else 'six_support_edge_thread'
        return previous.detect(model,net,rgb,mode,batch)
    if _BACKEND is None:
        configure_resize()
    kind,layout=method.split('_')
    if kind not in ('linear','area') or layout not in _GEOMETRY:
        raise ValueError(method)
    if batch not in ((8,15) if layout=='grid' else (8,)):
        raise ValueError('Unexpected batch')
    if sorted(rgb.size)!=[2160,3840] or rgb.mode!='RGB':
        raise ValueError('Expected decoded 4K RGB')
    size=rgb.size
    side,stride,n=_GEOMETRY[layout]
    origins=windows(*size,side,stride)
    if len(origins)!=n:
        raise ValueError('Unexpected crop count')
    support=layout!='grid'
    # np.asarray(PIL) materializes the packed RGB bytes, then the worker
    # reads only the original PIL image. Both conversion and join are timed.
    pixels=np.asarray(rgb) if _CV is not None else rgb
    if support:
        source=rgb if _CV is not None else rgb.copy()
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='vv04c-map') as pool:
            future=pool.submit(previous.map_worker,net,source)
            raw,calls=_collect(model,pixels,size,side,origins,batch,kind,.15)
            heat=future.result()
    else:
        raw,calls=_collect(model,pixels,size,side,origins,batch,kind,.25)
        heat=None
    final=postprocess(raw,origins,side,size,heat,support)[0]
    if support:
        final=previous.reject(final,origins,side,size)
    return final,side,origins,calls

def measure(model,net,sync,rgb,method,batch):
    sync()
    start=perf_counter()
    result=detect(model,net,rgb,method,batch)
    sync()
    return (perf_counter()-start)*1000,result
