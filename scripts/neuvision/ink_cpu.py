"""Local CPU-only student. No PyTorch, CUDA provider or training data required."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

WEIGHTS=Path(__file__).resolve().parents[1]/"weights"
CPU_HASH="b39163b1a20ab3cb2f00d9e6f440fc46fdb088d51593325ca9c68d77d1a1306e"
FAST_HASH="ef4e01be27369e018f036c76acc585e37897cfba9071b0738af110acfccbfdd6"
COLOR_HASH="d3314693ccf9a5daefc75ede09dee51212db7e9539d4dcc8a45f657bdf2c34ec"
FORMULA_HASH="0fef2ec3068f5ad75a448057dee48a06b3ee7430ebc2fd703042de1c4d802065"
MICRO_HASH="50cbd313e72123b0d57788d5e139f8cf87d88a8a042d54879b43ed7c260d5457"
CHECKPOINTS={"ink-overlap.onnx":"a3c4e32f96b9a193c63a8f10978296d1dfd200e0f38403e60fa09d79b3d5ad1b",
             "ink-cpu.onnx":CPU_HASH,"ink-cpu-fast.onnx":FAST_HASH,"ink-formula.onnx":FORMULA_HASH,
             "ink-cpu-color.onnx":COLOR_HASH,"ink-micro.onnx":MICRO_HASH}
_LIFT=np.rint(np.clip(np.arange(256)+np.maximum(np.arange(256)-.59*255,0)*.34,0,255)).astype(np.uint8)
_CYAN=(np.arange(256)*.24).astype(np.uint8)
# Build all 256 normalized values using the same float32 operations as the
# original full-sized OpenCV blob. Folding division into a scale can change bits.
_NORM=cv2.dnn.blobFromImage(
    np.repeat(np.arange(256,dtype=np.uint8).reshape(16,16,1),3,axis=2),
    scalefactor=1./255,mean=(.485*255,.456*255,.406*255)).reshape(3,256)
_NORM/=np.array([.229,.224,.225],np.float32)[:,None]


def model_path(preview=False,kind=0):
    other=os.getenv("NEUVISION_CPU_PREVIEW_MODEL") if preview else None
    custom=other or os.environ.get("NEUVISION_CPU_MODEL")
    if custom:
        return Path(custom)
    fast=WEIGHTS/"ink-cpu-fast.onnx"
    if not fast.is_file():
        return WEIGHTS/"ink-cpu.onnx"
    # The small network is only appropriate for print and pencil that can
    # be separated by colour. Never feed its output into the final export.
    if preview and kind==1:
        color=WEIGHTS/"ink-cpu-color.onnx"
        if color.is_file():
            return color
    return fast


def threads():
    count=getattr(os,"process_cpu_count",os.cpu_count)() or 4
    return max(1,min(count,16,int(os.getenv("NEUVISION_CPU_THREADS","8"))))


def preview_edge():
    default="1088" if threads()<=4 else "1344"
    return min(1600,max(640,int(os.getenv("NEUVISION_CPU_EDGE",default))))


def checked_model(path):
    if not path.is_file():
        raise FileNotFoundError(f"未找到 CPU 去手写模型 {path}。请检查 weights/ink-cpu-fast.onnx 或旧版 ink-cpu.onnx。")
    if not 0<path.stat().st_size<=30_000_000:
        raise ValueError("CPU 去手写模型大小异常。")
    data=path.read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    expected=CHECKPOINTS.get(path.name) if path.parent==WEIGHTS else None
    if expected is not None and sha!=expected:
        raise ValueError("CPU 去手写模型校验失败。")
    return data,sha


@lru_cache(maxsize=3)
def session(path,n):
    data,sha=checked_model(path)
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("CPU 快扫需要 onnxruntime，请安装 CPU 运行库。") from exc
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=n
    opt.inter_op_num_threads=1
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    opt.enable_mem_pattern=False
    net=ort.InferenceSession(data,sess_options=opt,providers=["CPUExecutionProvider"])
    if net.get_providers()!=["CPUExecutionProvider"]:
        raise RuntimeError("当前模型未使用纯 CPU 推理。")
    return net,sha


def _spread_shape(h, w):
    # A double page can become wider after full-resolution rectification.
    return .75 * w <= h and .90 * h <= w


def small_colour_page(rgb):
    """Tiny numerals on thumbnails and illustrated spreads resemble pen strokes."""
    h, w = rgb.shape[:2]
    spread = max(h, w) > 640
    if spread and (max(h, w) > 1088 or not _spread_shape(h, w)):
        return False
    r,g,b=cv2.split(rgb[::2,::2])
    chroma=cv2.subtract(cv2.max(r,cv2.max(b,g)),cv2.min(r,cv2.min(b,g)))
    broad=cv2.erode(chroma,np.ones((5,5),np.uint8))
    return cv2.countNonZero(cv2.compare(broad,30,cv2.CMP_GT)) > (.08 if spread else .05)*broad.size


def unmarked_spread(rgb):
    """Require independent pen evidence before erasing an illustrated spread."""
    h, w = rgb.shape[:2]
    edge = max(h, w)
    if edge <= 640 or not _spread_shape(h, w):
        return None
    if edge > 1088:
        size = (round(w * 1088 / edge), round(h * 1088 / edge))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    clean = _paper(rgb)
    if not small_colour_page(clean):
        return None
    if __package__:
        from . import ink_compact
    else:
        import ink_compact
    check = ink_compact.try_preview(clean, threads(), illustrated=True)
    if check is None or check[0][1] > 0:
        return None
    info = check[1]
    info.pop("preview_route", None)
    info.update(applied=False, mask_fraction=0., spread_protected=True)
    info["warnings"].append("未确认可靠手写区域，导出时已保留彩色练习页。")
    return info


def paper_type(rgb,stride):
    h,w=rgb.shape[:2]
    # Only resize for integer power-of-two strides on the exact sampling grid.
    sample=(cv2.resize(rgb,(w//stride,h//stride),interpolation=cv2.INTER_NEAREST)
            if stride in (4,16) and not w%stride and not h%stride else rgb[::stride,::stride])
    r,g,b=cv2.split(sample)
    span=cv2.subtract(b,r)
    dark=cv2.compare(r,169,cv2.CMP_LT)
    # For positive spans, integer g-r > .24*span iff g-r > floor(.24*span).
    cyan=cv2.compare(span,55,cv2.CMP_GE)
    cv2.bitwise_and(cyan,cv2.compare(cv2.subtract(g,r),cv2.LUT(span,_CYAN),cv2.CMP_GT),dst=cyan)
    cv2.bitwise_and(cyan,cv2.compare(g,b,cv2.CMP_LT),dst=cyan)
    cv2.bitwise_and(cyan,dark,dst=cyan)
    h=len(r)
    dark_n=cv2.countNonZero(dark)
    dark_freq=dark_n/r.size
    freq=cv2.countNonZero(cyan)/r.size
    if freq>.012 and freq>.20*dark_freq:
        bands=[cyan[i*h//6:((i+1)*h+5)//6] for i in range(6)]
        if sum(cv2.countNonZero(band)/band.size>.004 for band in bands)>=4:
            return 1
    if dark_freq>.025:
        blue=cv2.bitwise_and(cv2.compare(span,18,cv2.CMP_GE),dark)
        if cv2.countNonZero(blue)>.38*dark_n:
            return 2
    return 0


def _support(mask,step,size,*,compact=False):
    h,w=mask.shape
    padded=mask
    if h%step or w%step:
        padded=cv2.copyMakeBorder(mask,0,-h%step,0,-w%step,cv2.BORDER_CONSTANT)
    # Max pool with stride, including the short final block.
    blocks=cv2.dilate(padded,np.ones((step,step),np.uint8),anchor=(0,0))[::step,::step]
    pooled=cv2.dilate(blocks,np.ones((size,size),np.uint8))
    if compact:
        return pooled
    return cv2.resize(pooled,(w,h),interpolation=cv2.INTER_NEAREST)


def _cyan_guard(rgb,preview):
    r,g,b=cv2.split(rgb)
    span=cv2.subtract(b,r)
    # Cyan press ink may cover most of the page. Protect its anti-aliased rim.
    cyan=cv2.compare(span,18,cv2.CMP_GE)
    cv2.bitwise_and(cyan,cv2.compare(cv2.subtract(g,r),cv2.convertScaleAbs(span,alpha=.34),cv2.CMP_GT),dst=cyan)
    cv2.bitwise_and(cyan,cv2.compare(cv2.subtract(g,b),8,cv2.CMP_LE),dst=cyan)
    k=3 if preview else 5
    kernel=np.ones((k,k),np.uint8)
    clear=cv2.bitwise_not(cv2.dilate(cyan,kernel))
    dark=cv2.add(r,g,dtype=cv2.CV_16U)
    cv2.add(dark,b,dst=dark,dtype=cv2.CV_16U)
    grow=cv2.dilate(cv2.bitwise_and(cv2.compare(dark,500,cv2.CMP_LT),clear),kernel)
    return clear,grow


def protect(rgb,mask,prob,preview=False,*,logits=False,guard=None):
    """Only extend weak fragments supported by an existing network seed."""
    if not cv2.countNonZero(mask):
        return mask
    step=8 if preview else 16
    clear,grow=guard if guard is not None else _cyan_guard(rgb,preview)
    # Intersect both block grids before their identical nearest-neighbour
    # expansion. Max pooling keeps even a single positive edge pixel intact.
    seeds=cv2.compare(mask,0,cv2.CMP_GT)
    support=_support(seeds,step,9,compact=True)
    weak=_support(cv2.compare(prob,_logit(.004) if logits else .004,cv2.CMP_GT),step,3,compact=True)
    extra=cv2.resize(cv2.bitwise_and(support,weak),mask.shape[::-1],interpolation=cv2.INTER_NEAREST)
    cv2.bitwise_and(extra,grow,dst=extra)
    cv2.bitwise_or(extra,seeds,dst=extra)
    return cv2.bitwise_and(extra,clear,dst=extra)


def _paper(rgb):
    if __package__:
        from .scan_core import _clean
    else:
        from scan_core import _clean
    h,w=rgb.shape[:2]
    tiny=cv2.resize(rgb,(max(8,w//6),max(8,h//6)),interpolation=cv2.INTER_NEAREST)
    field=cv2.blur(cv2.dilate(tiny,np.ones((11,11),np.uint8)),(9,9))
    return _clean(rgb,field)


def _predict(net,rgb):
    h,w=rgb.shape[:2]
    if h%16 or w%16:
        rgb=cv2.copyMakeBorder(rgb,0,-h%16,0,-w%16,cv2.BORDER_REPLICATE)
    x=np.empty((1,3,*rgb.shape[:2]),np.float32)
    for i,ch in enumerate(cv2.split(rgb)):
        cv2.LUT(ch,_NORM[i],dst=x[0,i])
    logits=net.run(["logits"],{"rgb":x})[0][0,0,:h,:w]
    if not cv2.checkRange(logits)[0]:
        raise RuntimeError("CPU 笔迹概率无效，已停止处理。")
    return cv2.divide(1.,cv2.add(cv2.exp(-logits),1.))


def _logit(p):
    return float(np.log(p/(1-p)))


def seed_mask(logits,level,kernel,*,probabilities=False):
    core=cv2.dilate(cv2.compare(logits,level,cv2.CMP_GT),kernel)
    possible=cv2.compare(logits,.18 if probabilities else _logit(.18),cv2.CMP_GT)
    return cv2.dilate(cv2.bitwise_and(core,possible),kernel)


def _cpu_info(model,sha,n,wh,engine,**flags):
    return dict(model=model,sha256=sha,device="cpu",
                weights="int8" if sha in CHECKPOINTS.values() else "custom",
                provider="OpenVINO/CPU" if engine else "CPUExecutionProvider",
                threads=n,analysis_size_wh=wh,warnings=[],applied=False,**flags)


def _preview_result(clean,mask,lifted,info,*,fraction=None):
    if fraction is None:
        fraction=cv2.countNonZero(mask)/mask.size
    if 0<fraction<=.35:
        if lifted is None:
            lifted=cv2.LUT(clean,_LIFT)
        clean=cv2.bitwise_or(lifted,cv2.cvtColor(mask,cv2.COLOR_GRAY2RGB),dst=lifted)
    return (clean,fraction),info


def preview_session(path,n):
    if __package__:
        from . import ink_speed
    else:
        import ink_speed
    if ink_speed.enabled(path):
        try:
            net,sha=ink_speed.request(path,n)
            return net,sha,ink_speed
        except (ImportError,RuntimeError,OSError) as exc:
            if os.getenv("NEUVISION_CPU_ENGINE","auto").strip().lower()=="openvino":
                raise
            import warnings
            warnings.warn(f"OpenVINO 初始化失败，使用 ONNX Runtime CPU 预览。{exc}",RuntimeWarning)
    return (*session(path,n),None)


def infer_cpu(rgb,preview,*,paper=None):
    """Return the same arrays and diagnostics as the accelerator implementation."""
    n=threads()
    kind=0
    if preview:
        if __package__:
            from . import ink_compact,ink_detail,ink_preview11
        else:
            import ink_compact,ink_detail,ink_preview11
        clean=_paper(rgb) if paper is None else paper
        kind=paper_type(clean,4)
        if small_colour_page(clean):
            guarded=ink_compact.try_preview(clean,n,illustrated=True)
            if guarded is not None:
                return guarded
        compact = n<=4 and 800<=max(clean.shape[:2])<=1088
        # Guarded worksheets can have several lines of ballpoint answers
        # without cyan type. Try the colour specialist before the large net.
        if (paper is not None and compact and kind==1 and not ink_compact.cyan_print(clean)
                and ink_detail.sparse_blue(clean)):
            kind=0
        if kind==0 and compact:
            result=ink_compact.try_preview(clean,n)
            if result is not None:
                return result
        elif kind==1 and not ink_compact.cyan_print(clean):
            # Indigo ballpoint handwriting is not a cyan printed sheet.
            kind=0
        if compact and kind!=1:
            result=ink_preview11.try_preview(clean,n,kind,guarded=paper is not None)
            if result is not None:
                return result
    path=model_path(preview,kind)
    net,sha,engine=preview_session(path,n) if preview else (*session(path,n),None)
    h,w=rgb.shape[:2]
    model="NEUVision/InkMobile" if sha==COLOR_HASH else "NEUVision/InkStudent"
    info=_cpu_info(model,sha,n,[w,h],engine)
    if not preview:
        return _predict(net,rgb),info
    src=clean
    if kind==2:
        src=cv2.cvtColor(cv2.cvtColor(clean,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    kernel=np.ones((3,3),np.uint8)
    # Small strokes occupy fewer samples at the reduced preview resolution.
    # Only relax the seed when the cyan print protection below is active.
    color_model=kind==1 and sha==COLOR_HASH
    edge=max(h,w)
    threshold=.70
    sparse=kind==0 and h>w and ink_detail.sparse_blue(src)
    guard=lifted=tint=gray=None
    def prepare_mask():
        nonlocal guard,lifted,tint,gray
        if kind==1:
            guard=_cyan_guard(clean,True)
        elif kind==2 or sparse:
            tint=ink_detail.colour_pixels(clean,kind==2)
        else:
            gray=cv2.cvtColor(clean,cv2.COLOR_RGB2GRAY)
        lifted=cv2.LUT(clean,_LIFT)
    if engine:
        # Thin, low-resolution cyan writing needs a lower seed threshold.
        # Small printed equations on wide sheets always keep their native grid.
        if color_model and edge>1088:
            edge,threshold=1024,.55
        elif color_model:
            threshold=.48
            if n<=4 and edge>=960:
                # Keep the colour specialist and apply its cyan rim guard on
                # the original grid. Smaller pen cores need a softer seed.
                edge,threshold=832,.25
            elif n<=4:
                edge=min(edge,896)
        elif kind==2:
            threshold=.55
        elif sparse and edge>896:
            edge,threshold=896,.40
        elif kind==0 and h>1.6*w and edge>1024:
            edge,threshold=1024,.55
        elif kind==0 and h>w and edge>1152:
            edge,threshold=1152,.32
        prob,info["analysis_size_wh"]=engine.forward(net,src,edge,during=prepare_mask)
    else:
        if color_model and edge<=1088:
            threshold=.55
        elif kind==2:
            threshold=.52
        prob=_predict(net,src)
    mask=seed_mask(prob,_logit(threshold) if engine else threshold,kernel,probabilities=not engine)
    if kind==1:
        mask=protect(clean,mask,prob,True,logits=bool(engine),guard=guard)
    elif cv2.countNonZero(mask):
        if engine:
            logits=prob
        else:
            p=cv2.max(cv2.min(prob,1.-1e-6),1e-6)
            logits=cv2.log(cv2.divide(p,cv2.subtract(1.,p)))
        if kind==2 or sparse:
            mask=ink_detail.recover_colour(clean,mask,logits,kind==2,tint=tint)
        else:
            if gray is None:
                gray=cv2.cvtColor(clean,cv2.COLOR_RGB2GRAY)
            mask=ink_detail.protect_print(gray,mask,logits)
            if w>=h:
                # Do not let a neighbouring dilation consume dark print when
                # the model itself assigns a low score to that pixel.
                keep=cv2.bitwise_and(cv2.compare(gray,110,cv2.CMP_LE),
                                     cv2.compare(logits,-1.,cv2.CMP_LE))
                cv2.bitwise_and(mask,cv2.bitwise_not(keep),dst=mask)
    info["blue_print_protected"]=kind==1
    info["preview_route"]="blue-print" if kind==1 else "main"
    info["color_cast_compensated"]=kind==2
    return _preview_result(clean,mask,lifted,info)
