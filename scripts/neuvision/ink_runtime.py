"""Small student inference, independent of the teacher checkpoint and training tree."""
from functools import lru_cache
from pathlib import Path
import os
import hashlib
import cv2
import numpy as np
if __package__:
    from . import ink_cpu
else:
    import ink_cpu


def use_cpu():
    """A portable CPU model takes priority, with the original torch path optional."""
    choice=os.getenv("NEUVISION_INK_BACKEND","auto").strip().lower()
    if choice not in ("auto","cpu","torch"):
        raise ValueError("NEUVISION_INK_BACKEND 只支持 auto、cpu 或 torch。")
    if choice!="auto":
        return choice=="cpu"
    from importlib.util import find_spec
    return (not os.getenv("NEUVISION_STUDENT_MODEL") and ink_cpu.model_path().is_file()
            and (find_spec("onnxruntime") is not None or not student_path().is_file()))

STUDENT_HASH = "c525aef2058d6755894a9fa36a449956f35804e3c1d745d8a261fe51cd789bea"


def student_path():
    return Path(os.environ.get("NEUVISION_STUDENT_MODEL") or
                Path(__file__).resolve().parents[1]/"weights"/"ink-student.safetensors")


@lru_cache(maxsize=1)
def student(path):
    if not path.is_file():
        raise FileNotFoundError("未找到去手写模型。CPU 快扫请安装 onnxruntime，并将 ink-cpu-fast.onnx 放入 weights 目录"
                                "或用 NEUVISION_CPU_MODEL 指向本地文件。显卡快扫需要 ink-student.safetensors。")
    if path.stat().st_size>30_000_000:
        raise ValueError("轻量模型大小异常")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != STUDENT_HASH and not os.environ.get("NEUVISION_STUDENT_MODEL"):
        raise ValueError("轻量模型校验失败，请核对文件。")
    if __package__:
        from .ink_student import read_student
    else:
        from ink_student import read_student
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = read_student(path,device)
    mean = torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    return net,device,mean,std,sha


def _paper_type(x):
    """Separate recurring cyan print from blue lighting on ordinary black type."""
    import torch.nn.functional as F
    r,g,b=x[:,:,::4,::4].unbind(1)
    span=b-r
    dark=r<.66
    cyan=(span>.215)&(g-r>.24*span)&(g<b)&dark
    cyan=cyan.float()
    bands=F.adaptive_avg_pool2d(cyan,(6,1))
    freq=cyan.mean()
    dark_freq=dark.float().mean()
    press=((bands>.004).sum()>=4)&(freq>.012)&(freq>.20*dark_freq)
    cast=(((span>.07)&dark).float().mean()>.38*dark_freq)&(dark_freq>.025)
    return int((press.int()+2*(cast&~press).int()).item())


def _sampled_paper_type(rgb,device):
    import torch
    with torch.inference_mode():
        sample=torch.from_numpy(rgb[::4,::4].copy()).to(device)
        return _paper_type(sample.permute(2,0,1)[None].float()/255)


def _blue_print(x, mask, prob, preview):
    """Protect cyan glyphs and limit growth to local network-supported strokes."""
    import torch.nn.functional as F
    r,g,b=x.split(1,dim=1)
    span=b-r
    printed=(span>.07)&(g-r>.34*span)&(g<b+.035)
    radius=1 if preview else 2
    border=F.max_pool2d(printed.float(),2*radius+1,1,radius)>0
    dark=((r+g+b)<1.96)&~border
    # Do not erase neutral printed text simply because cyan is present.
    # An empty model mask must remain empty. Pool on a coarse grid only.
    step=8 if preview else 16
    seed=F.max_pool2d(mask.float(),step,step,ceil_mode=True)
    support=F.max_pool2d(seed,9,1,4)
    support=F.interpolate(support,size=mask.shape[-2:],mode="nearest")>0
    grow=F.max_pool2d(dark.float(),2*radius+1,1,radius)>0
    # Allow sub-threshold fragments on the same stroke, but do not cross
    # a large empty zone to neighbouring black type.
    weak=F.max_pool2d((prob>.004).float()[None,None],step,step,ceil_mode=True)
    weak=F.interpolate(F.max_pool2d(weak,3,1,1),size=mask.shape[-2:],mode="nearest")
    return (mask|(support&grow&(weak>0)))&~border


def protect_print(rgb,mask,prob=None,device="cpu"):
    """Protect recurring blue print after tiled inference or full-page export."""
    if _sampled_paper_type(rgb,device)!=1 or not cv2.countNonZero(mask):
        return mask,False
    import torch
    with torch.inference_mode():
        x=torch.from_numpy(np.ascontiguousarray(rgb.copy() if not rgb.flags.writeable else rgb)).to(device)
        m=torch.from_numpy(mask).to(device)[None,None]>0
        q=m.float() if prob is None else torch.from_numpy(prob).to(device)
        result=_blue_print(x.permute(2,0,1)[None].float()/255,m,q,False)
        return result[0,0].byte().cpu().numpy()*255,True


def export_mask(rgb,accelerated=False):
    """Use a second view for full-size output, never load the teacher."""
    h,w=rgb.shape[:2]
    side=max(h,w)
    if not accelerated and use_cpu():
        kind=ink_cpu.paper_type(rgb,16)
    else:
        kind=_sampled_paper_type(rgb,student(student_path())[1])

    def view(edge, gray=False):
        scale=min(1.,edge/side)
        small=cv2.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else rgb
        if gray:
            small=cv2.cvtColor(cv2.cvtColor(small,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
        pr,info=(_torch_student(small,False) if accelerated else infer_student(small,False))
        return (cv2.resize(pr,(w,h)) if scale<1 else pr),info

    # A single portrait page and a landscape double sheet have different
    # text sizes. Keep the small type on dense double sheets at full scale.
    portrait=h>=w
    large=1920 if portrait else 2400
    fine,info=view(large,kind==2)
    info["color_cast_compensated"]=kind==2
    if kind!=1 and side>1350:
        small=min(round(side*.85),1280 if portrait else 1920)
        context,aux=view(small)
        info["context_size_wh"]=aux["analysis_size_wh"]
        alpha=.5 if portrait and kind!=2 else .70
        if kind==2:
            # The de-tinted view can hide small red corrections. Let the
            # original colour view vote on such pixels before the red flood.
            r,g,b=cv2.split(rgb)
            red=cv2.subtract(r,cv2.max(g,b))>17
            fine[red]=np.maximum(fine[red],context[red])
        cv2.addWeighted(fine,alpha,context,1-alpha,0,dst=fine)
    return fine,info


def _forward(state, rgb, preview):
    import torch
    import torch.nn.functional as F
    net,device,mean,std,_=state
    h,w=rgb.shape[:2]
    with torch.inference_mode():
        pixels=torch.from_numpy(np.ascontiguousarray(rgb) if rgb.flags.writeable else rgb.copy()).to(device)
        x=pixels[None].permute(0,3,1,2).float()
        if preview:
            # Approximate the upper paper envelope at thumbnail resolution.
            tiny=F.interpolate(x,size=(max(8,h//6),max(8,w//6)),mode="nearest")
            envelope=F.max_pool2d(tiny,11,1,5)
            envelope=F.avg_pool2d(envelope,9,1,4,count_include_pad=False)
            white=F.interpolate(envelope,size=(h,w),mode="bilinear",align_corners=False)
            x=(x/(white-2).clamp_min_(42)).clamp_max_(1)
            x=x*(.58+.42*x)
        else:
            x=x/255
        kind=_paper_type(x) if preview else 0
        if kind==2:
            r,g,b=x.split(1,dim=1)
            model_input=.299*r+.587*g+.114*b
        else:
            model_input=x
        data=((model_input-mean)/std).to(dtype=net.encoder["conv1"].weight.dtype)
        data=F.pad(data,(0,-w%16,0,-h%16),mode="replicate")
        prob=net(data.contiguous(memory_format=torch.channels_last))[0,0,:h,:w].sigmoid()
        if not bool(torch.isfinite(prob).all()):
            raise RuntimeError("轻量网络输出无效，已停止处理。")
        if not preview:
            return prob.float().cpu().numpy()
        # Grow only soft neighbours of confident seed pixels. The final
        # uncompressed export also restores rules and extends coloured marks.
        threshold=.52 if kind==2 else .70
        mask=F.max_pool2d((prob>threshold).float()[None,None],3,1,1)
        mask=F.max_pool2d(mask*(prob>.18),3,1,1)>0
        blue_print=kind==1
        if blue_print:
            mask=_blue_print(x,mask,prob,True)
        coverage=float(mask.float().mean())
        if 0<coverage<=.35:
            x=(x-.59).clamp_min(0)*.34+x
            x=x.masked_fill(mask,1)
        out=(x[0].permute(1,2,0).clamp_max(1)*255+.5).byte().cpu().numpy()
        return out,coverage,blue_print


def infer_student(rgb, preview):
    """Return a preview or full-resolution soft mask and traceable execution metadata."""
    if use_cpu():
        return ink_cpu.infer_cpu(rgb,preview)
    return _torch_student(rgb,preview)


def _torch_student(rgb,preview):
    state=student(student_path())
    device=state[1]
    h,w=rgb.shape[:2]
    meta=dict(model="NEUVision/InkStudent",sha256=state[4],device=device,
              weights="fp16",analysis_size_wh=[w,h],warnings=[],applied=False)
    if device=="cuda":
        import torch
        free,_=torch.cuda.mem_get_info()
        free+=max(0,torch.cuda.memory_reserved()-torch.cuda.memory_allocated())
        if free>max(h*w*440,800*2**20):
            try:
                result=_forward(state,rgb,preview)
            except torch.cuda.OutOfMemoryError:
                pass
            else:
                if preview:
                    out,coverage,meta["blue_print_protected"]=result
                    return (out,coverage),meta
                return result,meta
            torch.cuda.empty_cache()
    if __package__:
        from .handwriting import _predict
        from .scan_core import _background, _clean
    else:
        from handwriting import _predict
        from scan_core import _background, _clean
    # Keep CPU and constrained devices within a smaller per-tile budget.
    if preview:
        field=_background(rgb)
        rgb=_clean(rgb,field) if field is not None else rgb
    meta["tile_limit"]=768
    prob=_predict(rgb, lambda tile:_forward(state,tile,False),768)
    if preview:
        mask=cv2.dilate((prob>.60).astype(np.uint8),np.ones((3,3),np.uint8))*255
        mask,meta["blue_print_protected"]=protect_print(rgb,mask,prob,device)
        coverage=cv2.countNonZero(mask)/mask.size
        out=rgb.copy()
        if 0<coverage<=.35:
            out[mask!=0]=255
        return (out,coverage),meta
    return prob,meta
