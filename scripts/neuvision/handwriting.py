"""Automatic practice copy. Only change the detected strokes on the cleaned page."""
from threading import Lock
import math
import cv2
import numpy as np

if __package__:
    from .examink import load_net, weights_path
else:
    from examink import load_net, weights_path


# Preview and batch workers share a single device allocation.
_MODEL_LOCK = Lock()


def release_model():
    """Give back model and temporary memory when the scanner is closed."""
    import sys
    if __package__:
        from .ink_runtime import student, ink_cpu
    else:
        from ink_runtime import student, ink_cpu
    with _MODEL_LOCK:
        ink_cpu.session.cache_clear()
        speed=sys.modules.get((__package__+"." if __package__ else "")+"ink_speed")
        if speed is not None:
            speed.release()
        if not (load_net.cache_info().currsize or student.cache_info().currsize):
            return
        load_net.cache_clear()
        student.cache_clear()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def _infer(small, net):
    if net.device != "cuda":
        return _predict(small, net, 896), 896
    gpu = net.torch.cuda
    free, _ = gpu.mem_get_info()
    available = free + max(0, gpu.memory_reserved() - gpu.memory_allocated())
    limit = 768 if available < 1800 * 2**20 else 1280
    try:
        return _predict(small, net, limit), limit
    except gpu.OutOfMemoryError:
        # Leave the exception scope before retrying to drop its tensor refs.
        pass
    gpu.empty_cache()
    return _predict(small, net, 576), 576


def _tiles(length, limit, overlap=128):
    """Tile with context, copying each pixel from the nearest tile centre."""
    count = max(1, math.ceil((length - overlap) / (limit - overlap)))
    size = min(limit, math.ceil((length + overlap*(count-1)) / (32*count))*32)
    starts = np.linspace(0, length-size, count).round().astype(int)
    edges = [0, *((starts[1:] + starts[:-1] + size) // 2), length]
    return [(slice(a, a+size), slice(i, j), slice(i-a, j-a))
            for a, i, j in zip(starts, edges, edges[1:])]


def _predict(rgb, net, limit):
    h, w = rgb.shape[:2]
    image = cv2.copyMakeBorder(rgb, 0, -h % 32, 0, -w % 32, cv2.BORDER_REPLICATE)
    rows, cols = _tiles(image.shape[0], limit), _tiles(image.shape[1], limit)
    prob = np.empty(image.shape[:2], np.float32)
    for y, oy, iy in rows:
        for x, ox, ix in cols:
            prob[oy, ox] = net(image[y, x])[iy, ix]
    return prob[:h, :w]


def _mask(prob, rgb, lite=False, threshold=None):
    # Keep faint fringes adjacent to a confident core. Unconditional dilation
    # into neighbouring figures and printed equations can destroy thin strokes.
    core = cv2.compare(prob, threshold if threshold is not None else (.60 if lite else .46), cv2.CMP_GE)
    close = cv2.dilate(core, np.ones((3, 3), np.uint8))
    mask = cv2.bitwise_and(close, cv2.compare(prob, .18 if lite else .075, cv2.CMP_GE))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # Soft coloured edges of a teacher's mark can be almost white.
    channels = cv2.split(rgb)
    r, g, b = channels
    color = cv2.subtract(cv2.max(r, b), cv2.min(g, cv2.min(r, b)))
    tint = cv2.compare(color, 16, cv2.CMP_GT)
    mask |= cv2.bitwise_and(tint, cv2.dilate(mask, np.ones((5, 5), np.uint8)))
    # A long red tick can become too thin for the network halfway along
    # a stroke. Follow connected red pixels only from recognised ink.
    red = cv2.compare(cv2.subtract(r, cv2.max(g, b)), 17, cv2.CMP_GT)
    if cv2.countNonZero(red):
        groups = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(groups)
        votes = np.bincount(labels[cv2.bitwise_and(red, core) != 0], minlength=n)
        sizes = stats[:, cv2.CC_STAT_AREA]
        keep = (votes >= np.maximum(3, sizes*.045)) & (sizes < prob.size*.012)
        keep[0] = False
        extra = cv2.bitwise_and(red, keep[labels].astype(np.uint8)*255)
        mask |= cv2.dilate(extra, np.ones((3, 3), np.uint8))
    # Rescue continuous neutral rules (answer blanks and table borders).
    return _protect_rules(rgb,mask,lite,channels=channels)


def _protect_rules(rgb,mask,lite=False,*,channels=None):
    r,g,b=channels if channels is not None else cv2.split(rgb)
    peak=cv2.max(cv2.max(r,g),b)
    black=cv2.compare(peak,165,cv2.CMP_LT)
    if lite:
        # A short vertical digit or a coloured long-division bar is ink.
        chroma=cv2.subtract(peak,cv2.min(r,cv2.min(g,b)))
        black[chroma>28]=0
    span = max(21, (max(mask.shape)//(22 if lite else 45)) | 1)
    for shape in ((1, span), (span, 1)):
        mask[cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones(shape, np.uint8)) != 0] = 0
    return mask


# Gently lift paper grey so that an erased answer does not remain legible
# as reversed white strokes against a grey/bleed-through background.
_PAPER = np.interp(np.arange(256), [0, 150, 185, 210, 231, 255],
                   [0, 150, 193, 239, 255, 255]).round().astype(np.uint8)


def erase_handwriting(rgb, *, preview=False, lite=False, accelerated=False, paper=None, evidence=None):
    """Analyse the entire sheet, with overlap on large pages. No boxes or references."""
    h, w = rgb.shape[:2]
    side = max(h, w)
    if min(h, w) < 96 or side < 320:
        return rgb.copy(), dict(applied=False, warnings=["图像太小，已跳过去手写。"])
    if lite:
        if __package__:
            from .ink_runtime import infer_student, export_mask, protect_print, ink_cpu, _torch_student, use_cpu
        else:
            from ink_runtime import infer_student, export_mask, protect_print, ink_cpu, _torch_student, use_cpu
        if preview:
            with _MODEL_LOCK:
                if paper is not None:
                    (out, fraction), info = ink_cpu.infer_cpu(rgb, True, paper=paper)
                else:
                    (out, fraction), info = (_torch_student if accelerated else infer_student)(rgb, True)
            if fraction > .08 and ink_cpu.small_colour_page(rgb):
                out, fraction = ink_cpu._paper(rgb) if paper is None else paper, 0.
                info["warnings"].append("彩色小图疑似将题框或插图识别成笔迹，已保留题面。建议使用原始照片。")
            info.update(mask_fraction=round(fraction,6), applied=0 < fraction <= .35)
            info["warnings"].append("快速预览，请核对导出结果中的公式和细线。" if info["applied"]
                                    else "未检出可靠手写区域，预览未擦除。")
            return out,info
        if not accelerated and use_cpu():
            with _MODEL_LOCK:
                protected = ink_cpu.unmarked_spread(rgb)
            if protected is not None:
                return rgb.copy(), protected
    scale = min(2., max(1500/side, min(1., (1728 if preview else 2400)/side)))
    size = (max(1, round(w*scale)), max(1, round(h*scale)))
    small = rgb if scale == 1 else cv2.resize(
        rgb, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    with _MODEL_LOCK:
        if lite:
            ink_quality = None
            if evidence is not None and not accelerated and use_cpu():
                if __package__:
                    from . import ink_quality
                else:
                    import ink_quality
            if ink_quality is not None and ink_quality.available():
                prob, info = ink_quality.parallel_masks(small, export_mask, evidence)
            else:
                prob, info = export_mask(small, accelerated)
        else:
            net = load_net(weights_path())
            prob, limit = _infer(small, net)
            info = dict(applied=False, model="ynyg/ExamInk-Seg", device=net.device,
                        weights="fp16" if getattr(net, "compact", False) else "fp32", tile_limit=limit,
                        analysis_size_wh=list(size), warnings=[])
        if not lite and net.device == "cuda":
            gpu = net.torch.cuda
            # Mixed page dimensions otherwise leave gigabytes of inactive
            # blocks cached. Avoid flushing the allocator on every tile.
            # Common 1728px preview shapes fit in the same pool. Allow
            # repeated previews to reuse it, trim sooner on full-size scans.
            if gpu.memory_reserved() - gpu.memory_allocated() > (2368 if preview else 2000) * 2**20:
                gpu.empty_cache()
    if not np.isfinite(prob).all():
        raise RuntimeError("笔迹概率异常，已停止去手写。")
    if evidence is not None:
        evidence["prob"] = prob
    threshold=None
    if lite and "context_size_wh" in info:
        threshold=.56 if info["color_cast_compensated"] else (.70 if h>=w else .63)
    mask = _mask(prob, small, lite, threshold)
    if lite:
        if info.get("provider")=="CPUExecutionProvider":
            info["blue_print_protected"]=ink_cpu.paper_type(small,16)==1
            if info["blue_print_protected"]:
                mask=ink_cpu.protect(small,mask,prob)
        else:
            with _MODEL_LOCK:
                mask,info["blue_print_protected"]=protect_print(small,mask,prob,info["device"])
        if info["blue_print_protected"]:
            _protect_rules(small,mask,True)
        elif info.get("provider")=="CPUExecutionProvider" and cv2.countNonZero(mask):
            if __package__:
                from . import ink_detail
            else:
                import ink_detail
            if ink_detail.sparse_blue(small):
                ink_detail.protect_tables(small,mask)
    fraction = cv2.countNonZero(mask) / mask.size
    info["mask_fraction"] = round(fraction, 6)
    result = rgb.copy()
    if lite and fraction > .08 and ink_cpu.small_colour_page(rgb):
        info["warnings"].append("彩色小图疑似将题框或插图识别成笔迹，已保留题面。建议使用原始照片。")
    elif fraction > .35:
        info["warnings"].append("疑似手写区域过大，未执行擦除，请检查图像是否为试卷。")
    elif fraction == 0:
        info["warnings"].append("未检出有把握的手写笔迹。")
    else:
        if size != (w, h):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.LUT(result, _PAPER, dst=result)
        cv2.add(result, (255, 255, 255, 0), dst=result, mask=mask)
        info["applied"] = True
        info["warnings"].append("请复核手写与印刷重叠处、公式和图形。")
    return result, info
