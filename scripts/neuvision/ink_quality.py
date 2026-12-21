"""Optional CUDA second pass on whole, isolated strokes left by the guarded scan."""
import os
from importlib.util import find_spec

import cv2
import numpy as np

if __package__:
    from .examink import load_net, weights_path
    from .handwriting import _MODEL_LOCK, _infer
else:
    from examink import load_net, weights_path
    from handwriting import _MODEL_LOCK, _infer


def available():
    return (os.getenv("NEUVISION_INK_BACKEND", "auto").strip().lower() != "cpu"
            and weights_path().is_file() and find_spec("torch") is not None
            and find_spec("safetensors") is not None)


def _typeset(index, pool, labels, stats, centres, erased, cache):
    """Check neighbours on the same baseline, then for a recurring glyph."""
    x, y, width, h, area = stats[index]
    others = pool[pool != index]
    left, top, widths, heights, sizes = stats[others].T
    dx, dy = np.abs(centres[others] - centres[index]).T
    gap = dx - (widths + width) * .5
    aligned = np.minimum(abs(top-y), abs(top+heights-y-h)) < .12*h
    intact = erased[others] < .10*sizes
    if np.any((abs(top-y) <= .15*h) & (abs(top+heights-y-h) <= .15*h)
              & (gap < .72*h) & (erased[others] < .05*sizes)):
        return True
    if np.any(aligned & (heights > .34*h) & (heights < 1.75*h) & (gap < .46*h) & (sizes > .06*area)):
        return True
    if np.any(intact & (heights > .3*h) & (heights < 1.8*h) & (gap < .2*h) & (dy < .54*h)):
        return True

    def shape(i):
        if i not in cache:
            l, t, w, b, _ = stats[i]
            crop = np.float32(labels[t:t+b, l:l+w] == i)
            small = cv2.resize(crop, (20, 30), interpolation=cv2.INTER_AREA)
            cache[i] = small / np.sqrt((small**2).sum()+1e-6)
        return cache[i]

    similar = (abs(heights-h) < .24*h) & (abs(widths-width) < .25*width)
    return any((shape(index)*shape(j)).sum() > .88 for j in others[similar])


def _answer_strokes(source, mask, rules, fine, context, student, unit):
    """Limit extra removal to the answer side of an isolated equals sign."""
    height, width = mask.shape
    extra = np.zeros_like(mask)
    stats = cv2.connectedComponentsWithStats(rules)[2][1:]
    bars = stats[(stats[:, 2] < 82*unit) & (stats[:, 2] > 3*stats[:, 3])]
    if len(bars) > 1200:
        return extra
    for x, y, w, h, _ in bars:
        gap = bars[:, 1] + .5*bars[:, 3] - y - .5*h
        pair = ((abs(bars[:, 0]-x) < .17*w) & (bars[:, 2] > .6*w) & (bars[:, 2] < 1.55*w)
                & (gap >= .14*w) & (gap <= .52*w))
        if pair.sum() != 1:
            continue
        left, top, length, thickness, _ = bars[pair][0]
        span = min(length, w)
        mid = round(.5*(y+top) + .25*(h+thickness))
        start = max(x, left) + span
        if y+h >= top or start >= width-2:
            continue
        # Chinese characters such as 示 can also contain a pair of rules.
        core = slice(int(max(x,left)+.15*span), int(min(x+w,left+length)-.15*span))
        between = mask[y+h:top, core]
        pad = max(3, round(.39*span))
        above = mask[max(0, y-pad):max(0, y-1), core]
        below = mask[top+thickness+1:top+thickness+pad, core]
        if (not between.size or np.count_nonzero(between) > .22*between.size
                or max(np.count_nonzero(above), np.count_nonzero(below)) > .18*span*pad):
            continue
        y0 = max(0, mid-int(1.6*span))
        box = np.s_[y0:min(height, mid+int(1.6*span)), start:min(width, start+int(4.5*span))]
        dark = mask[box] != 0
        votes = (fine[box] > .95) & (context[box] > .85) & (student[box] > .36) & dark
        if votes.sum() < .12*span*span:
            continue
        spread = np.ptp(source[box], axis=2)
        weak = (fine[box] > .5) & (context[box] > .3) & (student[box] > .08) & (spread < 26)
        n, labels, components, _ = cv2.connectedComponentsWithStats(mask[box])
        xs, ys, widths, heights, sizes = components.T
        supported = np.bincount(labels[votes], minlength=n)
        broad = np.bincount(labels[weak & dark], minlength=n)
        accept = ((heights > .9*span) & (widths < 4*span) & (widths > .12*span)
                  & (sizes > .75*span) & (ys > 0) & (ys+heights < dark.shape[0])
                  & (abs(ys+.5*heights+y0-mid) < .6*span)
                  & (supported > .30*sizes) & (broad > .5*sizes)
                  & ((supported > .48*sizes) | (broad > .82*sizes))
                  & (np.bincount(labels[spread > 32], minlength=n) < .03*sizes))
        accept[0] = False
        if not accept.any():
            continue
        # Never continue through a printed unit, a box, or another question.
        stops = (~accept) & (heights > .55*span) & (sizes > 1.8*span) & (widths > .30*span)
        stops[0] = False
        for i in np.flatnonzero(accept & (widths > .6*span)):
            l, t, bw, bh, _ = components[i]
            patch = dark[t:t+bh, l:l+bw]
            vertical = patch.sum(axis=0) > .72*bh
            if vertical[:bw//3].any() and vertical[-bw//3:].any() and (patch.sum(axis=1) > .70*bw).any():
                stops[i] = True
        if stops.any():
            accept &= xs < xs[stops].min()
        selected = accept[labels]
        fill = cv2.dilate(selected.view(np.uint8), np.ones((3,3), np.uint8))
        fill[dark & ~selected] = 0
        extra[box] |= fill
    return extra


def _paired_pens(mask, dark, white, fine, student, spread, end, y, h, top, thickness, w):
    """Check for two tall pen strokes, the first crossing the tips of both rules."""
    # Work on the original ink. The right stroke may be split after the first
    # pass, and often disappears entirely in the lower-resolution prediction.
    y0 = max(0, y-round(1.4*w))
    x0 = end-round(.50*w)
    box = np.s_[y0:top+round(1.4*w), x0:end+round(1.4*w)]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark[box])
    upper, lower = y-y0, top-y0
    first = labels[upper+h//2, 1]
    if not first or labels[lower+thickness//2, 1] != first:
        return
    _, t, width, height, _ = stats[first]
    if (t == 0 or t+height >= labels.shape[0] or t > upper-.20*w
            or t+height < lower+thickness+.25*w or height < 1.15*w or width > .81*w):
        return
    stem = labels == first
    stem[upper:upper+h] = stem[lower:lower+thickness] = False
    # Ignore the one-pixel bevel along slightly skewed printed bars.
    stem[:, :round(.20*w)] = False
    rows = stem.sum(axis=1)
    caps = stem[:upper].any(axis=0) | stem[lower+thickness:].any(axis=0)
    if (np.count_nonzero(rows) != height-h-thickness or rows.max() > .36*w
            or np.count_nonzero(caps) > .40*w or (spread[box][stem] > 25).any()
            or np.mean((fine[box][stem] > .65) & (student[box][stem] > .12)) < .20):
        return
    for i, (l, b, sw, sh, area) in enumerate(stats[1:], 1):
        if (l < width+1 or l > width+.7*w or l+sw == labels.shape[1]
                or b == 0 or b+sh == labels.shape[0] or not .1*w < sw < .42*w
                or abs(b-t) > .22*w or abs(sh-height) > .25*w or area < .35*sw*sh):
            continue
        pen = labels == i
        if (white[box][pen].mean() < .20 or (spread[box][pen] > 25).any()
                or np.mean((fine[box][pen] > .92) & (student[box][pen] > .40)) < .65):
            continue
        selected = stem | pen
        fill = cv2.dilate(selected.view(np.uint8), np.ones((3, 3), np.uint8))
        fill[(labels != 0) & ~selected] = 0
        mask[box] |= fill
        return


def _trim_equals(mask, dark, white, fine, context, student, unit, spread):
    """Separate a pen tail attached to the right tip of an otherwise intact equals sign."""
    live = dark.copy()
    live[white | (mask != 0)] = 0
    kernel = np.ones((1, max(9, round(15*unit))), np.uint8)
    rules = cv2.morphologyEx(live, cv2.MORPH_OPEN, kernel)
    stats = cv2.connectedComponentsWithStats(rules)[2][1:]
    bars = stats[(stats[:, 2] < 80*unit) & (stats[:, 2] > 4*stats[:, 3])]
    if len(bars) > 1200:
        return
    for x, y, w, h, _ in bars:
        gap = bars[:, 1]+.5*bars[:, 3]-y-.5*h
        pair = ((abs(bars[:, 0]-x) < .12*w) & (abs(bars[:, 2]-w) < .18*w)
                & (gap >= .16*w) & (gap <= .49*w))
        if pair.sum() != 1:
            continue
        left, top, length, thickness, _ = bars[pair][0]
        end = min(x+w, left+length)
        if top <= y+h or y < w or end+w >= live.shape[1] or top+w >= live.shape[0]:
            continue
        centre = live[y-w:top+w, x+w//5:x+2*w//3]
        if np.count_nonzero(centre[:w-1]) + np.count_nonzero(centre[w+top-y+thickness+1:]):
            continue
        if np.any(centre[w+h:w+top-y]):
            continue
        right = np.s_[y-w:top+w, end:end+w]
        if np.count_nonzero((dark[right] != 0) & (live[right] == 0)) < .1*w*w:
            continue
        _paired_pens(mask, dark, white, fine, student, spread, end, y, h, top, thickness, w)
        # Keep the full width and thickness of both bars. Only short protrusions
        # connected to their right edge qualify, never a free-standing digit.
        box = np.s_[y-w:top+w, end-round(.25*w):end+round(.18*w)]
        tip = live[box].copy()
        low = w+top-y
        tip[w:w+h] = tip[low:low+thickness] = 0
        if not tip.any():
            continue
        n, labels, components, _ = cv2.connectedComponentsWithStats(tip)
        xs, ys, widths, heights, sizes = components.T
        vote = (fine[box] > .75) & (context[box] > .42) & (student[box] > .14)
        near = (ys+heights == w) | (ys == w+h) | (ys+heights == low) | (ys == low+thickness)
        bridge = (ys == w+h) & (ys+heights == low)
        accept = (near & (bridge | ((xs > 0) & (heights > .20*w)))
                  & (np.bincount(labels[spread[box] > 25], minlength=n) < .05*sizes)
                  & (xs+widths < tip.shape[1]) & (ys > 0)
                  & (ys+heights < tip.shape[0]) & (widths < .32*w)
                  & (np.bincount(labels[vote], minlength=n) > .70*sizes))
        accept[0] = False
        mask[box] |= accept[labels].view(np.uint8)


def _boxed_answers(dark, spread, fine, context, student, unit):
    """Find near-square answer cells and grow from pen seeds inside their borders."""
    marks = np.zeros_like(dark)
    kernel = np.ones((3, 3), np.uint8)
    contours = cv2.findContours(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel),
                                cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (32*unit < min(w, h) and max(w, h) < 168*unit
                and .70 < w/h < 1.4 and cv2.contourArea(contour) > .74*w*h):
            continue
        margin = max(3, round(.09*min(w, h)))
        if min(w, h) <= 2*margin:
            continue
        box = dark[y:y+h, x:x+w]
        sides = (box[:margin], box[-margin:], box[:, :margin].T, box[:, -margin:].T)
        if any(np.mean(side.any(0)) < .80 for side in sides):
            continue
        inside = np.s_[y+margin:y+h-margin, x+margin:x+w-margin]
        ink = dark[inside] != 0
        n = ink.sum()
        if not .025*ink.size < n < .44*ink.size:
            continue
        p, q, s = fine[inside], context[inside], student[inside]
        pen = ink & (p > .90) & (q > .72) & (s > .20)
        protected = ((p < .08) & (q < .08)) | (spread[inside] > 28)
        if pen.sum() < .47*n or (ink & protected).sum() > .14*n:
            continue
        count, labels = cv2.connectedComponents((ink & ~protected).view(np.uint8))
        supported = np.bincount(labels[pen], minlength=count) > 0
        supported[0] = False
        active = supported[labels]
        fill = cv2.dilate(active.view(np.uint8), kernel)
        fill[ink & ~active] = 0
        marks[inside] |= fill
    return marks


def _finish_fragments(stats, centres, erased, horizontal, votes, fine, context, student, spread, unit):
    """Finish broken digits, but veto adjacent typeset runs even if partly erased."""
    _, y, w, h, area = stats.T
    pen = votes(((fine > .89) | (context > .85)) & (student > .20))
    backed = votes((fine > .4) & (context > .25))
    strong = votes((fine > .985) & (context > .98) & (student > .44))
    shape = ((area >= 12*unit*unit) & (h < 118*unit) & (w < 145*unit) & (h > 6*unit)
             & (area < .68*h*w))
    shape[0] = False
    sure = ((strong > .80*area) & (h >= 15*unit) & (w >= 4*unit) & (w < 2.4*h)
            & (horizontal < .20*area))
    partial = ((erased > .14*area) & (pen > .55*area) & (backed > .70*area)
               & (horizontal < .25*area))
    remove = (shape & (partial | sure) & (erased < .99*area) & (votes(spread > 25) < .10*area))
    pool = np.flatnonzero((area > 15*unit*unit) & (h > 9*unit) & (h < 150*unit) & (w < 155*unit))
    if len(pool)*remove.sum() > 2_000_000:
        remove.fill(False)
    for i in np.flatnonzero(remove):
        others = pool[(pool != i) & (h[pool] > .32*h[i]) & (h[pool] < 1.85*h[i])]
        gap = abs(centres[others, 0]-centres[i, 0]) - .5*(w[others]+w[i])
        others = others[gap < .48*h[i]]
        top = abs(y[others]-y[i]) < .12*h[i]
        bottom = abs(y[others]+h[others]-y[i]-h[i]) < .12*h[i]
        regular = top & bottom & ((abs(w[others]-w[i]) < .16*w[i]) | (erased[others] < .05*area[others]))
        aligned = (top | bottom) & (erased[others] < .08*area[others])
        if regular.any() or (aligned.any() and not sure[i]):
            remove[i] = False
    # Return missing strokes of largely intact print only where both views agree.
    repair = (shape & (h > 12*unit) & (erased > 0) & (erased < .80*area)
              & (votes((fine < .03) & (context < .03)) > .80*area) & (pen < .04*area))
    return remove, repair


def _large_answers(stats, centres, votes, dark, fine, context, student, coloured, unit):
    """Handle close-ups where a normal pen stroke spans a small printed rule."""
    x, y, w, h, area = stats.T
    shape = ((w > 8*unit) & (h > 18*unit) & (w < 490*unit) & (h < 370*unit)
             & (w < 2.3*h) & (area > 180*unit**2) & (area < .72*w*h)
             & (x > 0) & (y > 0) & (x+w < dark.shape[1]) & (y+h < dark.shape[0])
             & (coloured < .03*area))
    large = shape & (h > 115*unit) & (area > 820*unit**2)
    if large.sum() < 6:
        return False

    # Establish the scale on several independent marks before accepting any.
    agree = votes((fine > .95) & (context > .95))
    backed = votes(student > .08)
    seeds = large & (agree > .85*area) & (backed > .18*area)
    if seeds.sum() < 6 or area[seeds].sum() < .008*dark.size:
        return False
    scale = np.median(h[seeds])
    kernel = np.ones((1, round(1.14*scale) | 1), np.uint8)
    lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    candidates = (shape & (agree > .78*area) & ((backed > .10*area) | (agree > .95*area))
                  & (votes(lines != 0) < .02*area))
    # A close-up of a typeset row or a list of identical digits is ambiguous.
    # Demand multiple nearby large strokes with irregular baselines.
    anchors = centres[candidates & (h > .65*scale) & (backed > .18*area)]
    if len(anchors)*candidates.sum() > 500_000:
        return False
    for i in np.flatnonzero(candidates):
        dx, dy = np.abs(anchors - centres[i]).T
        row = anchors[(dx < 4.5*scale) & (dy < .84*scale), 1]
        if row.size < 3 or np.ptp(row) < .12*scale:
            candidates[i] = False
    return candidates


def _stroke_mask(source, result, fine, context, student, repairs=None):
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    unit = max(gray.shape) / 2400
    dark = cv2.compare(gray, 167, cv2.CMP_LT)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(dark)
    fg = dark != 0
    # A page of speckles should not trigger quadratic font matching.
    if count > 45000:
        return None
    _, _, widths, heights, sizes = stats.T
    def votes(selected):
        return np.bincount(labels[selected & fg], minlength=count)

    white = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY) >= 220
    erased = votes(white)
    strong = votes((fine > .97) & (context > .94) & (student > .45))
    support = votes((fine > .65) & (context > .60) & (student > .09))
    keep = ((heights >= 17*unit) & (heights <= 130*unit) & (widths >= 4*unit)
            & (widths <= 200*unit) & (widths < 2.8*heights) & (sizes >= 33*unit*unit)
            & (sizes < .55*widths*heights) & (erased < .98*sizes)
            & (strong > .28*sizes) & (support > .66*sizes))
    keep[0] = False
    r, g, b = cv2.split(source)
    spread = cv2.subtract(cv2.max(r, cv2.max(g, b)), cv2.min(r, cv2.min(g, b)))
    tinted = cv2.dilate(cv2.compare(spread, 25, cv2.CMP_GT), np.ones((3, 3), np.uint8))
    coloured = votes(tinted != 0)
    keep &= coloured < .05*sizes
    # Horizontal rules, fraction bars and nearby denominators are at risk
    # even when fine-scale handwriting probabilities are very high.
    rule = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, max(9, round(15*unit))), np.uint8))
    band = cv2.dilate(rule, np.ones((round(85*unit)+1, max(3, round(6*unit))), np.uint8))
    certain = votes((fine > .98) & (context > .99) & (student > .18))
    horizontal = votes(rule != 0)
    keep &= (horizontal < .1*sizes) & ((votes(band != 0) < .15*sizes) | (certain > .66*sizes))
    pool = np.flatnonzero((heights >= 9*unit) & (heights <= 146*unit) & (widths >= 3*unit)
                          & (widths <= 136*unit) & (sizes > 25*unit*unit))
    if len(pool) * keep.sum() > 2_000_000:
        return None
    cache = {}
    for i in np.flatnonzero(keep):
        if _typeset(i, pool, labels, stats, centres, erased, cache):
            keep[i] = False
    large = _large_answers(stats, centres, votes, dark, fine, context, student, coloured, unit)
    selected = keep[labels]
    mask = cv2.dilate(selected.view(np.uint8), np.ones((3, 3), np.uint8))
    if np.any(large):
        dense = large[labels]
        selected |= dense
        mask |= cv2.dilate(dense.view(np.uint8), np.ones((5, 5), np.uint8))
    mask[fg & ~selected] = 0
    mask |= _answer_strokes(source, dark, rule, fine, context, student, unit)
    if erased[1:].any():
        erased += votes((mask != 0) & ~white)
        remove, repair = _finish_fragments(stats, centres, erased, horizontal, votes,
                                            fine, context, student, spread, unit)
        for i in np.flatnonzero(remove & (erased == 0)):
            if _typeset(i, pool, labels, stats, centres, erased, cache):
                remove[i] = False
        if remove.any():
            extra = remove[labels]
            fill = cv2.dilate(extra.view(np.uint8), np.ones((3, 3), np.uint8))
            fill[fg & ~extra] = 0
            mask |= fill
        mask |= _boxed_answers(dark, spread, fine, context, student, unit)
        _trim_equals(mask, dark, white, fine, context, student, unit, spread)
        if repairs is not None and repair.any():
            repairs[:] = repair[labels] & white & (fine < .30) & (context < .25) & (mask == 0)
    return mask


def _views(large):
    """Caller owns the shared model lock. A failed detail pass leaves the CPU result usable."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        net = load_net(weights_path())
        if net.device != "cuda":
            return False
        scale = min(1., 1568/max(large.shape[:2]))
        shape = tuple(max(1, round(x*scale)) for x in large.shape[1::-1])
        small = cv2.resize(large, shape, interpolation=cv2.INTER_AREA)
        return _infer(large, net)[0], _infer(small, net)[0]
    except (ImportError, OSError, RuntimeError):
        return False


def parallel_masks(image, export_mask, evidence):
    """Run the CPU student on the same read-only view while CUDA processes both scales."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        student = pool.submit(export_mask, image, False)
        evidence["views"] = _views(image)
        return student.result()


def refine(source, result, prob, info, views=None):
    """On missing CUDA, retain the guarded result and report the fallback."""
    if prob is None or not available():
        info["detail_pass"] = "unavailable"
        info["warnings"].append("未运行显卡复查，保留公式保护结果。请检查权重、CUDA 和运行环境。")
        return
    original = source
    h, w = source.shape[:2]
    if max(h, w) > 2600:
        # Bound memory at the native analysis grid, including full-size originals.
        size = prob.shape[1::-1]
        source = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
        base = cv2.resize(result, size, interpolation=cv2.INTER_AREA)
    else:
        base = result
        size = (w, h)
    if views is None:
        large = source if source.shape[:2] == prob.shape else cv2.resize(
            source, prob.shape[::-1], interpolation=cv2.INTER_CUBIC if max(prob.shape) > max(source.shape[:2])
            else cv2.INTER_AREA)
        with _MODEL_LOCK:
            views = _views(large)
    if views is False:
        info["detail_pass"] = "fallback"
        info["warnings"].append("显卡复查未完成，已保留公式保护结果。请检查 CUDA 或显存。")
        return
    full, context = views
    if not all(np.isfinite(v).all() for v in (full, context, prob)):
        raise RuntimeError("复查数据异常，请检查试卷模型。")
    fine, wide, student = (cv2.resize(v, size) for v in (full, context, prob))
    repairs = np.zeros(base.shape[:2], np.uint8)
    mask = _stroke_mask(source, base, fine, wide, student, repairs)
    if repairs.any():
        if repairs.shape != (h, w):
            repairs = cv2.resize(repairs, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.copyTo(original, repairs, result)
    info["detail_restored_pixels"] = cv2.countNonZero(repairs)
    info.update(detail_pass="cuda", detail_model="ynyg/ExamInk-Seg", detail_sizes=[list(prob.shape[::-1]), list(context.shape[::-1])])
    pixels = 0
    if mask is not None and mask.any():
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        pixels = int(np.count_nonzero((cv2.cvtColor(result, cv2.COLOR_RGB2GRAY) < 145) & (mask != 0)))
        result[mask != 0] = 255
    info["detail_dark_pixels"] = pixels
    info["warnings"].insert(0, "显卡已复查，请核对公式与连写答案。")
