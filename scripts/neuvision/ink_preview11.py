"""Compact CPU preview for upright papers with dark, dense typesetting."""
import cv2
import numpy as np

if __package__:
    from . import ink_cpu, ink_speed, ink_detail, ink_fractions
else:
    import ink_cpu, ink_speed, ink_detail, ink_fractions


def kernel(h, w):
    return np.ones((h, w), np.uint8)


def micro_level(gray):
    """Return a sheet-specific near-black cutoff, or keep the larger model.

    Thin pencil pages, photos with large filled illustrations and very deep
    shadows need more context. Decide before inference so we run only once.
    """
    h, w = gray.shape
    if h < 960:
        return None
    body = gray[h//14:-h//14:4, w//10:-w//10:4]
    hist = cv2.calcHist([body], [0], None, [256], [0, 256]).ravel()
    black = int(np.searchsorted(hist.cumsum(), .01 * body.size))
    if black > 52:
        return None
    filled = cv2.blur(cv2.compare(body, 155, cv2.CMP_LT), (9, 5))
    if cv2.countNonZero(cv2.compare(filled, 200, cv2.CMP_GT)) > .012 * filled.size:
        return None
    return min(45, max(19, round(1.1 * black)))


def print_zones(gray, blue, cutoff=None):
    """Compute row contrast and very dark stroke support while the net runs."""
    h, w = gray.shape
    # Distinguish strongly typeset sheets from light pencil-only answer pages.
    sample = gray[::6, ::6]
    if cv2.countNonZero(cv2.compare(sample, 60, cv2.CMP_LE)) < .005*sample.size:
        return None
    dark = cv2.compare(gray, 84 if blue else 79, cv2.CMP_LT)
    small = cv2.resize(dark, (w//2, h//2), interpolation=cv2.INTER_AREA)
    rows = cv2.blur(small, (57, 6))
    peak = cv2.addWeighted(rows, 1., cv2.blur(rows, (1, 21)), -.72, 0.)
    run = cv2.compare(peak, 23 if blue else 30, cv2.CMP_GE)
    belt = cv2.dilate(run, kernel(6, 11))
    belt = cv2.resize(belt, (w, h), interpolation=cv2.INTER_NEAREST)
    low = cv2.compare(gray, 43 if blue else 19, cv2.CMP_LT)
    part = cv2.blur(low, (13, 9))
    deep = cv2.dilate(cv2.compare(part, 7 if blue else 6, cv2.CMP_GE), kernel(5, 9))
    # Dense recurring dark strokes are stronger evidence than isolated dots.
    # Keep them even if the context model mistakes a whole equation for ink.
    core = cv2.blur(low, (19, 13))
    dense = cv2.dilate(cv2.compare(core, 12, cv2.CMP_GE), kernel(7, 15))
    row = cv2.compare(cv2.blur(core, (63, 7)), 11 if blue else 8, cv2.CMP_GT)
    cv2.bitwise_and(dense, cv2.dilate(row, kernel(11, 15)), dst=dense)
    # Long horizontal and vertical segments meeting in the interior indicate
    # axes, plotted diagrams or printed grids. Keep the labels at the crossing.
    across = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel(1, 36))
    along = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel(16, 1))
    joints = cv2.compare(cv2.min(across, along), 41, cv2.CMP_GT)
    if cv2.countNonZero(joints):
        field = cv2.dilate(joints, kernel(36, 36))
        cv2.bitwise_or(deep, cv2.resize(field, (w, h), interpolation=cv2.INTER_NEAREST), dst=deep)
    if cutoff is not None and not blue:
        # A continuous line of type is stronger evidence than isolated marks.
        rows = cv2.dilate(cv2.compare(rows, 68, cv2.CMP_GE), kernel(6, 13))
        cv2.bitwise_or(dense, cv2.resize(rows, (w, h), interpolation=cv2.INTER_NEAREST), dst=dense)
        local = cv2.blur(cv2.compare(gray, cutoff, cv2.CMP_LT), (17, 13))
        return belt, deep, dense, cv2.dilate(cv2.compare(local, 4, cv2.CMP_GE), kernel(9, 15))
    return belt, deep, dense


def inline_gaps(gray, logits):
    """Locations between two aligned clusters of confidently printed strokes."""
    h, w = gray.shape
    print_ink = cv2.bitwise_and(cv2.compare(gray, 79, cv2.CMP_LT),
                               cv2.compare(logits, -3., cv2.CMP_LT))
    half = cv2.resize(print_ink, (w//2, h//2), interpolation=cv2.INTER_AREA)
    anchors = cv2.compare(cv2.blur(half, (17, 6)), 30, cv2.CMP_GE)
    # Constant zero padding prevents a single block beside a margin from
    # protecting the rest of that line. Retain gaps about 26-120 pixels wide.
    joined = cv2.morphologyEx(anchors, cv2.MORPH_CLOSE, kernel(1, 61),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
    gaps = cv2.morphologyEx(cv2.subtract(joined, anchors), cv2.MORPH_OPEN, kernel(1, 13))
    return cv2.resize(cv2.dilate(gaps, kernel(6, 3)), (w, h), interpolation=cv2.INTER_NEAREST)


def removal_mask(gray, logits, blue, zones, red, micro=False):
    k = kernel(3, 3)
    if micro and blue:
        logits = cv2.subtract(logits, .35)
    level = -2.65 if zones is None else (-2.7 if blue else -1.82)
    mask = cv2.dilate(cv2.compare(logits, level, cv2.CMP_GT), k)
    if zones is not None:
        belt, deep, dense = zones[:3]
        # An isolated, uncertain pen prediction cannot erase a printed line.
        for area, threshold, size in ((belt, 3.0 if blue else 2.15, 3), (deep, 2.4, 5)):
            strong = cv2.dilate(cv2.compare(logits, threshold, cv2.CMP_GE), kernel(size, size))
            cv2.bitwise_and(mask, cv2.bitwise_or(cv2.bitwise_not(area), strong), dst=mask)
        cv2.bitwise_and(mask, cv2.bitwise_not(dense), dst=mask)
        if len(zones) == 4:
            strong = cv2.dilate(cv2.compare(logits, 2.1, cv2.CMP_GE), kernel(9, 9))
            # A small model can give high pen scores to italic variables in
            # the middle of a sentence. Require both dark type and neighbours.
            cv2.bitwise_and(strong, cv2.bitwise_not(inline_gaps(gray, logits)), dst=strong)
            cv2.bitwise_and(mask, cv2.bitwise_or(cv2.bitwise_not(zones[3]), strong), dst=mask)
    if red is not None and 0 < cv2.countNonZero(red) < .01*red.size:
        marks = cv2.bitwise_and(red, cv2.compare(logits, -8., cv2.CMP_GT))
        cv2.bitwise_or(mask, cv2.dilate(marks, k), dst=mask)
    mask = ink_fractions.protect(gray, mask, logits)
    return ink_fractions.short_fractions(gray, mask, logits)


def cast_mask(gray, logits, *, crowded):
    """Separate dark handwritten workings from nearby typeset equations."""
    if not crowded:
        mask = ink_cpu.seed_mask(logits, 2.8, kernel(3, 3))
    else:
        # Dense, dark pen and a blue cast can trip the usual black-print
        # guard on an entire answer. Recover only confident groups separated
        # from lines containing repeated low-scoring dark characters.
        strong = cv2.dilate(cv2.compare(logits, 3.7, cv2.CMP_GT), kernel(11, 11))
        support = cv2.bitwise_and(strong, cv2.compare(logits, .3, cv2.CMP_GT))
        mask = cv2.dilate(support, kernel(3, 3))
        anchors = cv2.bitwise_and(cv2.compare(gray, 125, cv2.CMP_LT), cv2.compare(logits, .5, cv2.CMP_LT))
        groups = cv2.compare(cv2.blur(anchors, (17, 9)), 15, cv2.CMP_GT)
        # Include the trailing terms of a short printed equation.
        span = round(.26 * max(gray.shape)) | 1
        cv2.bitwise_and(mask, cv2.bitwise_not(cv2.dilate(groups, kernel(29, span))), dst=mask)
    mask = ink_fractions.protect(gray, mask, logits)
    return ink_fractions.short_fractions(gray, mask, logits)


def try_preview(clean, n, kind, *, guarded=False):
    h, w = clean.shape[:2]
    if not (n <= 4 and kind in (0, 2) and 800 <= h <= 1088 and .5*h <= w < h):
        return None
    path = ink_cpu.WEIGHTS / "ink-formula.onnx"
    if not path.is_file() or not ink_speed.enabled(path) or (kind == 0 and ink_detail.sparse_blue(clean)):
        return None
    blue = kind == 2
    gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
    small = ink_cpu.WEIGHTS / "ink-micro.onnx"
    cutoff = micro_level(gray) if small.is_file() else None
    muted = vivid = False
    if cutoff is not None:
        # A dark blue-grey cast can resemble faint pencil to the micro net.
        r, g, b = cv2.split(clean[::4, ::4])
        chroma = cv2.subtract(b, cv2.max(r, g))
        vivid = cv2.countNonZero(cv2.compare(chroma, 35, cv2.CMP_GT)) > .01 * chroma.size
        shade = cv2.compare(chroma, 18, cv2.CMP_GT)
        dark = cv2.compare(gray[::4, ::4], 125, cv2.CMP_LT)
        muted = not blue and cv2.countNonZero(cv2.bitwise_and(shade, dark)) > .15 * cv2.countNonZero(dark)
        if muted:
            cutoff = None
    micro = cutoff is not None
    net, sha, engine = ink_cpu.preview_session(small if micro else path, n)
    expected = ink_cpu.MICRO_HASH if micro else ink_cpu.FORMULA_HASH
    if engine is None or sha != expected:
        return None
    src = cv2.cvtColor(cv2.GaussianBlur(gray, (3, 3), .95), cv2.COLOR_GRAY2RGB)
    lifted = zones = red = None

    def prepare():
        nonlocal lifted, zones, red
        if not muted:
            zones = print_zones(gray, blue, cutoff)
        if blue:
            red = ink_detail.colour_pixels(clean, True)
        lifted = cv2.LUT(clean, ink_cpu._LIFT)

    logits, wh = engine.forward(net, src, h, during=prepare)
    crowded = False
    if blue and not micro and zones is not None:
        emphasis = cv2.bitwise_and(cv2.compare(gray, 125, cv2.CMP_LT), cv2.compare(logits, 3.9, cv2.CMP_GT))
        crowded = cv2.countNonZero(emphasis) > .005 * gray.size
    mask = ink_detail.indigo_mask(clean, gray, logits) if micro and blue and vivid else None
    if muted or crowded:
        mask = cast_mask(gray, logits, crowded=crowded)
    elif mask is None:
        mask = removal_mask(gray, logits, blue, zones, red, micro)
    if guarded and micro and not blue:
        if __package__:
            from .ink_review import answer_slots
        else:
            from ink_review import answer_slots
        # Strong pen votes inside repeated answer spaces can override the
        # general near-black print guard. Preserve the two bars themselves.
        for top,bottom,left,right in answer_slots(gray, cv2.compare(logits,1.,cv2.CMP_GT)):
            roi=np.s_[top:bottom,left:right]
            local=cv2.dilate(cv2.compare(logits[roi],.3,cv2.CMP_GT),kernel(3,3))
            cv2.bitwise_or(mask[roi],local,dst=mask[roi])
    if micro and vivid:
        mask = ink_detail.protect_grid(gray, mask)
    model = "NEUVision/InkMicro" if micro else "NEUVision/InkFormula"
    info = ink_cpu._cpu_info(model, sha, n, wh, engine, blue_print_protected=False,
                             color_cast_compensated=blue, preview_route="micro" if micro else "formula")
    return ink_cpu._preview_result(clean, mask, lifted, info)
