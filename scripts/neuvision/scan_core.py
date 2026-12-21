"""Offline document scanning for RGB uint8 images."""
import cv2
import numpy as np

STUDENT_MODES = ("exam_lite", "exam_guard")
FAST_MODES = (*STUDENT_MODES, "exam_accel")
EXAM_MODES = ("exam", "exam_detail", *FAST_MODES)
FINGER_MODES = ("book", "color", "gray", "bw", *EXAM_MODES)
MODES = ("color", "gray", "bw", "board", "original", *EXAM_MODES, "book")


def _check_image(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 8):
        raise ValueError("请输入至少 8 × 8 的 RGB uint8 图像")


def _order(points, shape):
    p = np.asarray(points, dtype=np.float32)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("需要四个有限的原图像素坐标")
    if np.any(p < 0) or np.any(p > np.array(shape[:2][::-1]) - 1):
        raise ValueError("四角必须位于原图范围内")
    # Start from a deterministic hull, then prefer rightward and downward axes.
    hull = cv2.convexHull(p[np.lexsort((p[:, 1], p[:, 0]))]).reshape(-1, 2)
    edges = np.roll(hull, -1, axis=0) - hull
    if len(hull) != 4 or cv2.contourArea(hull) < 16 or np.min(np.linalg.norm(edges, axis=1)) < 2:
        raise ValueError("四角须围成有效的凸四边形")
    axes = edges - np.roll(edges, 2, axis=0)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    start = np.argmax(axes[:, 0] + np.roll(axes[:, 1], -1))
    return np.roll(hull, -int(start), axis=0)


def _size(width, height, limit):
    scale = min(1.0, limit / max(width, height)) if limit else 1.0
    return max(2, round(width * scale)), max(2, round(height * scale))


def _boundaries(work):
    """Generate page contours from edges, paper brightness and colour contrast."""
    y, _, cb = cv2.split(cv2.cvtColor(work, cv2.COLOR_RGB2YCrCb))
    cb = cv2.GaussianBlur(cb, (9, 9), 2)
    threshold, binary = cv2.threshold(y, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    yield cv2.Canny(y, 16, 46)
    smooth = cv2.GaussianBlur(y, (11, 11), 2)
    yield cv2.Canny(smooth, 6, 19)
    yield cv2.threshold(smooth, threshold + 24, 255, cv2.THRESH_BINARY)[1]
    yield binary
    for t in (threshold - 15, threshold + 15, np.percentile(y[::4, ::4], 57)):
        yield cv2.threshold(y, float(t), 255, cv2.THRESH_BINARY)[1]
    # Paper often separates from a wooden desk or beige wall in Cb even
    # if their brightness is very similar. Probe both sides of neutral 128.
    for t in (118, 124, 127, 128, 129, 130, 132, 136):
        yield cv2.threshold(cb, t, 255, cv2.THRESH_BINARY)[1]


def _quads(work):
    kernel = np.ones((5, 5), np.uint8)
    pixels = work.shape[0] * work.shape[1]
    for binary in _boundaries(work):
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        for contour in cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(contour)
            if not 0.055 * pixels < area < 0.97 * pixels:
                continue
            hull = cv2.convexHull(contour)
            length = cv2.arcLength(hull, True)
            for eps in (0.012, 0.022, 0.035):
                quad = cv2.approxPolyDP(hull, eps * length, True)
                if len(quad) != 4:
                    continue
                size = cv2.contourArea(quad)
                if area > size * 0.60 and 0.075 * pixels < size < 0.97 * pixels:
                    yield quad.reshape(4, 2).astype(np.float32), size / pixels
                break


def _score(work, p, fraction):
    """Require sustained edge support, not just a large rectangular blob."""
    edges = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edges, axis=1)
    if min(lengths) < 0.11 * min(work.shape[:2]) or max(lengths / np.roll(lengths, 2)) > 1.85:
        return 0
    unit = edges / lengths[:, None]
    skew = np.abs(np.sum(unit * np.roll(unit, -1, axis=0), axis=1))
    if skew.max() > 0.68:
        return 0
    normal = np.column_stack((-unit[:, 1], unit[:, 0]))
    steps = np.linspace(0.06, 0.94, 48, dtype=np.float32)
    line = p[:, None, :] + edges[:, None, :] * steps[None, :, None]
    distance = np.clip(min(work.shape[:2]) / 80, 2, 7)
    inner = np.rint(line + normal[:, None] * distance).astype(int)
    outer = np.rint(line - normal[:, None] * distance).astype(int)
    bounds = np.array(work.shape[:2][::-1])
    valid = ((inner >= 0) & (inner < bounds) & (outer >= 0) & (outer < bounds)).all(axis=2)
    inner, outer = np.clip(inner, 0, bounds - 1), np.clip(outer, 0, bounds - 1)
    inside = work[inner[..., 1], inner[..., 0]].astype(np.float32)
    delta = inside - work[outer[..., 1], outer[..., 0]]
    light = delta.mean(axis=2)
    chroma = np.ptp(delta, axis=2)
    boundary = ((np.abs(light) >= 9) | (chroma >= 10)) & valid
    good = np.mean(boundary, axis=1)
    if np.count_nonzero(good > 0.50) < 3 or np.mean(good) < 0.55:
        return 0
    positive = ((light > 8) | (chroma > 12)) & valid
    if positive.mean() < 0.24:
        return 0
    center = np.linalg.norm(p.mean(axis=0) / bounds - 0.5)
    # A vividly coloured panel can have sharper edges than the sheet.
    # Look for a substantial light, nearly neutral region inside the outline.
    transform = cv2.getPerspectiveTransform(p, np.float32([[0, 0], [31, 0], [31, 31], [0, 31]]))
    interior = cv2.warpPerspective(work, transform, (32, 32))[1:-1, 1:-1].astype(np.float32)
    bright = interior.mean(axis=2)
    neutral = (np.ptp(interior, axis=2) < 0.24 * bright + 14) & (bright > 65)
    if neutral.mean() < 0.26:
        return 0
    return 0.43 * good.mean() + 0.15 * positive.mean() + 0.40 * fraction ** 0.5 - 0.12 * center - 0.10 * skew.mean()


def _locate(rgb, bound=900, *, exam_preview=False):
    _check_image(rgb)
    h, w = rgb.shape[:2]
    if min(w, h) < 32:
        return None, False
    size = _size(w, h, bound)
    image = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if size != (w, h) else rgb
    work = cv2.GaussianBlur(image, (5, 5), 1.1)
    candidates = _quads(work)
    if exam_preview:
        # Fast exam previews discard uncertain, near-edge and small quads.
        # Skip scoring only if NO candidate could be kept. If any could pass,
        # rank the entire set in its original order, including rejected quads.
        candidates = list(candidates)
        border = np.asarray(size) - 2
        scale = np.divide((w, h), size)
        for quad, _ in candidates:
            if np.any(quad <= 1) or np.any(quad >= border):
                continue
            pts = np.clip((quad + 0.5) * scale - 0.5, 0, (w - 1, h - 1))
            try:
                ordered = _order(pts, rgb.shape)
            except ValueError:
                continue
            if cv2.contourArea(ordered) >= .50 * h * w:
                break
        else:
            return None, False
    best, score = None, 0.51
    for quad, fraction in candidates:
        value = _score(work, quad, fraction)
        if value > score:
            best, score = quad, value
    if best is None:
        return None, False
    uncertain = score < 0.62
    # Keep a safety margin on weak boundaries, especially when printed ink
    # is close to the paper edge. Never extend beyond the captured pixels.
    if uncertain:
        best = best + 0.08 * (best - best.mean(axis=0))
    points = (best + 0.5) * np.divide((w, h), size) - 0.5
    points = np.clip(points, 0, (w - 1, h - 1))
    near_edge = np.any(best <= 1) or np.any(best >= np.asarray(size) - 2)
    try:
        ordered = _order(points, rgb.shape)
    except ValueError:
        return None, False
    return ordered.tolist(), bool(uncertain or near_edge)


def detect_page(rgb):
    """Suggest TL, TR, BR, BL source coordinates, or None if unsure."""
    return _checked_outline(rgb, *_locate(rgb), retry=True)[0]


def _geometry(rgb, points, max_edge):
    h, w = rgb.shape[:2]
    if points is None:
        size = _size(w, h, max_edge)
        return rgb.copy() if size == (w, h) else cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    src = np.float32(points)
    lengths = np.linalg.norm(np.roll(src, -1, axis=0) - src, axis=1)
    w, h = _size(float(max(lengths[::2])) + 1, float(max(lengths[1::2])) + 1, max_edge)
    dest = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    transform = cv2.getPerspectiveTransform(src, dest)
    return cv2.warpPerspective(rgb, transform, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def _background(page):
    """Estimate the paper field using light, low-chroma samples, excluding ink."""
    h, w = page.shape[:2]
    size = _size(w, h, 640)
    small = cv2.resize(page, size, interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    # Sample illumination statistics on a grid. Keep all pixels for fine ink.
    sample = gray[::3, ::3]
    bright = np.percentile(sample, 82)
    white = np.median(small[::3, ::3][sample >= bright], axis=0)
    gains = np.clip(np.mean(white) / np.maximum(white, 1), 0.78, 1.28).astype(np.float32)
    r, g, b = cv2.split(cv2.multiply(small, tuple(map(float, gains)), dtype=cv2.CV_32F))
    chroma = cv2.max(cv2.max(r, g), b) - cv2.min(cv2.min(r, g), b)
    paper = (gray > max(32, bright * 0.45)) & (chroma < 12 + gray * 0.14)
    # A flat gray bar or a shaded table cell can be as neutral as the paper.
    # Preserve bounded, high-contrast fills rather than whitening their centres.
    outlines = cv2.Canny(gray, 45, 100)
    graphics = np.zeros_like(gray)
    for contour in cv2.findContours(outlines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(contour)
        if not 0.002 * gray.size < area < 0.50 * gray.size:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if area > 0.55 * width * height and gray[y:y + height, x:x + width].mean() < 0.90 * bright:
            cv2.drawContours(graphics, [contour], -1, 255, cv2.FILLED)
    paper &= graphics == 0
    if paper.mean() < 0.05:
        return None
    # A local upper envelope bridges dark strokes. Only trusted paper pixels
    # contribute so dense coloured charts cannot be mistaken for a shadow.
    distance = max(5, (min(size) // 24) | 1)
    small = cv2.copyTo(small, paper.view(np.uint8))
    field = cv2.dilate(small, np.ones((distance, distance), np.uint8))
    missing = cv2.inRange(field, (0, 0, 0), (0, 0, 0)) > 0
    if missing.any():
        _, labels = cv2.distanceTransformWithLabels(missing.astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        # Pixel labels are 1-based in row-major order. Only look up the
        # missing pixels, and avoid constructing two full RGB gather arrays.
        holes = np.flatnonzero(missing)
        valid = np.flatnonzero(~missing)
        flat = field.reshape(-1,3)
        flat[holes] = flat[valid[labels.ravel()[holes]-1]]
    return cv2.GaussianBlur(field, (0, 0), distance / 3)


_RAMP = np.arange(256, dtype=np.float32)
_FLOOR = np.maximum(_RAMP - 2, 42).astype(np.uint8)
_TONE = np.rint(_RAMP * (0.58 + 0.42 * _RAMP / 255)).astype(np.uint8)


def _clean(page, field):
    h, w = page.shape[:2]
    if h * w <= 12_000_000:
        # Use the vectorised saturating division and a 256-entry tone curve.
        bg = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.LUT(bg, _FLOOR, dst=bg)
        cv2.divide(page, bg, dst=bg, scale=255)
        return cv2.LUT(bg, _TONE, dst=bg)
    result = np.empty_like(page)
    return _clean_tiles(page, field)


def _clean_tiles(page, field):
    # Map each (input, background) channel pair to the same single-rounded
    # float result as the original full-resolution path. No intermediate
    # quantization. The 256 x 256 lookup uses 64 KiB.
    ratio = np.minimum(_RAMP / _FLOOR[:, None], 1)
    table = np.rint((ratio * (0.58 + 0.42 * ratio)) * 255).astype(np.uint8)
    h, w = page.shape[:2]
    result = np.empty_like(page)
    x = (np.arange(w, dtype=np.float32) + 0.5) * (field.shape[1] / w) - 0.5
    # Limit both dimensions. A full row of a panorama can exceed remap's
    # signed 16-bit width limit after interleaving three channels.
    for start in range(0, h, 128):
        stop = min(start + 128, h)
        y = (np.arange(start, stop, dtype=np.float32) + 0.5) * (field.shape[0] / h) - 0.5
        for left in range(0, w, 4096):
            roi = np.s_[start:stop, left:left + 4096]
            xx, yy = np.meshgrid(x[roi[1]], y)
            bg = cv2.remap(field, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            coords = cv2.merge((page[roi].reshape(len(y), -1), bg.reshape(len(y), -1))).astype(np.int16)
            cv2.remap(table, coords, None, cv2.INTER_NEAREST, dst=result[roi].reshape(len(y), -1))
    return result


def _curve(x, y):
    return np.rint(np.interp(np.arange(256), x, y)).astype(np.uint8)


# Stroke centres, half-tones and paper have different slopes. Keep an
# anti-aliased transition rather than turning the page into a binary image.
_COLOR = _curve([0, 55, 118, 173, 207, 233, 246, 255], [0, 29, 81, 141, 198, 239, 252, 255])
_PRINT = _curve([0, 55, 118, 173, 203, 222, 243, 255], [0, 24, 67, 134, 198, 238, 254, 255])


_LIFT = _curve([0, 141, 181, 216, 239, 252, 255], [0, 0, 47, 24, 8, 1, 0])
_MID = _curve([0, 142, 179, 255], [0, 0, 255, 255])
_NEUTRAL = _curve([0, 19, 40, 255], [255, 255, 0, 0])


def _balance_paper(rgb):
    """Recover weak paper shadows without changing already-dark or coloured ink."""
    h, w = rgb.shape[:2]
    if min(h, w) < 320 or h * w > 12_000_000:
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    s = min(1.0, 660 / max(h, w))
    tiny = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    # Cap the influence of ink on a small-scale estimate of paper brightness.
    # Only correct mid-light fields, not deep shadow or already-white paper.
    white = cv2.dilate(tiny, np.ones((5, 5), np.uint8))
    field = cv2.blur(cv2.max(tiny, cv2.subtract(white, 21)), (5, 5))
    lift = cv2.resize(cv2.LUT(field, _LIFT), (w, h))
    # Uniformly lift the RGB channels, tapering off around dark / saturated marks.
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    cv2.multiply(lift, cv2.LUT(smooth, _MID, dst=smooth), scale=1 / 255, dst=lift)
    del smooth
    r, g, b = cv2.split(rgb)
    span = cv2.subtract(cv2.max(r, cv2.max(g, b)), cv2.min(r, cv2.min(g, b)))
    del r, g, b
    cv2.multiply(lift, cv2.LUT(span, _NEUTRAL, dst=span), scale=1 / 255, dst=lift)
    del span
    # Protect thin low-contrast marks, including diagonal pencil and formula strokes.
    detail = cv2.blur(gray, (19, 19))
    cv2.subtract(detail, gray, dst=detail)
    cv2.GaussianBlur(detail, (3, 3), 0, dst=detail)
    cv2.multiply(detail, 2.10, dst=detail)
    cv2.subtract(lift, detail, dst=lift)
    cv2.subtract(lift, cv2.compare(gray, 145, cv2.CMP_LT, dst=detail), dst=lift)
    out = cv2.cvtColor(lift, cv2.COLOR_GRAY2RGB)
    return cv2.add(rgb, out, dst=out)


_PAPER_LIGHT = _curve([0, 145, 172, 221, 255], [0, 0, 190, 255, 255])
_PAPER_CAST = _curve([0, 10, 28, 125, 185, 255], [0, 0, 250, 250, 0, 0])


def _warm_haze(rgb):
    """Suppress widespread yellow mottling on bright worksheets at export size."""
    h, w = rgb.shape[:2]
    if min(h, w) < 320 or h*w > 12_000_000:
        return rgb
    scale = min(1., 400 / max(h, w))
    small = cv2.resize(rgb, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    r, g, b = cv2.split(small.astype(np.int16))
    warm = (r >= g-1) & (g-b >= 6) & (r-b >= 16) & (r >= 200) & (g >= 170)
    if warm.mean() < .035:
        return rgb

    def density(binary):
        return cv2.blur(binary.astype(np.float32), (23, 23))

    # Require repeated white-paper witnesses, including near the centre.
    # This keeps wood grain, warm page borders and solid fills out of scope.
    vivid = (b > r+18) | (b > g+9) | ((r > g+12) & (g < b+4))
    bright = density(r >= 247)
    area = (density(warm) > .06) & (bright > .10) & (density(r < 120) < .18) & (density(vivid) < .05)
    y, x = max(1, len(r)//8), max(1, r.shape[1]//8)
    if (warm & area & (bright > .21))[y:-y, x:-x].mean() < .048:
        return rgb
    noise = cv2.absdiff(small, cv2.blur(small, (3, 3)))[:, :, 2]
    area &= density(noise > 5) > .12
    if not area.any():
        return rgb
    weight = cv2.resize(cv2.blur(np.uint8(area)*255, (13, 13)), (w, h))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    r, g, b = cv2.split(rgb)
    cast = cv2.subtract(r, b)
    for channel, curve in ((gray, _PAPER_LIGHT), (cast, _PAPER_CAST)):
        cv2.multiply(weight, cv2.LUT(channel, curve), scale=1/255, dst=weight)
    # Retain the neutral pencil layer, cool colours, dark strokes with their
    # immediate anti-aliasing, and regularly coloured lines or highlighters.
    keep = cv2.dilate(cv2.inRange(gray, 0, 99), None)
    keep |= cv2.compare(cv2.subtract(g, r), 9, cv2.CMP_GT)
    keep |= cv2.compare(cv2.subtract(g, b), 5, cv2.CMP_LT)
    for shape in ((1, 13), (13, 1)):
        kernel = np.ones(shape, np.uint8)
        span = cv2.morphologyEx(cast, cv2.MORPH_GRADIENT, kernel)
        flat = cv2.inRange(span, 0, 5) & cv2.inRange(cast, 11, 255)
        keep |= cv2.dilate(flat, kernel)
    weight[keep != 0] = 0
    # Use the least attenuated channel as a local estimate of paper light.
    target = cv2.addWeighted(r, 1., cast, .68, 0)
    return cv2.merge([cv2.add(c, cv2.multiply(cv2.subtract(target, c), weight, scale=1/255))
                      for c in (r, g, b)])


def finish_paper(rgb, exam=False, *, preview=False):
    """Improve type contrast on a white document, with bounded edge boost."""
    h, w = rgb.shape[:2]
    if min(h, w) < 96:
        return rgb
    thumb = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_NEAREST)
    if cv2.countNonZero(cv2.inRange(thumb, (206, 206, 206), (255, 255, 255))) < thumb.size // 8:
        return rgb
    # Avoid changing flat fields, solid diagrams and pages without text.
    # Require several separate runs on a row, at multiple heights.
    dark = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY) < 200
    runs = np.count_nonzero(dark[:, 1:] & ~dark[:, :-1], axis=1)
    if np.count_nonzero(runs >= 4) < 4:
        return rgb
    if not (exam or preview):
        rgb = _balance_paper(rgb)
    # Keep a small, bounded edge boost on optically soft scans.
    toned = cv2.LUT(rgb, _PRINT if exam else _COLOR)
    if rgb.shape[0] * rgb.shape[1] <= 12_000_000:
        low = cv2.GaussianBlur(toned, (3, 3), 0.84)
        cv2.addWeighted(toned, 1.32, low, -0.32, 0, dst=toned)
    return _warm_haze(toned) if exam and not preview else toned


def _ink(page, binary):
    # Give light blue and red annotations more contrast than luma alone.
    gray = cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)
    r, g, b = cv2.split(page)
    gray = cv2.addWeighted(gray, 0.74, cv2.min(cv2.min(r, g), b), 0.26, 0)
    if binary:
        size = max(7, min(81, (min(gray.shape) // 18) | 1))
        mean = cv2.boxFilter(gray, -1, (size, size))
        threshold = np.clip(mean.astype(np.int16) - 18, 132, 231)
        gray = np.where(gray < threshold, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _fills_frame(rgb):
    """Only speculate on close-up, mostly paper-coloured page boundaries."""
    small=cv2.resize(rgb,(64,64),interpolation=cv2.INTER_NEAREST)
    gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
    # A phone shadow often covers one side. Opposing sides, or two
    # adjacent edges, are enough to start, but never to decide the crop.
    return sum(cv2.countNonZero(cv2.compare(border,110,cv2.CMP_GT))>=80
               for border in (gray[:2],gray[-2:],gray[:,:2],gray[:,-2:]))>=2


def _edge_support(tiny, p):
    """Measure how far the same paper colour continues across each proposed cut."""
    h, w = tiny.shape[:2]
    # Look across each candidate edge. A long, nearly identical strip of
    # paper on both sides gives no support for a crop through that edge.
    edges = np.roll(p, -1, axis=0) - p
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    normals /= np.maximum(1, np.linalg.norm(normals, axis=1, keepdims=True))
    line = p[:, None] + np.linspace(.1, .9, 64)[:, None] * edges[:, None]
    offset = (min(h, w) / 50) * normals[:, None]
    a, b = np.rint([line - offset, line + offset]).astype(int)
    valid = ((a >= 0) & (b >= 0) & (a < [w, h]) & (b < [w, h])).all(axis=2)
    a[~valid] = b[~valid] = 0
    smooth = cv2.GaussianBlur(tiny, (7, 7), 1.65)
    outside = smooth[a[..., 1], a[..., 0]]
    delta = outside.astype(np.float32) - smooth[b[..., 1], b[..., 0]]
    same = (outside.mean(axis=2) > 80) & (np.abs(delta.mean(axis=2)) < 13) & (np.ptp(delta, axis=2) < 14)
    # A shaded gutter may be much darker than the sheet. Look for sparse
    # dark strokes continuing on both sides, ignoring densely textured desks.
    shaded = valid & (outside.mean(axis=2) > 95) & (np.ptp(delta, axis=2) < 30) & (delta.mean(axis=2) < -25)
    sides = shaded.mean(axis=1) > .5
    crossing = None
    if sides.any():
        gray = cv2.cvtColor(tiny, cv2.COLOR_RGB2GRAY)
        ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8))
        ink = cv2.dilate(ink, np.ones((3, 3), np.uint8))
        offset = normals[:, None] * 3
        pair = np.rint([line - offset, line + offset]).astype(int)
        x, y = np.clip(pair, 0, [w - 1, h - 1]).transpose(3, 0, 1, 2)
        counts = np.count_nonzero(valid & (ink[y, x].min(axis=0) > 14), axis=1)
        evidence = np.where(sides & (counts >= 2) & (counts <= 8), counts, 0)
        if evidence.any():
            crossing = int(evidence.argmax())
    return np.mean(valid & same, axis=1), crossing


def _follow_paper(points, shape, side):
    """Continue the adjacent lines if only one side runs through paper near the frame."""
    p = np.roll(np.float32(points), -side, axis=0)
    limits = np.float32(shape[:2][::-1]) - 1
    axis = (side + 1) % 2
    target = limits[axis] if side in (1, 2) else 0
    gap = target - p[:2, axis]
    direction = p[:2] - p[3:1:-1]
    if (np.abs(gap).max() > .10 * limits[axis] or np.any(gap * direction[:, axis] < 0)
            or np.abs(direction[:, axis]).min() < .5 * limits[axis]):
        return None
    # Intersect with the last captured row/column. Never extrapolate pixels.
    available = np.where(direction > 0, limits, 0) - p[:2]
    steps = np.divide(available, direction, out=np.full_like(direction, np.inf), where=direction != 0)
    p[:2] += direction * steps.min(axis=1, keepdims=True)
    p = np.clip(p, 0, limits)
    if not cv2.isContourConvex(p):
        return None
    return np.roll(p, side, axis=0).tolist()


def _paper_outline(tiny, points, shape, *, alternate=False):
    h, w = tiny.shape[:2]
    scale = np.float32([w / shape[1], h / shape[0]])
    p = np.rint(np.float32(points) * scale)
    low, high = p.min(axis=0) <= 2, p.max(axis=0) >= [w - 3, h - 3]
    # A replacement crop pinned to opposite frame edges cannot establish
    # the extent of a newly discovered page.
    if low.sum() + high.sum() >= 3 or (alternate and (low & high).any()):
        return None
    coverage, crossing = _edge_support(tiny, p)
    if np.count_nonzero(coverage >= .20) >= 2:
        return None
    if coverage.max() >= .55:
        points = _follow_paper(points, shape, int(coverage.argmax()))
    elif crossing is not None:
        points = _follow_paper(points, shape, crossing) or points
    if points is None or _outside_text(tiny, np.float32(points) * scale):
        return None
    return points


def _checked_outline(rgb, points, uncertain, *, retry):
    """If a crop cuts content, try a larger enclosing sheet at lower resolution."""
    if points is None:
        return None, False
    if not retry:
        return (None, False) if _outside_text(rgb, points) else (points, uncertain)
    h, w = rgb.shape[:2]
    size = _size(w, h, 544)
    tiny = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if size != (w, h) else rgb
    kept = _paper_outline(tiny, points, rgb.shape)
    if kept is not None:
        return kept, uncertain or kept is not points
    if max(w, h) > 352:
        other, weak = _locate(rgb, 352)
        if other is not None:
            outer, inner = np.float32(other), np.float32(points)
            area = cv2.contourArea(inner)
            if (cv2.contourArea(outer) > 1.05 * area
                    and cv2.intersectConvexConvex(inner, outer)[0] >= .985 * area):
                kept = _paper_outline(tiny, other, rgb.shape, alternate=True)
                if kept is not None:
                    return kept, weak or kept is not other
    return None, False


def _outside_text(rgb, points):
    """Reject interior table borders when several lines continue outside them."""
    h,w=rgb.shape[:2]
    width,height=_size(w,h,544)
    if min(width,height)<64:
        return False
    tiny=cv2.resize(rgb,(width,height),interpolation=cv2.INTER_AREA) if (width,height)!=(w,h) else rgb
    gray=cv2.cvtColor(tiny,cv2.COLOR_RGB2GRAY)
    outside=np.full_like(gray,255)
    polygon=np.rint(np.asarray(points)*[width/w,height/h]).astype(np.int32)
    cv2.fillConvexPoly(outside,polygon,0)
    outside=cv2.erode(outside,np.ones((11,11),np.uint8))
    if cv2.countNonZero(outside)<.02*gray.size:
        return False
    paper=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    ink=cv2.compare(cv2.subtract(paper,gray),36,cv2.CMP_GT)
    ink=cv2.bitwise_and(ink,cv2.compare(paper,145,cv2.CMP_GE))
    ink=cv2.bitwise_and(ink,outside)
    # Discard long solid sheet borders. Count rows containing multiple
    # separated strokes, so an isolated margin mark cannot veto a crop.
    count=np.count_nonzero(ink,axis=1)
    runs=np.count_nonzero((ink[:,1:]>0)&(ink[:,:-1]==0),axis=1)
    rows=np.flatnonzero((count>.035*width)&(runs>=6))
    return len(rows)>=6 and rows[-1]-rows[0]>.035*height


def scan_page(rgb, *, mode="color", crop="auto", corners=None, max_edge=2400, preview=False, fingers=None):
    """Rectify and clean a page. Return RGB uint8 pixels and JSON-safe diagnostics."""
    _check_image(rgb)
    if mode not in MODES:
        raise ValueError("未知扫描模式")
    detail = mode == "exam_detail"
    guarded = detail or mode == "exam_guard"
    if detail:
        # Use the export path even in interactive previews. Keeping the same
        # geometry and resolution matters more here than speculative decoding.
        preview = False
    lite = mode in FAST_MODES or detail
    exam = mode in EXAM_MODES
    fast = lite and preview
    if crop not in ("auto", "none"):
        raise ValueError("裁切模式应为 auto 或 none")
    if not isinstance(max_edge, (int, np.integer)) or (max_edge != 0 and max_edge < 32):
        raise ValueError("最长边应为 0（不限）或至少 32 像素的整数")
    warnings = []
    if corners is not None:
        points = _order(corners, rgb.shape).tolist()
        crop = "manual"
    elif crop == "none":
        points = None
    else:
        uncut = None
        bound = 352 if fast else (600 if preview else 900)
        overlap = False
        if fast and mode in STUDENT_MODES and min(rgb.shape[:2])>=320 and _fills_frame(rgb):
            if __package__:
                from .ink_runtime import use_cpu
            else:
                from ink_runtime import use_cpu
            overlap = use_cpu()
        if overlap:
            # Edge detection reads the original pixels in parallel. Discard
            # the provisional result when a usable quadrilateral is found.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix="exam-edges") as pool:
                edges=pool.submit(_locate,rgb,bound,exam_preview=True)
                uncut=scan_page(rgb,mode=mode,crop="none",max_edge=max_edge,preview=True,fingers=fingers)
                points,uncertain=edges.result()
        else:
            points, uncertain = _locate(rgb, bound, exam_preview=fast)
        if points is None and fingers and mode in ("color", "gray", "bw"):
            # A hand can break the outer contour. Try a coarser scale, but
            # never select an inner diagram merely because it is rectangular.
            candidate, weak = _locate(rgb, 352)
            if candidate is not None and not weak and not _outside_text(rgb, candidate):
                _, check = _remove_fingers(_geometry(rgb, candidate, 1000))
                if check["applied"]:
                    points, uncertain = candidate, False
        # Interior diagrams and answer tables are often stronger quads than
        # the outer paper. Favour the whole page for unattended processing.
        if points is not None and (mode=="book" or exam) and (
                uncertain or cv2.contourArea(np.float32(points)) < .50 * rgb.shape[0] * rgb.shape[1]):
            points = None
            uncertain = False
        if points is not None:
            points, uncertain = _checked_outline(rgb, points, uncertain, retry=not (exam or mode == "book"))
            if points is None:
                warnings.append("自动四角可能切到页边内容，已保留全图。请检查四角。")
        if uncertain:
            warnings.append("边界不清或靠近画面边缘，请检查四角和页边文字。")
        if points is None:
            if uncut is not None:
                if warnings:
                    uncut[1]["warnings"][:0] = warnings
                return uncut
            crop = "none"
            if mode != "book" and not exam and not warnings:
                warnings.append("未找到可靠的纸张四角，已保留全图，可手动指定四角。")
    # A small practice PDF should not force recognition to work on tiny
    # strokes. Keep enough source detail, then shrink the cleaned result.
    working_edge = int(max_edge)
    if exam and not preview and 0 < working_edge < 2048:
        working_edge = 2048
    result = rgb if fast and points is None and (not working_edge or max(rgb.shape) <= working_edge) else _geometry(rgb, points, working_edge)
    extra = {}
    # Keep handwriting decisions and book geometry independent of cleanup.
    reference = patch = None
    if mode in FINGER_MODES and (mode == "book" if fingers is None else fingers):
        cleaned, details = _remove_fingers(result)
        if details["applied"]:
            if exam:
                patch = cv2.bitwise_not(cv2.inRange(cv2.absdiff(result,cleaned), (0,0,0), (0,0,0)))
            else:
                reference, result = result, cleaned
        extra["fingers"] = details
        warnings.extend(details["warnings"])
    if mode == "book":
        if __package__:
            from .book_flatten import flatten_pair
        else:
            from book_flatten import flatten_pair
        result, stats, reference = flatten_pair(result, preview=preview, reference=reference)
        warnings.extend(stats["warnings"])
        extra["flatten"] = stats
    sample = cv2.resize(result,(320,240)) if fast else result
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    if cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_32F))[1][0, 0] ** 2 < 18:
        warnings.append("画面纹理少或对焦不清，请放大检查笔迹。")
    inverted = mode == "board" and float(np.median(gray[::4, ::4])) < 115
    if inverted:
        result = cv2.cvtColor(255 - gray, cv2.COLOR_GRAY2RGB)
    if mode != "original":
        if not fast:
            field = _background(reference if reference is not None else result)
            if field is None:
                warnings.append("浅色背景不足，已跳过阴影校正。")
            else:
                result = _clean(result, field)
        if mode in ("gray", "bw"):
            result = _ink(result, mode == "bw")
        elif exam:
            if __package__:
                from .handwriting import erase_handwriting
            else:
                from handwriting import erase_handwriting
            source = result
            # The CPU model and the guard use the same corrected paper. Share
            # it only inside this preview, not across documents or threads.
            paper = None
            if preview and guarded:
                if __package__:
                    from .ink_runtime import use_cpu, ink_cpu
                else:
                    from ink_runtime import use_cpu, ink_cpu
                if use_cpu() and min(source.shape[:2]) >= 96:
                    paper = ink_cpu._paper(source)
            evidence = {} if detail else None
            result, stats = erase_handwriting(source, preview=preview, lite=lite,
                                              accelerated=mode=="exam_accel", paper=paper,
                                              **({"evidence": evidence} if detail else {}))
            if guarded and stats["applied"]:
                if __package__:
                    from .ink_review import protect_print, restore_red_type
                else:
                    from ink_review import protect_print, restore_red_type
                result, protected = protect_print(source if paper is None else paper, result,
                                                  preview=preview and paper is None)
                stats["protected_pixels"] = protected
                if protected:
                    warnings.append("已保护疑似印刷笔画，请检查是否留有手写。")
            if stats.get("applied") and (not fast or paper is not None):
                if __package__:
                    from .scan_finish import refine_ink
                else:
                    from scan_finish import refine_ink
                # Always work on the exact corrected page used for inference.
                original = source if paper is None else paper
                result, recovered, cleared = refine_ink(
                    original, result, preview=preview,
                    check_answers=guarded and stats.get("device")=="cpu",
                )
                if preview and guarded:
                    if __package__:
                        from .ink_fractions import repeated_print
                    else:
                        from ink_fractions import repeated_print
                    result, extra_print = repeated_print(original, result)
                    recovered += extra_print
                stats.update(recovered_ink_pixels=recovered, cleared_fringe_pixels=cleared)
            if patch is not None:
                # Applying the segmented patch last keeps every other pixel
                # identical to an exam scan with finger removal disabled.
                if fast:
                    if __package__:
                        from .ink_cpu import _paper
                    else:
                        from ink_cpu import _paper
                    cleaned = _paper(cleaned)
                elif field is not None:
                    cleaned = _clean(cleaned, field)
                cv2.copyTo(cleaned, patch, result)
            extra["handwriting"] = stats
        if mode in ("book", "color", "gray") or (exam and extra["handwriting"].get("applied")):
            result = finish_paper(result, exam=exam, preview=preview)
        if exam:
            if detail and stats["applied"]:
                if __package__:
                    from .ink_quality import refine
                else:
                    from ink_quality import refine
                refine(source, result, evidence.get("prob"), stats, evidence.get("views"))
            if guarded and stats["applied"]:
                stats["red_type_pixels"] = restore_red_type(source, result, patch)
            warnings.extend(stats["warnings"])
    if working_edge != max_edge and max(result.shape[:2]) > max_edge:
        result = _geometry(result, None, int(max_edge))
    return result, {
        **extra,
        "mode": mode, "crop": crop, "corners": points, "warnings": warnings,
        "input_size_wh": list(rgb.shape[:2][::-1]), "output_size_wh": list(result.shape[:2][::-1]),
        "inverted": inverted,
    }


def _remove_fingers(result):
    if __package__:
        from .finger_cleanup import remove_fingers
    else:
        from finger_cleanup import remove_fingers
    return remove_fingers(result)
