"""Fast, advisory quality checks for a photographed sheet, using only CPU arrays."""
import cv2
import numpy as np


def _edge_detail(gray):
    # Focus on the document rather than a sharp tabletop / phone border.
    h, w = gray.shape
    core = gray[h//12:h-h//12, w//12:w-w//12]
    gx, gy = cv2.spatialGradient(core)
    gradient = cv2.add(cv2.convertScaleAbs(gx, alpha=.25), cv2.convertScaleAbs(gy, alpha=.25))
    edges = cv2.compare(gradient, 14, cv2.CMP_GT)
    density = cv2.countNonZero(edges) / core.size
    if not density:
        return 0., 0.
    # Sharp edges have strong second derivatives relative to their contrast.
    # Do not score the empty areas between questions as out-of-focus text.
    lap = cv2.convertScaleAbs(cv2.Laplacian(core, cv2.CV_16S))
    high = cv2.sumElems(cv2.bitwise_and(lap, edges))[0]
    total = cv2.sumElems(cv2.bitwise_and(gradient, edges))[0]
    return high / total, density


def _cut_sides(gray):
    # Evaluate short neighbourhoods instead of adding up all the texture on an
    # edge. Wood grain and binding threads often outnumber the actual letters.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
    found = []
    for name, image in (("上", gray), ("下", gray[::-1]), ("左", gray.T), ("右", gray.T[::-1])):
        n = image.shape[1]
        pad = max(1, n//45)
        strip = np.ascontiguousarray(image[:16, pad:-pad])
        paper = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, kernel)
        ink = (cv2.subtract(paper, strip) >= 30) & (paper >= 102)
        # Require a stroke at the outermost pixel that continues inwards.
        reach = cv2.dilate(ink[2:5].any(0).astype(np.uint8)[None], np.ones((1, 3), np.uint8))[0]
        touches = ink[0] & (reach != 0)
        if not 3 <= np.count_nonzero(touches) <= .30*n:
            continue
        starts = touches.copy()
        starts[1:] &= ~touches[:-1]
        flat = cv2.absdiff(strip, cv2.blur(paper, (23, 11))) < 10
        # Text should have a fairly smooth paper background and more ink
        # further in. For lighter marks require several separate fine strokes.
        features = np.vstack((touches, starts, touches & (strip[0] < 85),
                              flat.mean(0), ink[6:].mean(0))).astype(np.float32)
        width = 40
        count, runs, dark, clean, inner = cv2.boxFilter(
            features, -1, (width, 1), normalize=False, borderType=cv2.BORDER_CONSTANT)
        likely = (count >= 3) & (runs >= 2) & (clean > .59*width) & (inner > .015*width)
        likely &= (dark > 0) | ((count <= 3.5*runs) & (runs >= 3) & (runs <= 7))
        if not likely.any():
            continue
        # Prefer separate strokes to a wider blob, e.g. a decorative border.
        center = int(np.argmax(likely * runs * clean)) + pad
        block = max(width, n//6)
        start = max(0, min(n - block, center - block//2))
        a, b = start / n, (start + block) / n
        box = {"上": [a, 0., b, .045], "下": [a, .955, b, 1.],
               "左": [0., a, .045, b], "右": [.955, a, 1., b]}[name]
        found.append(dict(code="cropped", side=name, box=box, message=f"{name}边有笔画，请检查是否截字"))
    return found


def _hotspots(small, light):
    # A local, clipped patch with a substantially dimmer surrounding sheet.
    # A uniform white page or white margin isn't enough to infer reflection.
    if light > 241:
        return []
    h, w = small.shape
    hot = cv2.compare(small, 250, cv2.CMP_GE)
    if cv2.countNonZero(hot) < .005*small.size:
        return []
    hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hot)
    # Leave room for the smoothly fading halo around a specular highlight.
    pad = max(6, min(w, h)//7)
    found = []
    for i in range(1, count):
        x, y, bw, bh, area = map(int, stats[i])
        if not .005*small.size <= area <= .18*small.size:
            continue
        if min(bw, bh) < .25*max(bw, bh) or area < .3*bw*bh:
            continue
        if x <= 1 or y <= 1 or x+bw >= w-1 or y+bh >= h-1:
            continue
        rect = np.s_[max(0,y-pad):y+bh+pad, max(0,x-pad):x+bw+pad]
        shell = small[rect][labels[rect] != i]
        if shell.size and np.percentile(shell, 70) <= 237:
            found.append((area, [x/w, y/h, (x+bw)/w, (y+bh)/h]))
    return [dict(code="glare", box=box, message="局部过亮，请换角度避反光")
            for _, box in sorted(found, reverse=True)[:3]]


def inspect_quality(rgb):
    """Return JSON-safe hints, never crop or modify the input or veto a photo.

    rgb is an H×W×3 uint8 rotated camera image, before paper whitening.
    Metrics are measured on a bounded thumbnail, not probabilities. Missing
    warnings cannot rule out glare or text already outside the field of view.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0):
        raise ValueError("拍摄检测需要非空 RGB 照片")
    h, w = rgb.shape[:2]
    if max(h, w) > 672:
        scale = 672 / max(h, w)
        # Bound work for large raw photos. The UI passes the existing preview.
        rgb = cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))),
                         interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    small = cv2.resize(gray, (max(1,w//3), max(1,h//3)), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([small], [0], None, [256], [0,256]).ravel().cumsum()
    low, light = map(int, np.searchsorted(hist, [small.size*.05, small.size*.8]))
    usable = min(h, w) >= 64
    sharp, density = _edge_detail(gray) if usable else (0., 0.)
    clipped = _cut_sides(gray) if usable else []
    sides = [region["side"] for region in clipped]
    glare = _hotspots(small, light) if usable else []
    detail = usable and (density >= .002 or light-low > 25)
    hints = []
    if light < 96:
        hints.append(("dark", "画面偏暗，请补光"))
    if detail and sharp < .35 and (density >= .0002 or light >= 96):
        hints.append(("blur", "可能模糊，请稳住并对焦"))
    if glare:
        hints.append(("glare", "局部过亮，请换角度避反光"))
    if sides:
        hints.append(("cropped", f"{'、'.join(sides)}边有笔画，请检查是否截字"))
    return dict(codes=[code for code, _ in hints], warnings=[tip for _, tip in hints],
                sharpness=round(sharp, 3), edge_density=round(density, 5),
                locations=clipped + glare, light=light, cut_sides=sides, detail="normal" if detail else "low")
