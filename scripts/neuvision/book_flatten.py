"""Flatten horizontal printed text by estimating a smooth vertical page warp."""
import cv2
import numpy as np


def _check_rgb(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2):
        raise ValueError("书页需要 RGB uint8 图像")


def _gray(rgb, edge):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if max(h, w) > edge:
        scale = edge / max(h, w)
        gray = cv2.resize(gray, (max(2, round(w * scale)), max(2, round(h * scale))),
                          interpolation=cv2.INTER_AREA)
    return gray


def _fine_crease(gray, xs):
    """Look for a faint wandering binding between two bright pages on a desk."""
    h, w = gray.shape
    # A narrow centre rule alone is ambiguous. Require the top and bottom
    # book edges to be in the shot and a clear valley in many horizontal bands.
    r = max(3, round(w * 0.005))
    band = cv2.resize(gray, (w, 28), interpolation=cv2.INTER_AREA).astype(np.float32)
    core = band[3:-3]
    center = np.median(core, axis=0)
    limits = np.maximum(band[0], band[-1])
    backdrop = cv2.blur((center - limits)[None, :], (6 * r + 1, 1))[0]
    if np.max(backdrop[xs]) < 28:
        return None
    depths = np.minimum(np.roll(core, r, axis=1), np.roll(core, -r, axis=1)) - core
    near = np.arange(-r - 1, r + 2)
    offsets = xs[:, None] + near[None, :]
    values = depths[:, offsets]
    peaks = np.argmax(values, axis=2)
    locations = xs + near[peaks]
    best = np.max(values, axis=2)
    scores = np.mean((best > 5) & (best < 76), axis=0)
    for j in np.argsort(-scores)[:12]:
        if scores[j] < 0.62:
            break
        if backdrop[xs[j]] < 28 or min(center[xs[j] - r*2], center[xs[j] + r*2]) < 145:
            continue
        good = best[:, j] > 5
        strength = best[good, j]
        if np.quantile(strength, 0.86) - np.quantile(strength, 0.14) < 9:
            continue
        positions = locations[good, j]
        y = np.linspace(-0.5, 0.5, len(core))[good]
        drift, mid = np.polyfit(y, positions, 1)
        error = np.abs(positions - (drift * y + mid))
        if not 1.1 < abs(drift) < 0.022 * w or np.quantile(error, 0.85) > 1.8:
            continue
        col = int(round(mid))
        # Stay clear of actual writing near the proposed straight cut.
        if np.mean(core[:, col - r:col + r + 1] < center[col] - 42) < 0.10:
            return col
    return None


def detect_spine(rgb):
    """Return a normalized x only for a nearly upright, shaded double-page gutter."""
    _check_rgb(rgb)
    if rgb.shape[1] <= rgb.shape[0]:
        return None
    gray = _gray(rgb, 900)
    h, w = gray.shape
    if min(h, w) < 120 or not 1.04 <= w / h <= 2.25:
        return None
    # Reject isolated dark letters with a vertical closing. Look for a stable
    # trough with diffuse shoulders, not a printed table rule or a white gap.
    smooth = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((max(9, h // 24), 1), np.uint8))
    smooth = cv2.GaussianBlur(smooth, (5, 5), 1.1).astype(np.float32)
    strip = smooth[h // 9:-h // 9]
    x = np.arange(round(0.36 * w), round(0.64 * w))
    far, near = round(w * 0.055), max(3, round(w * 0.010))
    left, right = strip[:, x - far], strip[:, x + far]
    drop = np.minimum(left, right) - strip[:, x]
    shoulder = (left + right - strip[:, x - near] - strip[:, x + near]) * 0.5
    signal = np.quantile(drop, 0.28, axis=0)
    best = int(np.argmax(signal))
    col = int(x[best])
    if (signal[best] < 19 or np.median(shoulder[:, best]) < 6 or
            np.mean(strip[:, col] < 0.88 * np.minimum(left[:, best], right[:, best])) < 0.68):
        col = _fine_crease(gray, x)
        if col is None:
            return None
    # Exclude a column of repeated strokes in a sideways photograph.
    radius = max(4, round(w * 0.013))
    gutter = gray[round(h * 0.15):round(h * 0.85), col - radius:col + radius]
    if np.percentile(cv2.absdiff(gutter[1:], gutter[:-1]), 90) > 8:
        return None
    # A dark stripe alone is not enough; both sides should contain ink.
    ink = cv2.subtract(cv2.blur(gray, (19, 19)), gray) > 22
    for side in (ink[:, w // 12:col - far], ink[:, col + far:-w // 12]):
        if not 0.005 < side.mean() < 0.29 or np.mean(side.mean(axis=1) > 0.01) < 0.18:
            return None
    return float(col / (w - 1))


def _characters(gray):
    """Estimate the dominant glyph height and suppress pictures and long rules."""
    h, w = gray.shape
    local = max(15, min(h, w) // 27) | 1
    gray = cv2.GaussianBlur(gray, (3, 3), 0.55)
    bg = cv2.boxFilter(gray, -1, (local, local))
    ink = (cv2.subtract(bg, gray) > 15).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    widths, heights, areas = stats[:, 2:].T
    glyph = ((heights >= 3) & (heights < h * 0.07) & (widths < w * 0.085)
             & (areas >= 5) & (widths < 4.5 * heights) & (heights < 9 * widths))
    glyph[0] = False
    if glyph.sum() < 36:
        return None, 0
    size = max(5.0, float(np.percentile(heights[glyph], 73)))
    glyph &= (heights < size * 2.25) & (heights >= size * 0.28)
    return glyph.astype(np.uint8)[labels], size


def _tracks(ink, size):
    """Follow local peaks in the row projection across overlapping strips."""
    h, w = ink.shape
    step = max(4, round(size * 0.8))
    width = max(9, round(size * 1.9)) | 1
    xs = np.arange(step // 2, w, step)
    density = cv2.boxFilter(ink, cv2.CV_32F, (width, 1))[:, xs]
    density = cv2.GaussianBlur(density, (1, 0), sigmaX=0, sigmaY=size * 0.23)
    peaks = cv2.dilate(density, np.ones((max(5, round(size)) | 1, 1), np.uint8))
    points = (density >= peaks) & (density > 0.053)
    traces, active = [], []
    for j, x in enumerate(xs):
        ys = np.flatnonzero(points[:, j])
        active = [t for t in active if x - t[-1][0] <= 4 * step]
        linked = set()
        if len(ys) and active:
            last = np.array([t[-1] for t in active])
            prev = np.array([t[-min(4, len(t))] for t in active])
            slope = np.clip((last[:, 1] - prev[:, 1]) / np.maximum(last[:, 0] - prev[:, 0], 1), -0.36, 0.36)
            gap = x - last[:, 0]
            expected = last[:, 1] + slope * gap
            cost = np.abs(expected[:, None] - ys) + 0.08 * (gap[:, None] - step)
            nearest = cost.argmin(axis=0)
            for i, k in enumerate(cost.argmin(axis=1)):
                if nearest[k] == i and cost[i, k] < 0.55 * size:
                    active[i].append((x, ys[k]))
                    linked.add(k)
        for k, y in enumerate(ys):
            if k not in linked:
                trace = [(x, y)]
                active.append(trace)
                traces.append(trace)
    for trace in traces:
        span = trace[-1][0] - trace[0][0]
        if span >= 0.28 * w and len(trace) >= max(8, 0.56 * span / step):
            yield np.asarray(trace, dtype=np.float64)


def _curves(ink, size, grid):
    """Robust local polynomial fits smooth out ascenders and punctuation."""
    h, w = ink.shape
    rows = []
    for trace in _tracks(ink, size):
        x, y = trace.T
        radius = (x[-1] - x[0]) / 2
        center = x[0] + radius
        u = (x - center) / radius
        degree = 4 if radius > 0.28 * w else 3
        matrix = np.polynomial.polynomial.polyvander(u, degree)
        weight = np.ones(len(x))
        for _ in range(3):
            params = np.linalg.lstsq(matrix * weight[:, None], y * weight, rcond=None)[0]
            error = np.abs(matrix @ params - y)
            weight = np.minimum(1, size * 0.16 / np.maximum(error, 0.1))
        if np.percentile(error, 85) > size * 0.31 or np.ptp(y) > h * 0.21:
            continue
        slope = np.polynomial.polynomial.polyval(
            np.clip((grid - center) / radius, -1, 1), np.polynomial.polynomial.polyder(params)
        ) / radius
        if np.median(np.abs(slope)) > 0.32:
            continue
        coverage = np.clip((radius + 1.8 * size - np.abs(grid - center)) / (1.8 * size), 0, 1)
        rows.append((float(y.mean()), np.clip(slope, -0.48, 0.48), coverage, trace))
    return rows


def _field(rows, shape, grid, size):
    """Integrate local line slopes, sharing evidence between nearby baselines."""
    h, w = shape
    levels = np.linspace(0, h - 1, 37)
    centers = np.array([r[0] for r in rows])
    slope = np.array([r[1] for r in rows])
    valid = np.array([r[2] for r in rows])
    dist = (levels[:, None] - centers[None, :]) / max(h * 0.13, 3 * size)
    proximity = np.exp(-0.5 * dist ** 2)
    weights = proximity[:, :, None] * valid[None, :, :]
    total = weights.sum(axis=1)
    average = (weights * slope).sum(axis=1) / np.maximum(total, 1e-5)
    for _ in range(2):
        similarity = 0.035 / np.maximum(0.035, np.abs(slope - average[:, None, :]))
        robust = weights * similarity
        average = (robust * slope).sum(axis=1) / np.maximum(robust.sum(axis=1), 1e-5)
    average *= np.clip(total / 1.4, 0, 1)
    average = cv2.GaussianBlur(average, (5, 3), 0.95)
    delta = (average[:, 1:] + average[:, :-1]) * np.diff(grid) / 2
    warp = np.cumsum(np.pad(delta, ((0, 0), (1, 0))), axis=1)
    warp -= warp.mean(axis=1, keepdims=True)
    # Fix page boundaries and bound the vertical derivative. Even at the
    # gutter the map stays monotone and never samples outside the photograph.
    warp[0] = warp[-1] = 0
    limit = 0.48 * (levels[1] - levels[0])
    for order in (range(1, len(levels) - 1), range(len(levels) - 2, 0, -1)):
        for i in order:
            prev = warp[i - order.step]
            warp[i] = np.clip(warp[i], prev - limit, prev + limit)
    return warp.astype(np.float32)


def _estimate(gray):
    h, w = gray.shape
    info = {"applied": False, "lines_used": 0, "warnings": []}
    ink, size = _characters(gray) if min(h, w) >= 100 else (None, 0)
    grid = np.linspace(0, w - 1, 65)
    rows = _curves(ink, size, grid) if ink is not None else []
    info["lines_used"] = len(rows)
    if (len(rows) < 4 or np.ptp([r[0] for r in rows]) < h * 0.18
            or np.count_nonzero(np.sum([r[2] for r in rows], axis=0) >= 2) < len(grid) * 0.45):
        info["warnings"].append("连续横排文字行不足，已保留原图。")
        return None, info
    warp = _field(rows, gray.shape, grid, size)
    before, after = [], []
    for center, _, _, trace in rows:
        x, y = trace.T
        pos = center / (h - 1) * (len(warp) - 1)
        j = min(int(pos), len(warp) - 2)
        correction = np.interp(x, grid, warp[j] + (pos - j) * (warp[j + 1] - warp[j]))
        before.append(float(y.std()))
        after.append(float((y - correction).std()))
    base = float(np.median(before))
    corrected = float(np.median(after))
    info.update(analysis_size_wh=[w, h], deviation_before_px=round(base, 3),
                deviation_estimated_px=round(corrected, 3),
                max_shift_fraction=round(float(np.abs(warp).max()) / h, 6))
    if base < max(1.2, 0.12 * size) or corrected > 0.85 * base:
        info["warnings"].append("文字行已较平直或弯曲趋势不一致，已保留原图。")
        return None, info
    info["applied"] = True
    return warp / (h - 1), info


def _render(rgb, warp, preview, result=None):
    """Reuse one strip of remapping coordinates for the full-resolution page."""
    h, w = rgb.shape[:2]
    if result is None:
        result = np.empty_like(rgb, order="C")
    interpolation = cv2.INTER_LINEAR if preview else cv2.INTER_CUBIC
    col = np.arange(w, dtype=np.float32)
    grid_x = np.linspace(0, w - 1, warp.shape[1])
    horizontal = np.array([np.interp(col, grid_x, row) for row in warp], dtype=np.float32)
    # At most 4.5 MiB for two coordinate planes and one scratch plane.
    block = min(h, max(1, 384 * 1024 // w))
    xx = np.empty((block, w), np.float32)
    xx[:] = col
    yy = np.empty_like(xx)
    scratch = np.empty_like(xx)
    for start in range(0, h, block):
        end = min(h, start + block)
        rows = end - start
        ys = np.arange(start, end, dtype=np.float32)
        levels = ys * ((warp.shape[0] - 1) / (h - 1))
        indices = np.minimum(levels.astype(np.int32), warp.shape[0] - 2)
        blend = (levels - indices).astype(np.float32)[:, None]
        coords = yy[:rows]
        tmp = scratch[:rows]
        # Direct row copies avoid allocating two gathered grids per strip.
        np.take(horizontal, indices, axis=0, out=coords, mode="clip")
        np.take(horizontal, indices + 1, axis=0, out=tmp, mode="clip")
        coords *= 1 - blend
        tmp *= blend
        coords += tmp
        coords *= h - 1
        coords += ys[:, None]
        np.clip(coords, 0, h - 1, out=coords)
        cv2.remap(rgb, xx[:rows], coords, interpolation, dst=result[start:end],
                  borderMode=cv2.BORDER_REPLICATE)
    return result


def flatten_book(rgb, *, preview=False):
    """Estimate a vertical remap from repeated horizontal lines, preserving image size."""
    result, info, _ = flatten_pair(rgb, preview=preview)
    return result, info


def flatten_pair(rgb, *, preview=False, reference=None):
    """Apply the same geometry to a cleaned page and its illumination reference."""
    edge = 1152 if preview else 1600
    guide = rgb if reference is None else reference
    spine = detect_spine(guide)
    if spine is None:
        warp, info = _estimate(_gray(guide, edge))
        if reference is not None and warp is not None:
            reference = _render(guide, warp, preview)
        return (rgb.copy() if warp is None else _render(rgb, warp, preview)), info, reference
    col = round(spine * (rgb.shape[1] - 1))
    result = np.empty_like(rgb, order="C")
    if reference is not None:
        reference = guide.copy()
    records = []
    for columns in (slice(None, col), slice(col, None)):
        part = rgb[:, columns]
        warp, record = _estimate(_gray(guide[:, columns], edge))
        if warp is None:
            result[:, columns] = part
        else:
            _render(part, warp, preview, result[:, columns])
            if reference is not None:
                _render(guide[:, columns], warp, preview, reference[:, columns])
        records.append(record)
    return result, {
        "applied": any(r["applied"] for r in records), "lines_used": sum(r["lines_used"] for r in records),
        "spine": spine, "pages": records,
        "warnings": [side + label for side, r in zip(("左页", "右页"), records) for label in r["warnings"]],
    }, reference
