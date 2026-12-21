"""Second opinion for residual black pen on worksheets, CPU only."""

from functools import lru_cache
import cv2
import numpy as np

if __package__:
    from . import ink_cpu, ink_speed
else:
    import ink_cpu, ink_speed

_MODEL = ink_cpu.WEIGHTS / "ink-overlap.onnx"


@lru_cache(maxsize=2)
def _engine(threads, use_ov):
    if not use_ov:
        session, _ = ink_cpu.session(_MODEL, threads)
        return lambda x: session.run(None, {"ink": x})[0]
    data, _ = ink_cpu.checked_model(_MODEL)
    core = ink_speed.core()
    graph = core.compile_model(
        core.read_model(data),
        "CPU",
        {"INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": 1, "ENABLE_CPU_PINNING": False},
    )
    # A private request keeps concurrent CLI and background scans independent.
    return lambda x: graph.create_infer_request().infer([x], share_inputs=True)[0]


def _predict(gray):
    h, w = gray.shape
    padded = cv2.copyMakeBorder(gray, 0, -h % 16, 0, -w % 16, cv2.BORDER_REPLICATE)
    # Match (1 - gray/255) * 2 - 0.35 used in training.
    tensor = cv2.dnn.blobFromImage(padded, scalefactor=-2 / 255, mean=(210.375,))
    n = ink_cpu.threads()
    net = _engine(n, ink_speed.enabled(_MODEL))
    return net(tensor)[0, :, :h, :w]


def _loop_edges(gray, live, protected, proposed, sy):
    """Restore original rims of enclosed counters broken by masking near a rule."""
    fix = np.zeros_like(gray)
    if sy < 1.9 or not cv2.countNonZero(cv2.bitwise_and(protected, proposed)):
        return fix
    contours, tree = cv2.findContours(cv2.inRange(gray, 0, 160), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, c in enumerate(contours):
        if tree[0, i, 3] < 0 or not 2 * sy * sy < cv2.contourArea(c) < 26 * sy * sy:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if max(w, h) > 8 * sy or protected[y + h // 2, x + w // 2] != 255:
            continue
        radius = round(1.6 * sy)
        roi = np.s_[max(0, y - radius) : y + h + radius, max(0, x - radius) : x + w + radius]
        part = gray[roi]
        rim = np.zeros_like(part)
        cv2.drawContours(rim, [c], -1, 255, 2 * radius, offset=(-roi[1].start, -roi[0].start))
        ink = (rim > 0) & (part < 170)
        gap = ink & (live[roi] >= 250)
        if 0 < gap.sum() < 0.26 * ink.sum() and np.any(proposed[roi]):
            fix[roi][gap] = 255
    return fix


def _guard_fractions(sub, protected, sx, sy):
    """Protect terms stacked around a short rule, even when an answer touches them."""
    ink = cv2.inRange(sub, 0, 164)
    bars = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(5, round(7 * sx) | 1)), np.uint8))
    for c in cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if h > 2.6 * sy or w > 32 * sx:
            continue
        gap = max(1, round(2 * sy))
        pad = round(16 * sy)
        top = ink[max(0, y - pad) : max(0, y - gap), x : x + w]
        bottom = ink[y + h + gap : y + h + pad, x : x + w]
        if all(part.size and cv2.countNonZero(part) > 0.8 * w * sy for part in (top, bottom)):
            edge = round(2 * sx)
            protected[max(0, y - pad) : y + h + pad, max(0, x - edge) : x + w + edge] = 255


def _stroke_masks(gray, live, vote, strong, threshold=5.1):
    # Only intact dark strokes with consistent evidence. Work on local image tiles.
    candidate = (vote > threshold) & strong
    strength = cv2.blur(candidate.astype(np.uint8) * 255, (15, 9))
    seed = cv2.dilate(np.uint8(candidate & (strength >= 20)), np.ones((17, 19), np.uint8))
    if not cv2.countNonZero(seed):
        return []
    h, w = gray.shape
    sx, sy = w / seed.shape[1], h / seed.shape[0]
    out = []
    for c in cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, u, v = cv2.boundingRect(c)
        if u < 20 or v < 18 or u * v > 0.35 * seed.size:
            continue
        x1, y1 = max(0, x - 42), max(0, y - 30)
        x2, y2 = min(seed.shape[1], x + u + 42), min(seed.shape[0], y + v + 30)
        r = np.s_[round(y1 * sy) : round(y2 * sy), round(x1 * sx) : round(x2 * sx)]
        sub = gray[r]
        logits = cv2.resize(vote[y1:y2, x1:x2], sub.shape[::-1])
        dark = np.uint8((sub < 172) & (live[r] < 209))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
        if n < 2:
            continue
        nums = stats[:, cv2.CC_STAT_AREA]
        confident = np.bincount(labels[logits > threshold], minlength=n)
        safe = np.bincount(labels[logits > 2.0], minlength=n)
        good = (confident >= np.maximum(3, 0.11 * nums)) & (safe > 0.945 * nums)
        good &= (stats[:, 2] < 105 * sx) & (stats[:, 3] < 53 * sy)
        # Exclude filled marks, borders and large pictograms.
        good &= (nums < 0.67 * stats[:, 2] * stats[:, 3]) & (stats[:, 3] < 24 * sy)
        good[0] = False
        if good.any():
            core = np.uint8(good[labels]) * 255
            # Project short runs of neighbouring print into the crossing.
            printed = np.uint8((sub < 184) & (logits < 0.8)) * 255
            rows = cv2.blur(printed, (max(9, round(22 * sx)), max(3, round(4 * sy))))
            protected = cv2.dilate(rows, np.ones((round(9 * sy) | 1, round(78 * sx) | 1), np.uint8))
            _guard_fractions(sub, protected, sx, sy)
            edges = _loop_edges(sub, live[r], protected, core, sy)
            core[protected > 9] = 0
            fringe = cv2.dilate(core, np.ones((round(sy) * 2 + 1,) * 2, np.uint8))
            fringe[((dark != 0) | (protected > 9)) & (core == 0)] = 0
            out.append((r, fringe, edges))
    return out


def refine_answers(source, result):
    """Leave coloured pages, ambiguous crossings and unsupported sizes alone."""
    h, w = source.shape[:2]
    if min(w, h) < 320 or max(w, h) < 760 or max(w, h) > 3200 or not _MODEL.is_file():
        return result, 0, 0
    size = (round(w * 768 / max(w, h)), round(h * 768 / max(w, h)))
    sample = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    live = cv2.cvtColor(cv2.resize(result, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    r, g, b = cv2.split(sample)
    blue = cv2.subtract(b, cv2.max(r, g))
    changed = cv2.subtract(live, gray)
    if np.count_nonzero((blue > 20) & (gray < 190) & (changed > 45)) > 0.0035 * gray.size:
        return result, 0, 0
    ink = (gray < 168) & (live < 197) & (blue < 16)
    if np.count_nonzero(ink) < 0.003 * gray.size:
        return result, 0, 0
    # Require nearby erasure evidence from the first model. An isolated
    # drawing on an otherwise blank margin is never sufficient.
    lost = np.uint8((gray < 173) & (changed > 45)) * 255
    support = cv2.dilate(cv2.blur(lost, (27, 19)), np.ones((21, 37), np.uint8))
    ink &= support > 12
    if cv2.countNonZero(np.uint8(ink)) < 40:
        return result, 0, 0
    pen, printed = _predict(gray)
    vote = cv2.subtract(pen, printed)
    if cv2.minMaxLoc(vote)[1] < 5.1:
        return result, 0, 0
    dark = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    visible = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
    field = None
    count = 0
    recovered = 0
    for box, mask, edges in _stroke_masks(dark, visible, vote, ink & (pen > 0.45)):
        red, green, blue = cv2.split(source[box])
        span = cv2.subtract(cv2.max(red, cv2.max(green, blue)), cv2.min(red, cv2.min(green, blue)))
        if field is None:
            field = cv2.resize(support, (w, h), interpolation=cv2.INTER_NEAREST)
        guard = field[box]
        edges[span > 26] = 0
        if cv2.countNonZero(edges):
            if not count and not recovered:
                result = result.copy()
            cv2.copyTo(source[box], edges, result[box])
            visible[box][edges != 0] = dark[box][edges != 0]
            recovered += cv2.countNonZero(edges)
        mask[(span > 32) | (visible[box] >= 250) | (guard <= 12)] = 0
        n = cv2.countNonZero(mask)
        if n:
            if not count and not recovered:
                result = result.copy()
            target = result[box]
            cv2.add(target, (255, 255, 255, 0), dst=target, mask=mask)
            count += n
            visible[box][mask != 0] = 255
    return result, count, recovered
