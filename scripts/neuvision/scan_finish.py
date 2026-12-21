"""CPU document finishing after geometry and handwriting segmentation."""

import cv2
import numpy as np


def _colour_plate(source):
    """Detect spot colour from repeated dense bands on a small page grid.

    A grading tick or a single stamp cannot establish a printing colour.
    Distinguish the green component of a blue press ink from indigo pen.
    """
    small = cv2.resize(
        source,
        (384, 512),
        interpolation=cv2.INTER_LINEAR if max(source.shape) <= 1200 else cv2.INTER_AREA,
    )
    r, g, b = cv2.split(small)
    pink = cv2.bitwise_and(
        cv2.compare(cv2.subtract(r, g), 31, cv2.CMP_GT), cv2.compare(cv2.subtract(b, g), 7, cv2.CMP_GT)
    )
    cv2.bitwise_and(pink, cv2.compare(cv2.subtract(r, b), 14, cv2.CMP_GT), dst=pink)
    cyan = cv2.bitwise_and(
        cv2.compare(cv2.subtract(b, r), 39, cv2.CMP_GT), cv2.compare(cv2.subtract(g, r), 17, cv2.CMP_GT)
    )

    def printed(mask):
        if cv2.countNonZero(mask) < 0.003 * mask.size:
            return False
        density = cv2.blur(mask, (33, 7))
        bands = np.flatnonzero(np.count_nonzero(density > 22, axis=1) >= 29)
        return len(bands) >= 13 and bands[-1] - bands[0] > 140 and density.max() > 106

    return printed(pink), printed(cyan)


def _ink_zone(gray, erased):
    """Limit expansion to lost strokes well away from surviving print."""
    h, w = gray.shape
    shape = (max(1, w // 4), max(1, h // 4))
    ink = cv2.compare(gray, 188, cv2.CMP_LT)
    lost = cv2.bitwise_and(ink, erased)
    side = max(9, round(max(shape) * 0.043) | 1)

    def density(x):
        return cv2.boxFilter(
            cv2.resize(x, shape, interpolation=cv2.INTER_AREA), cv2.CV_32F, (side, side)
        )

    zone = cv2.compare(density(lost), density(ink) * 0.80 + 0.25, cv2.CMP_GT)
    return cv2.resize(zone, (w, h), interpolation=cv2.INTER_NEAREST)


def _fragments(gray, erased):
    # Work on each original connected stroke, not on the white holes left by
    # erasure. A nearby decimal point is a different component and has no vote.
    dark = cv2.compare(gray, 190, cv2.CMP_LT)
    seed = cv2.bitwise_and(dark, erased)
    if cv2.countNonZero(seed) < dark.size * 0.0006:
        return None, None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    area = stats[:, cv2.CC_STAT_AREA]
    lost = np.bincount(labels[seed != 0], minlength=n)
    width, height = stats[:, 2], stats[:, 3]
    scale = max(gray.shape) / 2400
    # Do not cross long rules or extend an erasure through a large diagram.
    # Conversely, if almost all of a small glyph survived, keep the
    # original neutral edge at a broken intersection.
    glyphs = (lost > 0) & (lost <= area * 0.12) & (area >= 24)
    glyphs &= (height <= 62 * scale) & (width <= 72 * scale)
    glyphs[0] = False
    restore = None
    if glyphs.any():
        restore = cv2.bitwise_and(seed, (glyphs.astype(np.uint8) * 255)[labels])
        live = cv2.subtract(dark, seed)
        cv2.bitwise_and(restore, cv2.dilate(live, np.ones((7, 7), np.uint8)), dst=restore)
    keep = (lost >= np.maximum(7, area * 0.75)) & (lost < area)
    keep &= (height >= 6 * scale) & (width < 145 * scale) & (height < 100 * scale)
    keep &= (width < height * 5) & (height < width * 6)
    keep[0] = False
    if not keep.any():
        return None, restore
    # Bound the propagation distance at touching script/print intersections.
    near = cv2.dilate(seed, np.ones((17, 17), np.uint8))
    fragment = cv2.bitwise_and(near, (keep.astype(np.uint8) * 255)[labels])
    fringe = cv2.dilate(fragment, np.ones((3, 3), np.uint8))
    cv2.bitwise_and(fringe, cv2.compare(gray, 190, cv2.CMP_GE), dst=fringe)
    return cv2.bitwise_or(fragment, fringe), restore


def _equation_marks(bars):
    """Pair short equal-width strokes with an operator to their left."""
    contours = cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if len(contours) > 3200:
        return
    rows = {}
    for x, y, width, height in map(cv2.boundingRect, contours):
        if 8 <= width <= 23 and height <= 3:
            rows.setdefault(y, []).append((x, width))
    for y, lines in rows.items():
        for x, a in lines:
            if a < 11:
                continue
            for dy in range(2, 6):
                for xx, f in rows.get(y + dy, ()):
                    if f < 11 or abs(x - xx) > 3 or abs(a - f) > 0.38 * min(a, f):
                        continue
                    u = min(a, f)
                    cy = y + (dy + 1) // 2
                    for j in range(cy - 5, cy + 6):
                        for op, v in rows.get(j, ()):
                            if 0.70 * u <= v <= 1.28 * u and 1.60 * u <= x - op <= 3.3 * u:
                                yield x, cy, u, op, j + 1


def _exercise_cells(source):
    """Locate arithmetic stacks by their repeated operator and equals sign."""
    h, w = source.shape[:2]
    scale = max(h, w) / 1088
    if min(h, w) < max(200, 128 * scale):
        return []
    if scale != 1:
        size = (round(w / scale), round(h / scale))
        source = cv2.resize(
            source, size, interpolation=cv2.INTER_AREA if scale > 1 else cv2.INTER_LINEAR
        )
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    # Closing the grayscale page once is equivalent to opening its inverted
    # binary masks independently. Keep two levels for slanted and faint rules.
    strokes = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    candidates = []
    for level in (150, 176):
        bars = cv2.compare(strokes, level, cv2.CMP_LT)
        for mark in _equation_marks(bars):
            candidates.append(mark)
            if len(candidates) > 280:
                return []
    # A single handwritten equation is not evidence of a printed stack.
    columns = {}
    for cell in candidates:
        columns.setdefault(cell[3] // 12, []).append(cell)
    cells = []
    for x, y, u, op, oy in candidates:
        col = op // 12
        repeated = any(
            abs(op - p) < u * 0.5 and abs(x - i) < u and abs(u - v) < 4 and 1.6 * u < abs(y - j) < 4 * u
            for c in (col - 1, col, col + 1)
            for i, j, v, p, _ in columns.get(c, ())
        )
        if repeated and not any(abs(x - i) < 4 and abs(y - j) < 5 for i, j, *_ in cells):
            cells.append((x, y, u, op, oy))
    return [
        (
            max(0, round((op - 1.96 * u) * scale)),
            max(0, round((min(y, oy) - 0.62 * u) * scale)),
            round((x + u + 1) * scale),
            round((max(y, oy) + 0.74 * u) * scale),
        )
        for x, y, u, op, oy in cells
    ]


def _recover_cells(source, result, erased, *, owned):
    recovered = 0
    for x, y, r, b in _exercise_cells(source):
        area = np.s_[y:b, x:r]
        mask = erased[area]
        if not cv2.countNonZero(mask):
            continue
        r0, g0, b0 = cv2.split(source[area])
        darkest = cv2.min(r0, cv2.min(g0, b0))
        brightest = cv2.max(r0, cv2.max(g0, b0))
        restore = cv2.inRange(cv2.subtract(brightest, darkest), 0, 35)
        cv2.bitwise_and(restore, cv2.inRange(darkest, 0, 205), dst=restore)
        cv2.bitwise_and(restore, mask, dst=restore)
        count = cv2.countNonZero(restore)
        if count:
            if not (owned or recovered):
                result = result.copy()
            cv2.copyTo(source[area], restore, result[area])
            cv2.subtract(mask, restore, dst=mask)
            recovered += count
    return result, recovered


def refine_ink(source, result, preview=False, *, check_answers=False):
    """Use only this sheet's pixels. Preserve print before clearing fringes."""
    erased = cv2.inRange(result, (255, 255, 255), (255, 255, 255))
    if cv2.countNonZero(erased) == erased.size:
        return result, 0, 0
    magenta, cyan = _colour_plate(source)
    r, g, b = cv2.split(source)
    recovered = 0
    if magenta or cyan:
        colour = cv2.compare(cv2.subtract(r, g), 14, cv2.CMP_GT) if magenta else None
        if magenta:
            cv2.bitwise_and(colour, cv2.compare(cv2.subtract(b, g), 2, cv2.CMP_GT), dst=colour)
        if cyan:
            ink = cv2.bitwise_and(
                cv2.compare(cv2.subtract(b, r), 15, cv2.CMP_GT),
                cv2.compare(cv2.subtract(g, r), 5, cv2.CMP_GT),
            )
            colour = cv2.bitwise_or(ink, colour) if magenta else ink
        cv2.bitwise_and(erased, colour, dst=colour)
        recovered = cv2.countNonZero(colour)
        if recovered:
            result = cv2.copyTo(source, colour, result.copy())
            cv2.subtract(erased, colour, dst=erased)
    result, restored = _recover_cells(source, result, erased, owned=bool(recovered))
    recovered += restored
    if preview and (magenta or cyan):
        return result, recovered, 0
    blue = cv2.compare(cv2.subtract(b, cv2.max(r, g)), 13, cv2.CMP_GT)
    cv2.bitwise_and(blue, cv2.compare(g, 212, cv2.CMP_LT), dst=blue)
    removed = cv2.bitwise_and(blue, erased)
    pen = not cyan and cv2.countNonZero(removed) > max(0.0006 * blue.size, 0.55 * cv2.countNonZero(blue))

    def finalize(page, cleared):
        fixed = 0
        if check_answers and not (magenta or cyan or pen):
            if __package__:
                from .ink_overlap import refine_answers
            else:
                from ink_overlap import refine_answers
            page, more, fixed = refine_answers(source, page)
            cleared += more
        return page, recovered + fixed, cleared

    if preview and not pen:
        return finalize(result, 0)
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    extra = None
    # Connected component labels need a full 32-bit plane. Reserve this
    # pass for normal export sizes, not unconstrained camera originals.
    if not preview and gray.size <= 12_000_000:
        extra, restore = _fragments(gray, erased)
        if restore is not None:
            chroma = cv2.subtract(cv2.max(r, cv2.max(g, b)), cv2.min(r, cv2.min(g, b)))
            cv2.bitwise_and(restore, cv2.compare(chroma, 22, cv2.CMP_LT), dst=restore)
            n = cv2.countNonZero(restore)
            if n:
                result = cv2.copyTo(source, restore, result if recovered else result.copy())
                recovered += n
    if cyan or magenta:
        return finalize(result, 0)
    if pen:
        size = max(7, round(max(gray.shape) * 0.011) | 1)
        near = cv2.dilate(removed, np.ones((size, size), np.uint8))
        tint = cv2.compare(cv2.subtract(b, cv2.max(r, g)), 8, cv2.CMP_GT)
        rim = cv2.bitwise_and(tint, near)
        extra = rim if extra is None else cv2.bitwise_or(extra, rim)
    if extra is None:
        return finalize(result, 0)
    cv2.bitwise_and(extra, _ink_zone(gray, erased), dst=extra)
    cv2.subtract(extra, erased, dst=extra)
    cleared = cv2.countNonZero(extra)
    if cleared:
        result = cv2.add(result, (255, 255, 255, 0), dst=result.copy(), mask=extra)
    return finalize(result, cleared)
