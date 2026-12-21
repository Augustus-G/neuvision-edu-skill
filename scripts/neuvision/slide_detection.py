"""Suggest a projection boundary on a single RGB reference frame."""
import cv2
import numpy as np

from .algorithms import order_corners
from .io import resize_limit


def detect_slide_corners(rgb):
    """Return four source-pixel corners, or None when a boundary is unclear."""
    return projection_bounds(rgb)[0]


def projection_bounds(rgb):
    """Return the corner suggestion and whether a lit area was verified."""
    height, width = rgb.shape[:2]
    gray = resize_limit(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 840)
    gray = cv2.GaussianBlur(gray, (5, 5), 0.9)
    frame_height, frame_width = gray.shape
    frame_area = gray.size
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    levels = sorted({int(np.clip(value, 25, 215)) for value in
                     (otsu - 18, otsu, otsu + 18, np.percentile(gray, 60))})
    masks = [cv2.Canny(gray, 28, 84)]
    masks.extend(cv2.threshold(gray, level, 255, cv2.THRESH_BINARY)[1] for level in levels)

    best_score, best_corners = 0, None
    for mask in masks:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            contour_area = cv2.contourArea(contour)
            if not 0.085 <= contour_area / frame_area <= 0.96:
                continue
            hull = cv2.convexHull(contour)
            perimeter = cv2.arcLength(hull, True)
            quad = cv2.approxPolyDP(hull, 0.018 * perimeter, True)
            if len(quad) != 4:
                quad = cv2.approxPolyDP(hull, 0.033 * perimeter, True)
            if len(quad) != 4:
                continue
            try:
                points = order_corners(quad.reshape(4, 2), gray.shape)
            except ValueError:
                continue
            area = cv2.contourArea(points)
            if contour_area < 0.78 * area or area > 0.96 * frame_area:
                continue
            score = _screen_score(gray, points, area / frame_area)
            if score > best_score:
                best_corners, best_score = points, score
    if best_corners is None:
        return None, False
    lit = _lit_area(resize_limit(rgb, 840), best_corners)
    points = lit if lit is not None else best_corners
    scale = np.float32([width / frame_width, height / frame_height])
    return (points * scale).tolist(), lit is not None


def _screen_score(gray, points, area_fraction):
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    aspect = (lengths[0] + lengths[2]) / (lengths[1] + lengths[3])
    if not 0.6 < aspect < 3.5:
        return 0
    unit = edges / lengths[:, None]
    angle_cosines = np.abs(np.sum(unit * np.roll(unit, -1, axis=0), axis=1))
    if angle_cosines.max() > 0.62:
        return 0

    # Sample both sides of each edge. A projection should be brighter than
    # its frame, with support on at least two edges that are in the shot.
    inward = np.column_stack((-unit[:, 1], unit[:, 0]))
    fractions = np.linspace(0.10, 0.90, 32, dtype=np.float32)
    edge_samples = points[:, None, :] + edges[:, None, :] * fractions[None, :, None]
    inside = np.rint(edge_samples + 5 * inward[:, None, :]).astype(int)
    outside = np.rint(edge_samples - 5 * inward[:, None, :]).astype(int)
    bounds = np.array(gray.shape[::-1])
    valid = ((inside >= 0) & (inside < bounds) & (outside >= 0) & (outside < bounds)).all(axis=2)
    support, polarity = [], []
    for inner, outer, mask in zip(inside, outside, valid):
        if np.count_nonzero(mask) < 10:
            continue
        ix, iy = inner[mask].T
        ox, oy = outer[mask].T
        contrast = gray[iy, ix].astype(np.int16) - gray[oy, ox]
        support.append(np.mean(np.abs(contrast) >= 16))
        polarity.append(np.mean(contrast >= 12) - np.mean(contrast <= -12))
    if sum(edge > 0.50 for edge in support) < 2 or np.mean(polarity) < 0.16:
        return 0
    center_score = 1 - 1.4 * np.linalg.norm(points.mean(axis=0) / bounds - 0.5)
    return 0.43 * np.mean(support) + 0.22 * np.mean(polarity) + 0.25 * area_fraction ** 0.5 + 0.10 * center_score

def _edge_pair(value, segments, vertical):
    """Rate opposite boundary lines by the luminance step along their spans."""
    # Treat both axes alike by measuring y as a function of x in each view.
    if vertical:
        value = value.T
        segments = segments[:, [1, 0, 3, 2]]
    height, width = value.shape
    x0, y0, x1, y1 = segments.T
    length = np.abs(x1 - x0)
    long = length >= width * (.25 if vertical else .18)
    picks = np.flatnonzero(long & (np.abs(y1 - y0) < .22 * length))
    best = [None, None]
    span = (.30, .73) if vertical else (.19, .77)
    xs = np.int32(np.linspace(*span, 64) * width)
    offsets = np.array([-12, -3, 3])[:, None]
    border = 3 if vertical else 12
    for i in picks:
        m = (y1[i] - y0[i]) / (x1[i] - x0[i])
        b = y0[i] - m * x0[i]
        y = m * width * .5 + b
        distance = abs(y / height - .5)
        if not border <= y < height - border or distance < (.22 if vertical else .17):
            continue
        side = int(y > height * .5)
        ys = np.rint(xs * m + b).astype(int) + (1 - 2 * side) * offsets
        far, outside, inside = value[np.clip(ys, 0, height - 1), xs].astype(np.int16)
        support = np.mean(inside - outside > 12)
        light = np.median(inside)
        if support < .55 or light < 125:
            continue
        if vertical:
            score = support + .25 * length[i] / width + light / 95
        else:
            # Require the unlit screen behind the projection. A black
            # physical frame or a text row is not a letterbox boundary.
            if np.median(outside) < 45 or np.mean(np.abs(far - outside) < 15) < .42:
                continue
            score = .3 * support + .1 * length[i] / width + 2 * distance
        if best[side] is None or score > best[side][0]:
            best[side] = (score, m, b)
    return best


def _include_seam(value, top, bottom, edge, sign):
    """Keep projected characters falling on the narrow black side binding."""
    h, w = value.shape
    _, m, b = edge
    ys = np.int32(np.linspace(.32 * h, .72 * h, 40))
    xs = np.rint(m * ys + b).astype(int)
    stripe = value[ys, np.clip(xs - sign * np.arange(23)[:, None], 0, w - 1)]
    level = np.median(stripe, axis=1)
    jumps = level[3:-2] - level[5:]
    if 31 < level[3] < 122 and jumps.max() > 14:
        # The same strip above and below the lit region should stay dark.
        pad = np.clip(xs - sign * 4, 0, w - 1)
        upper = np.clip(top[1] * pad + top[2] - 10, 0, h - 1).astype(int)
        lower = np.clip(bottom[1] * pad + bottom[2] + 10, 0, h - 1).astype(int)
        pos = np.argmax(jumps) + 5
        if level[pos] < 42 and np.median(value[[upper, lower], pad]) < 50:
            b -= sign * pos
    if min(b, w - b) < 8:
        b = 0 if b < w / 2 else w - 1
    return m, b


def _lit_area(rgb, panel):
    """Detect an inset landscape projection on a larger, dimmer screen."""
    h, w = rgb.shape[:2]
    if h < 240 or w < h or cv2.contourArea(panel) < .28 * h * w:
        return None
    # A coloured title strip may match the unlit screen in grayscale.
    value = cv2.GaussianBlur(np.max(rgb, axis=2), (3, 3), .8)
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(value)[0]
    if segments is None:
        return None
    top, bottom = _edge_pair(value, segments[:, 0], False)
    if top is None or bottom is None:
        return None
    left, right = _edge_pair(value, segments[:, 0], True)
    if left is None or right is None:
        return None
    left = _include_seam(value, top, bottom, left, 1)
    right = _include_seam(value, top, bottom, right, -1)

    def intersect(horizontal, vertical):
        _, a, b = horizontal
        m, c = vertical
        x = (b * m + c) / (1 - a * m)
        return x, x * a + b

    q = np.float32([intersect(top, left), intersect(top, right),
                    intersect(bottom, right), intersect(bottom, left)])
    q = np.clip(q, 0, np.float32([w - 1, h - 1]))
    area = cv2.contourArea(q)
    if not .30 * h * w < area < .90 * h * w or not cv2.isContourConvex(q):
        return None
    # A chart within a slide can have four strong lines. Require agreement
    # with the whole panel, allowing for the two letterbox bands and seam.
    overlap = cv2.intersectConvexConvex(q, panel)[0]
    if overlap < .80 * area or overlap < .60 * cv2.contourArea(panel):
        return None
    # Do not auto-crop an empty board or a uniform panel on a wall.
    x, y, width, height = cv2.boundingRect(q)
    center = value[y + height // 4:y + 3 * height // 4, x + width // 4:x + 3 * width // 4]
    thumb = cv2.resize(center, (160, 90), interpolation=cv2.INTER_AREA)
    if np.mean(np.abs(cv2.Laplacian(thumb, cv2.CV_16S)) > 12) < .025:
        return None
    return q
