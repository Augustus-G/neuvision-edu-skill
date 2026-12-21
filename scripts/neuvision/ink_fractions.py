"""Conservative geometry guard for repeated, typeset fractions in CPU previews."""
import cv2
import numpy as np


def protect(gray, mask, logits):
    """Reduce an erasure mask near aligned fractions and neighbouring indices."""
    height, width = gray.shape
    scale = max(height, width) / 1088
    if not .7 <= scale <= 1.2:
        return mask
    length = round(23 * scale) | 1
    dark = cv2.compare(gray, 160, cv2.CMP_LT)
    seeds = cv2.erode(dark, np.ones((1, length), np.uint8))
    lines, _ = cv2.findContours(seeds, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pad = round(22 * scale)
    candidates = []
    for contour in lines:
        x, y, w, h = cv2.boundingRect(contour)
        x -= length // 2
        w += length - 1
        if not 28*scale <= w <= 90*scale or h > 3 or not (0 <= x <= width-w and pad <= y < height-pad):
            continue
        bar = np.s_[y:y+h, x:x+w]
        if cv2.mean(gray[bar])[0] > 116:
            continue
        # A typeset rule has a clear gap, then ink on both sides of the baseline.
        if cv2.countNonZero(dark[y-2:y+h+2, x:x+w]) - cv2.countNonZero(dark[bar]) > w:
            continue
        top = cv2.mean(dark[y-pad+4:y-2, x:x+w])[0]
        bottom = cv2.mean(dark[y+h+2:y+pad-3, x:x+w])[0]
        if min(top, bottom) < 20 or max(top, bottom) > 95:
            continue
        score = cv2.mean(logits[bar])[0]
        if score < 2.8:
            candidates.append((x, y, w, score))
    if len(candidates) > 64:
        return mask
    result = None
    for x, y, w, s in candidates:
        for a, b, c, q in candidates:
            if not (x+w+18*scale < a < x+300*scale and abs(y-b) <= 5*scale):
                continue
            middle = np.s_[y-8:y+9, x+w:a]
            print_ink = cv2.bitwise_and(dark[middle], cv2.compare(logits[middle], -1., cv2.CMP_LT))
            # A tightly set derivative can have little surviving baseline ink.
            if cv2.countNonZero(print_ink) < 18*scale:
                if min(w, c) < 30*scale or max(w, c) < 50*scale or abs(y-b) > 2 or max(s, q) > .5:
                    continue
            if result is None:
                result = mask.copy()
            # Allow space for an exponential factor after matching short fractions.
            repeated = max(w, c) < 50*scale and min(w, c) > .75*max(w, c)
            for left, t, size in ((x, y, w), (a, b, c)):
                below = pad if size < 50*scale else round(18*scale)
                result[t-pad:t+below+1, max(0, left-3):min(width, left+size+3)] = 0
                # The extension follows the font size. Keep a narrower band than the
                # fraction itself to avoid notes just above or below the formula.
                upper = round((11 if repeated else 15)*scale)
                right = round(2.75*size) if repeated else pad
                result[t-upper:t+round(15*scale), max(0, left-4*pad):left] = 0
                above = max(round(11*scale), min(round(.36*size), round(16*scale)))
                result[t-above:t+round(13*scale),
                       left+size:min(width, left+size+right)] = 0
    return mask if result is None else result


def short_fractions(gray, mask, logits):
    """Keep short single-symbol fractions on a printed baseline, in-place.

    A short horizontal run by itself is insufficient. Require a gap, a
    centered numerator and denominator, and nearby negative model evidence
    outside the fraction. Only examine areas touched by a proposed erasure.
    """
    height, width = gray.shape
    if not 960 <= max(height, width) <= 1088:
        return mask
    dark = cv2.compare(gray, 158, cv2.CMP_LT)
    peaks = cv2.erode(dark, np.ones((1, 11), np.uint8))
    nearby = cv2.dilate(cv2.bitwise_and(mask, dark), np.ones((35, 5), np.uint8))
    cv2.bitwise_and(peaks, nearby, dst=peaks)
    contours, _ = cv2.findContours(peaks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 500:
        return mask
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        x -= 5
        w += 10
        if h > 3 or w > 27 or x < 4 or x+w >= width-4 or y <= 20 or y >= height-21:
            continue
        bar = np.s_[y:y+h, x:x+w]
        if cv2.mean(logits[bar])[0] > .6 or cv2.mean(gray[bar])[0] > 115:
            continue
        gap = cv2.countNonZero(dark[y-2:y+h+2, x:x+w])-cv2.countNonZero(dark[bar])
        if gap > .48*w:
            continue
        up = dark[y-17:y-2, x:x+w]
        down = dark[y+h+2:y+h+17, x:x+w]
        if any(cv2.countNonZero(side) < w or cv2.countNonZero(side[:, w//3:2*w//3]) < 4
               for side in (up, down)):
            continue
        printed = 0
        for left, right in ((max(0, x-44), x), (x+w, min(width, x+w+44))):
            patch = np.s_[y-8:y+9, left:right]
            printed += cv2.countNonZero(cv2.bitwise_and(
                dark[patch], cv2.compare(logits[patch], -2.5, cv2.CMP_LT)))
        if printed >= 28:
            mask[y-18:y+h+18, x-3:x+w+3] = 0
    return mask


def repeated_print(source, result):
    """Rescue a missing printed fraction from its own pixels in a preview.

    Use an intact, well-separated fraction on the same baseline only as
    evidence. Do not copy its digits. Paired expressions may differ in one
    digit but must agree in spacing, stroke scale and the operator between.
    """
    h, w = source.shape[:2]
    if not 960 <= max(h, w) <= 1200:
        return result, 0
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    dark = cv2.compare(gray, 181, cv2.CMP_LT)
    bars = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, 13), np.uint8))
    items = cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if len(items) > 450:
        return result, 0
    kept = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
    found = []
    for item in items:
        x, y, n, t = cv2.boundingRect(item)
        if not (14 <= n <= 38 and t <= 2 and 24 < y < h - 25 and 5 < x < w - n - 5):
            continue
        if cv2.countNonZero(dark[y - 2 : y + t + 2, x : x + n]) > n * (t + 1.25):
            continue
        top, bottom = dark[y - 19 : y - 2, x : x + n], dark[y + t + 2 : y + t + 19, x : x + n]
        if not all(
            n * 0.80 <= cv2.countNonZero(a) <= 7 * n and cv2.countNonZero(a[:, n // 3 : 2 * n // 3]) >= 5
            for a in (top, bottom)
        ):
            continue
        box = np.s_[y - 20 : y + 21, x : x + n]
        count = cv2.countNonZero(dark[box])
        visible = cv2.countNonZero(cv2.compare(kept[box], 197, cv2.CMP_LT))
        found.append((x, y, n, visible / count))
    if not 2 <= len(found) <= 60:
        return result, 0
    groups = list(found)
    for x, y, n, v in found:
        for a, b, m, q in found:
            if 7 <= a - x - n <= 1.8 * n and abs(y - b) <= 4 and abs(n - m) <= 3 and abs(v - q) < 0.42:
                groups.append((x, (y + b) // 2, a + m - x, (v + q) / 2))
    restore = None
    for x, y, n, v in groups:
        if v > 0.52:
            continue
        for a, b, m, q in groups:
            if (
                q < 0.84
                or abs(n - m) > 3
                or not n + 6 < abs(a - x) < w * 0.45
                or abs(b - y) > 3 + 0.07 * abs(a - x)
            ):
                continue
            ref = gray[b - 23 : b + 24, a - 5 : a + m + 5]
            query = gray[y - 20 : y + 21, x : x + n]
            similarity = cv2.minMaxLoc(cv2.matchTemplate(ref, query, cv2.TM_CCOEFF_NORMED))[1]
            if similarity > (0.61 if n > 40 else 0.74):
                if restore is None:
                    restore = np.zeros_like(gray)
                restore[y - 20 : y + 22, x - 1 : x + n + 1] = 255
                break
    if restore is None:
        return result, 0
    cv2.bitwise_and(restore, cv2.inRange(result, (255, 255, 255), (255, 255, 255)), dst=restore)
    cv2.bitwise_and(restore, cv2.compare(gray, 210, cv2.CMP_LT), dst=restore)
    count = cv2.countNonZero(restore)
    return cv2.copyTo(source, restore, result.copy()), count
