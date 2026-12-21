"""Conservative removal of fingers pressing an otherwise blank paper margin.

Run after page geometry, before colour correction or grayscale conversion.
No source pixels are modified in place, no attempt is made to infer missing ink.
"""
import cv2
import numpy as np

if __package__:
    from .finger_model import predict, paper_overlap
else:
    from finger_model import predict, paper_overlap


def _candidates(ycc, prob):
    """Chroma relative to light paper, plus edge contact and shape constraints."""
    h, w = ycc.shape[:2]
    sample = ycc[::6, ::6].reshape(-1, 3)
    paper = sample[sample[:, 0] >= np.median(sample[:, 0])]
    _, cr, cb = map(int, np.median(paper, axis=0))
    skin = cv2.inRange(ycc, (32, max(139, cr+8), max(60, cb-52)),
                       (246, 202, min(138, cb+22)))
    # The model can separate a finger from a warm spine or a yellow cast.
    # Do not extend the estimated mask into neighbouring print.
    if prob is not None:
        mask = cv2.inRange(ycc, (20, max(139, cr+(10 if cr < 130 else 12)), 66), (246, 198, 145))
        mask[prob < .26] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, None, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, None, iterations=3)
        for contour, rect, depth in _edges(mask):
            x, y, rw, rh = rect
            if (min(rw, rh) < 9 or max(rw, rh) > .53*min(h,w)
                    or min(rw,rh) < .29*max(rw,rh)):
                continue
            active = np.zeros((rh,rw), np.uint8)
            cv2.drawContours(active, [contour], 0, 255, -1, offset=(-x, -y))
            prob_roi = prob[y:y+rh,x:x+rw]
            if cv2.mean(prob_roi, mask=active)[0] < .82:
                continue
            yield contour, rect, depth, True
            # Suppress a second decision on the same connected skin region.
            skin[max(0,y-6):y+rh+6, max(0,x-6):x+rw+6] = 0
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, None)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, None)
    for contour, rect, depth in _edges(skin):
        if prob is not None:
            x, y, rw, rh = rect
            roi = prob[y:y+rh,x:x+rw]
            if roi.max() < .70 or roi.mean() < .10:
                # A shallow fingertip may shrink to just a few network
                # pixels. Require continuous contact and a neutral margin.
                if min(x, w-x-rw) == 0 and min(y, h-y-rh) == 0:
                    # Desk corners often share the skin hue on two edges.
                    continue
                area = skin[y:y+rh,x:x+rw]
                contact = max(np.count_nonzero(a) for a in
                              (area[0],area[-1],area[:,0],area[:,-1]))
                if (depth > .16*min(h,w) or min(x,y,w-x-rw,h-y-rh) != 0
                        or contact < .8*max(rw,rh) or min(rw,rh) < 9):
                    continue
                values = ycc[y:y+rh,x:x+rw][area!=0]
                if (not 142 <= np.median(values[:,1]) <= 164 or values[:,1].std() > 9
                        or np.median(values[:,2]) > 123):
                    continue
        yield contour, rect, depth, False


def _proposals(ycc, prob, regions):
    for item in _candidates(ycc, prob):
        yield (*item, 0.)
    # Reuse the same probability map only where the strict pass left the
    # page untouched. Do not perform two overlapping fills.
    if prob is None or any(r['action'] == 'removed' for r in regions):
        return
    # Rejoin a pale fingertip and its stronger palm seed. Restrict the
    # extension to warm pixels within a short reach of the network response.
    anchor = cv2.compare(prob, .62, cv2.CMP_GT)
    if not cv2.countNonZero(anchor):
        return
    warm = cv2.inRange(ycc, (18, 136, 65), (250, 194, 140))
    # Underexposure reduces chroma. Require a very strong model response
    # and keep these dark extensions for review only.
    dark = None
    if not regions:
        dark = cv2.inRange(ycc, (16, 133, 85), (71, 135, 125))
        warm[(dark != 0) & (prob > .92)] = 255
    nearby = cv2.dilate(anchor, None, iterations=17)
    cv2.bitwise_and(warm, nearby, dst=warm)
    warm[(prob < .12) & (ycc[:,:,1] < 142)] = 0
    warm = cv2.morphologyEx(warm, cv2.MORPH_OPEN, None, iterations=2)
    warm = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, None, iterations=3)
    h, w = warm.shape
    side = min(h, w)
    for c in cv2.findContours(warm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, rw, rh = cv2.boundingRect(c)
        gap = min(x, y, w-x-rw, h-y-rh)
        if min(rw, rh) < 9 or not .055*side <= max(rw, rh) <= .72*side:
            continue
        if not .22*rw*rh < cv2.contourArea(c) < .97*rw*rh:
            continue
        mask = np.zeros((rh, rw), np.uint8)
        cv2.drawContours(mask, [c], 0, 255, -1, offset=(-x, -y))
        part = prob[y:y+rh, x:x+rw]
        avg = cv2.mean(part, mask=mask)[0]
        if avg < .45 or (gap > 4 and (gap > .07*side or avg < .82)):
            continue
        if avg < .7:
            core = cv2.compare(part, .92, cv2.CMP_GT)
            if cv2.mean(core, mask=mask)[0] < .20 * 255:
                continue
        depth = rw if min(x, w-x-rw) == gap else rh
        # Low-confidence extensions are useful for review only. Thin
        # strips at a corner can be the desk visible beyond the paper.
        sides = sum(edge <= 2 for edge in (x, y, w-x-rw, h-y-rh))
        aspect = min(rw, rh) / max(rw, rh)
        retry = avg > .82 or (avg > .72 and sides == 1 and .20 <= aspect < .42)
        if sides > 1 and aspect < .4 and avg < .92:
            retry = False
        if dark is not None and cv2.mean(dark[y:y+rh, x:x+rw], mask=mask)[0] > .25 * 255:
            retry = False
        yield c, (x, y, rw, rh), depth, True, avg if retry else -1.


def _edges(skin):
    h, w = skin.shape
    side = min(h, w)
    contours = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        x, y, rw, rh = cv2.boundingRect(contour)
        if min(rw, rh) < max(5, side*.035) or max(rw, rh) < .07*side:
            continue
        gap = min(x, w-x-rw, y, h-y-rh)
        area = cv2.contourArea(contour)
        if gap > 2 or min(rw/w, rh/h) > .77 or not .0007*w*h < area < .4*w*h:
            continue
        if not .25 < area/(rw*rh) < .94:
            continue
        depth = min(rw if min(x, w-x-rw) == gap else w,
                    rh if min(y, h-y-rh) == gap else h)
        yield contour, (x, y, rw, rh), depth


def _page_side(ycc, mask, *, contact=False):
    """Find a paper edge interrupted by a palm. Keep the hand outside the sheet."""
    ys, xs = np.nonzero(mask)
    tip = int(np.median(ys[xs >= xs.max()-4]))
    gray = ycc[:, :, 0]
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 19, 49)
    lines = cv2.HoughLinesP(edges, 1, np.pi/360, 19, minLineLength=28, maxLineGap=12)
    if lines is None:
        return None
    inset, depth, reach = (1, 5, 3) if contact else (4, 12, 5)
    best = 0
    boundary = None
    for x1, y1, x2, y2 in lines[:, 0].tolist():
        if abs(y1-y2) < 32 or abs(x1-x2) > .7*abs(y1-y2):
            continue
        k = (x2-x1)/(y2-y1)
        at_tip = x1 + k*(tip-y1)
        if not inset <= at_tip < xs.max()-depth or min(abs(tip-y1), abs(tip-y2)) > 95:
            continue
        y = np.linspace(y1, y2, 24).astype(int)
        x = np.rint(x1 + k*(y-y1)).astype(int)
        good = (x >= reach) & (x < gray.shape[1]-10)
        if good.sum() < 16:
            continue
        y, x = y[good], x[good]
        inner = ycc[y,x+8].astype(float)
        diff = inner - ycc[y,x-reach]
        paper = (inner[:,0] > 100) & (abs(inner[:,1]-128) < 18) & (abs(inner[:,2]-128) < 23)
        score = np.mean(paper & ((diff[:,0] > 24) | (diff[:,1] > 18))) * abs(y2-y1)
        if score > max(24, best):
            best = score
            boundary = x1 + k*(np.arange(len(gray))-y1)
    if boundary is None:
        return None
    region = np.arange(gray.shape[1]) >= boundary[:,None]+(.65 if contact else 2)
    # The wrist can also touch the desk or a binding. Keep only the finger
    # component that reaches furthest onto the page.
    _, labels = cv2.connectedComponents(np.uint8(region & (mask != 0)))
    idx = xs.argmax()
    label = labels[ys[idx], xs[idx]]
    if not label:
        return None
    mask[labels != label] = 0
    return region


def _contacts(ycc, prob):
    # Use a narrower skin range than the detector to keep warm paper out.
    skin = cv2.inRange(ycc, (24, 145, 71), (247, 184, 134))
    skin[prob < 0.09] = 0
    dark = cv2.inRange(ycc, (16, 133, 97), (60, 145, 128))
    skin[(dark > 0) & (prob > 0.48)] = 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, None, iterations=2)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, None, iterations=2)
    h, w = prob.shape
    for c in cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, rw, rh = cv2.boundingRect(c)
        if min(rw, rh) < 10 or max(rw, rh) > 0.97 * min(h, w):
            continue
        if not 0.24 * rw * rh < cv2.contourArea(c) < 0.96 * rw * rh:
            continue
        sides = (x, y, w - x - rw, h - y - rh)
        if min(sides) > 5:
            continue
        x0, x1 = max(0, x - 95), min(w, x + rw + 95)
        y0, y1 = max(0, y - 95), min(h, y + rh + 95)
        patch = ycc[y0:y1, x0:x1]
        mask = np.zeros(patch.shape[:2], np.uint8)
        cv2.drawContours(mask, [c], 0, 255, -1, offset=(-x0, -y0))
        weights = prob[y0:y1, x0:x1]
        confidence = cv2.mean(weights, mask=mask)[0]
        if confidence < 0.60:
            continue
        k = min(range(4), key=lambda j: (sides[j], rh if j % 2 else rw))
        m = np.rot90(mask, k)
        paper = np.rot90(patch, k)
        page = _page_side(paper, m, contact=True)
        if page is None:
            if (
                max(rw, rh) > 39
                or sum(e <= 1 for e in sides) != 2
                or confidence < 0.83
                or cv2.mean(dark[y0:y1, x0:x1], mask=mask)[0] < 160
            ):
                continue
            # A short, dark contact at a corner. Require a visible border
            # continuing into one side, and project it only across the tip.
            page = np.ones(m.shape, bool)
            for z in range(4):
                l, t, a, b = cv2.boundingRect(np.rot90(m, z))
                if l > 1 or a < 2:
                    continue
                gray = np.rot90(paper, z)[:, :, 0]
                rows = gray[t + b + 6 : t + b + 50] if t < 4 else gray[max(0, t - 50) : t - 6]
                if len(rows) < 22:
                    continue
                profile = np.median(rows[:, :a], axis=0)
                jump = np.diff(profile)
                if jump.max() > 27:
                    np.rot90(page, z)[:, : np.argmax(jump) + 1] = False
            if page.all():
                continue
            m[~page] = 0
        else:
            l, t, a, b = cv2.boundingRect(m)
            # Validate a longer isolated tip only when the full hand is clear.
            if a > (82 if confidence > .93 else 57) or b > 112 or min(a, b) < 11:
                continue
            # A short contact is easy to confuse with a coloured tab.
            # Require a strong hand response before expanding across a nail.
            if max(a, b) < 29 and confidence < 0.90:
                continue
            # Check contrast on the extrapolated edge beyond the finger.
            rows = np.arange(len(page))
            col = np.argmax(page, axis=1)
            use = (col >= 4) & (col + 10 < page.shape[1]) & ((rows < t - 8) | (rows > t + b + 7))
            if np.sum(use) < 40:
                continue
            rows = rows[use]
            col = col[use]
            inside = paper[rows, col + 5].astype(np.int16)
            diff = inside - paper[rows, col - 4]
            support = (abs(inside[:, 1] - 128) < 18) & (abs(inside[:, 2] - 128) < 22) & (inside[:, 0] > 70)
            support &= (diff[:, 0] > 23) | (diff[:, 1] < -14)
            if np.mean(support) < (0.88 if confidence < 0.79 else 0.58):
                continue
        if cv2.countNonZero(m) < 90:
            continue
        yield (x0, y0), mask, np.rot90(page, -k), k


def _paper_field(rgb, keep, spread):
    target = cv2.mean(rgb, mask=keep.view(np.uint8))[:3]
    # A smooth illumination field, regularized by the surrounding paper
    # where there are no local samples. Never sample from the hand itself.
    weight = keep.astype(np.float32)
    window = (spread * 2 + 1,) * 2

    def smooth(x):
        return cv2.blur(cv2.blur(x, window), window)

    den = smooth(weight)
    delta = cv2.subtract(rgb, target, dtype=cv2.CV_32F)
    delta = smooth(cv2.copyTo(delta, keep.view(np.uint8)))
    return cv2.add(delta / (den[:, :, None] + 0.05), target, dtype=cv2.CV_8U)


def _rule(rgb, field, mask):
    # Continue a single blue border only when it enters and leaves the occlusion.
    x, y, w, h = cv2.boundingRect(mask)
    if y < 20 or y + h + 20 >= len(rgb) or w >= 42:
        return
    spans = [np.median(rgb[t : t + 12, x : x + w], axis=0) for t in (y - 20, y + h + 8)]
    lines = [np.flatnonzero((s[:, 2] - s[:, 0] > 34) & (s[:, 0] > 100)) for s in spans]
    if any(not 2 <= len(j) <= 6 or j[-1] - j[0] >= len(j) for j in lines):
        return
    a, b = lines
    if abs(a.mean() - b.mean()) > 4 or abs(len(a) - len(b)) > 1:
        return
    color = np.mean([p[q].mean(0) for p, q in zip(spans, lines)], 0)
    center = np.linspace(x + a.mean(), x + b.mean(), h + 20)[:, None]
    offset = np.arange(x, x + w) - center
    mix = np.clip((len(a) + len(b)) / 4 + 0.5 - np.abs(offset), 0, 1)[:, :, None]
    region = field[y - 10 : y + h + 10, x : x + w]
    region[:] = region * (1 - mix) + color * mix
    return True


def _binding(rgb, page, mask, field):
    """Carry a narrow exposed stack of paper across a confirmed contact."""
    _, y, w, h = cv2.boundingRect(mask)
    if y < 20 or y + h + 20 > len(page) or w < 14 or h < 24:
        return
    rows = np.arange(y - 20, y + h + 20)
    edge = np.argmax(page[rows], axis=1)
    if edge.min() < 2 or edge.max() + 10 >= page.shape[1]:
        return
    cols = edge[:, None] + np.arange(10)
    strip = rgb[rows[:, None], cols]
    ends = np.stack((strip[:12], strip[-12:])).astype(np.float32)
    # Both sides must show a steady, neutral boundary next to pale paper.
    profile = np.median(ends, axis=1)
    light = profile.mean(axis=2)
    if (np.max(np.std(ends, axis=1).mean(axis=(1, 2))) > 23
            or np.min(light[:, :5]) < 80
            or np.max(np.ptp(profile[:, :5], axis=2)) > 40
            or np.any(light[:, 7:].mean(axis=1) < 188)
            or np.any(light[:, 7:].mean(axis=1) - light[:, :4].mean(axis=1) < 32)):
        return
    t = np.clip((rows - y + 10) / (h + 20), 0, 1)[:, None, None]
    band = np.clip((7 - np.arange(10)) / 3, 0, 1)[None, :, None]
    patch = field[rows[:, None], cols]
    field[rows[:, None], cols] = patch * (1 - band) + ((1 - t) * profile[0] + t * profile[1]) * band


def _match_margin(rgb, ycc, dist, page, detail, field, alpha):
    """Suppress contact shadows only where the surrounding paper is visible."""
    gray, cr, cb = cv2.split(ycc)
    paper = cv2.erode(page.astype(np.uint8), None, iterations=2) != 0 if page is not None else True
    ring = (dist > 9) & (dist < 30) & (detail < 12) & paper
    if np.count_nonzero(ring) < 60:
        return field, alpha
    # Keep the original local exposure when a cast shadow crosses the page
    # or side lighting leaves too little bright paper for a reliable fit.
    samples = ycc[ring]
    middle, light = np.percentile(samples[:, 0], (50, 72))
    if light < 160 or light - middle > 24:
        return field, alpha
    _, r, b = map(int, np.median(samples[samples[:, 0] >= light - 12], axis=0))
    if abs(r - 128) > 14 or abs(b - 128) > 14:
        return field, alpha
    neutral = cv2.inRange(ycc, (44, r - 9, b - 10), (255, r + 10, b + 10)) != 0
    valid = ring & neutral & (gray >= light - 14)
    if np.count_nonzero(valid) < 40:
        return field, alpha

    # Require a continuous neutral surround for a wide fade. Next to ink,
    # limit the extra correction to a few pixels of warm nail fringe.
    nail = (dist < 5) & (cr >= r) & (cr < r + 30) & (cb > b - 28) & (cb < b + 7)
    barrier = ((detail > 14) | ~(neutral | nail)) & (dist > 2.8) & paper
    safe = cv2.distanceTransform((~barrier).view(np.uint8), cv2.DIST_L2, 3)
    fill = _paper_field(rgb, valid, 14)
    deficit = cv2.subtract(cv2.cvtColor(fill, cv2.COLOR_RGB2GRAY), gray)
    if np.any(barrier & (dist < 24)):
        # A thin rule or character makes even a low contrast shadow
        # ambiguous. Only smooth, warm nail pixels may go past the old rim.
        prior = np.clip((alpha.astype(np.float32) - 22) / 92, 0, 1)
        fringes = nail & (cb < b - 5) & (detail < 10)
        opacity = np.clip((7 - dist) / 4, 0, 1) * np.maximum(prior, fringes)
        opacity *= np.clip((safe - 1) / 2, 0, 1)
        ratio = np.clip((safe - 1) / 6, 0, 1) * prior * .75
    else:
        ramp = np.clip((dist - 17) / 13, 0, 1)
        opacity = (1 - ramp * ramp * (3 - 2 * ramp)) * np.clip((safe - 4) / 6, 0, 1)
        ratio = np.clip((safe - 1) / 5, 0, 1)
    opacity *= np.clip((deficit.astype(np.float32) - 2) / 6, 0, 1) * paper
    improved = cv2.max(alpha, np.rint(255 * opacity).astype(np.uint8))
    return cv2.blendLinear(fill, field, ratio, 1 - ratio), improved


def _contact_fill(rgb, ycc, mask, page):
    # Estimate the exposed paper just beyond the contact shadow.
    gray, cr, cb = cv2.split(ycc)
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 10 or (max(w, h) < 20 and np.median(gray[mask > 0]) > 65):
        return
    mask[:] = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, None, iterations=5)
    mask[~page] = 0
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    inside = cv2.erode(page.view(np.uint8), None, iterations=3) != 0
    ring = inside & (dist > 4) & (dist < 18)
    if np.count_nonzero(ring) < 100:
        return
    lum = int(np.percentile(gray[ring], 75))
    red, blue = int(np.median(cr[ring])), int(np.median(cb[ring]))
    skin = ycc[mask > 0]
    if (
        lum < 64
        or abs(red - 128) > 16
        or abs(blue - 128) > 16
        or np.median(skin[:, 1]) < red + 5
        or np.std(skin[:, 0]) < 3.8
        or np.std(skin[:, 1]) < 1.15
        or np.median(skin[:, 0]) > lum - 12
    ):
        return
    detail = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, None, iterations=2)
    neutral = cv2.inRange(ycc, (max(0, lum - 36), red - 8, blue - 9), (255, red + 7, blue + 9)) > 0
    if np.mean(neutral[ring]) < 0.42:
        return
    close = (dist <= 4) & inside
    if np.sum(close & ((cr > 184) | (cb < 79) | (cb > 153))) >= 8:
        return
    if np.sum(close & (detail > 26) & (cr < 135) & (dist > 1)) >= 8:
        return
    crowded = np.count_nonzero(ring & (detail > 25)) > 0.075 * np.count_nonzero(ring)
    if _illustrated(ycc[ring], detail[ring]):
        return
    if crowded and np.count_nonzero((dist < 5) & (detail > 26) & (cr < 135) & inside) >= 5:
        return
    if np.count_nonzero(ring & (cr < 110)) > 0.025 * np.count_nonzero(ring):
        return
    # Avoid cutting a finger in two when a warm section was missed.
    stray = (cr > 144) & (cb < 125) & (dist > 3) & (dist < 12) & page
    if cv2.countNonZero(cv2.erode(stray.view(np.uint8), None)) > 45:
        return
    keep = (dist > 12) & (dist < 30) & inside & neutral & (detail < 12)
    if np.count_nonzero(keep) < 70:
        return
    # Extend over pale nails, not over neighbouring blue or neutral ink.
    pale = (dist < 9) & (cr > max(132, red + 5)) & (cb < min(126, blue - 4)) & page
    if np.any(pale):
        mask[pale] = 255
        mask[:] = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, None, iterations=3)
        mask[~page] = 0
        dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    # Blurred letters beside a small finger can share its warm hue.
    # Reject a busy rim even when none of those strokes is black.
    if max(w, h) < 29:
        rim = (dist > 0) & (dist <= 4) & inside
        if np.count_nonzero(rim & (detail > 14)) > 18:
            return
    keep &= (gray >= lum - 17) & (gray <= lum + 18)
    if cv2.countNonZero(keep.view(np.uint8)) < 40:
        return
    field = _paper_field(rgb, keep, 17)
    obstacle = (detail > 13) | (cr < red - 15) | (cr > red + 17) | (cb < blue - 17) | (cb > blue + 17)
    obstacle &= (dist > 4) & inside
    free = cv2.distanceTransform((~obstacle).view(np.uint8), cv2.DIST_L2, 3)
    ramp = np.clip((dist - 10) / 13, 0, 1)
    fade = (1 - ramp * ramp * (3 - 2 * ramp)) * np.clip((free - 17) / 5, 0, 1)
    alpha = np.where(dist <= 2.5, 1.0, fade) * page
    # Allow a short transition on crowded margins without reaching the ink.
    if crowded:
        alpha = np.maximum(alpha, np.clip((6.0 - dist) / 3.5, 0, 1) * page)
    # Match a cast shadow crossing the entire margin, where there are
    # enough samples of the same paper on its far side.
    samples = rgb[:, x + w + 7 : x + w + 52]
    if samples.shape[1] > 22:
        line = np.percentile(samples, 78, axis=1)
        lo = max(y - 10, 0)
        hi = min(len(rgb), y + h + 10)
        # Only a sustained step in paper brightness justifies a row model.
        part = line[lo:hi]
        if (
            np.max(np.abs(part - cv2.mean(rgb, mask=keep.view(np.uint8))[:3])) < 65
            and abs(np.median(part[:12, 1]) - np.median(part[-12:, 1])) > 29
        ):
            line = cv2.GaussianBlur(line, (1, 9), 2)
            field[:] = np.uint8(line[:, None])
    change = cv2.absdiff(gray, cv2.cvtColor(field, cv2.COLOR_RGB2GRAY))
    alpha *= 1.0 - np.clip((dist - 6) / 10, 0, 1) * np.clip((16.0 - change) / 12, 0, 1)
    # Do not propagate the shadow correction across a contrasting printed band.
    alpha[(dist > 3.5) & (change < 12)] *= np.clip((10.0 - dist[(dist > 3.5) & (change < 12)]) / 6, 0, 1)
    # Interpolate back from the unpainted rim. This keeps the contact from
    # turning into a bright cutout where neighbouring type limits the fade.
    known = (
        inside
        & (dist > 3)
        & (dist < 29)
        & (alpha < 0.62)
        & (detail < 15)
        & (abs(cr.astype(int) - red) < 13)
        & (abs(cb.astype(int) - blue) < 17)
    )
    delta = cv2.subtract(rgb, field, dtype=cv2.CV_32F)
    delta = cv2.copyTo(np.clip(delta, -62, 30), known.view(np.uint8))
    density = known.astype(np.float32)
    for i in (17, 9, 5):
        dims = (i, i)
        density = cv2.blur(density, dims)
        delta = cv2.blur(delta, dims)
    compensation = delta / (density[:, :, None] + 0.025)
    field = cv2.add(field, compensation, dtype=cv2.CV_8U)
    field, opacity = _match_margin(rgb, ycc, dist, page, detail, field, np.uint8(255 * alpha))
    rule = _rule(rgb, field, mask)
    return field, opacity, rule


def _ruled_contact(src, page, mask, prob):
    """Bridge an interrupted gutter rule from matching profiles on both sides."""
    _, y, w, h = cv2.boundingRect(mask)
    if (w > 34 or h < w * 1.6 or y < 24 or y + h + 24 > len(page)
            or src.size > 6_000_000 or cv2.mean(prob, mask=mask)[0] < .94):
        return
    H, W = src.shape[:2]
    scale = W / page.shape[1]
    gray, cr, cb = cv2.split(cv2.cvtColor(src, cv2.COLOR_RGB2YCrCb))
    # Sample at native resolution. A real narrow rule has a stable width
    # and position relative to the projected page edge above AND below.
    edge = np.argmax(page, axis=1)
    top, bottom = round(y * scale), round((y + h) * scale)
    yy = np.arange(top - round(21 * scale), bottom + round(21 * scale))
    if yy[0] < 0 or yy[-1] >= H:
        return
    start = edge[np.minimum((yy / scale).astype(int), len(page) - 1)]
    if start.min() < 4 or start.max() + w + 23 >= page.shape[1]:
        return
    ends = (yy < top - 7*scale) | (yy > bottom + 7*scale)
    cols = np.rint(start[ends] * scale).astype(int)[:, None] + np.arange(round(17*scale))
    profile = gray[yy[ends, None], cols].astype(float)
    profile[:, :int(2*scale) + 1] = 255
    valley = profile.argmin(axis=1)
    if not np.all((valley > 2*scale) & (valley < 12*scale)):
        return
    far = abs(np.arange(profile.shape[1]) - valley[:, None]) > 2*scale
    dip = np.min(np.where(far, profile, 255), axis=1) - profile.min(axis=1)
    if np.percentile(dip, 10) < 8:
        return
    xref = valley + cols[:, 0]
    slope, intercept = np.polyfit(yy[ends], xref, 1)
    rule = slope*yy + intercept
    if np.percentile(abs(xref - rule[ends]), 98) > 1.4:
        return
    # Reject a second line, isolated character, coloured tab or formula.
    rows = yy[:, None]
    dist = np.arange(W) - rule[:, None]
    side = np.rint(start[ends]*scale).astype(int)[:, None] + np.arange(-round(4*scale), round(2*scale))
    rises = np.diff(gray[yy[ends,None], side].astype(float), axis=1)
    edge_pts = side[:, 0] + rises.argmax(axis=1) + 1
    if np.percentile(rises.max(axis=1), 10) < 15:
        return
    projected = np.polyval(np.polyfit(yy[ends], edge_pts, 1), yy)
    if np.percentile(abs(projected[ends] - edge_pts), 95) > 2:
        return
    left = projected[:, None] + .6
    right = start[:, None]*scale + (w+15)*scale
    area = (np.arange(W) > left-1) & (np.arange(W) < right)
    detail = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, None, iterations=2)
    warm = (cr[yy] >= 136) & (cr[yy] <= 178) & (cb[yy] >= 87) & (cb[yy] <= 126)
    check = area & (np.arange(W) >= left + 1.5*scale)
    if (np.any(check & ((cr[yy] < 116) | (cr[yy] > 180) | (cb[yy] > 138) | (cb[yy] < 85)))
            or np.any(check & (gray[yy] < 16))
            or np.any(check & (detail[yy] > 64) & (abs(dist) > 1.4*scale))
            or np.any(check & ~warm & (abs(dist) > 1.4*scale)
                      & ((detail[yy] > 22) | (gray[yy] < 51)))):
        return
    # Align the two clear gutter profiles before interpolating. Stop on
    # the paper side of the page boundary, leaving all off-page skin alone.
    centres = np.rint(rule).astype(int)
    offset = np.arange(-round(12*scale), round((w+16)*scale))
    coords = np.clip(centres[ends, None] + offset, 0, W-1)
    samples = src[yy[ends, None], coords]
    before = np.median(samples[yy[ends] < top], axis=0)
    after = np.median(samples[yy[ends] > bottom], axis=0)
    t = np.clip((rows-top+6*scale)/(bottom-top+12*scale), 0., 1.)[..., None]
    fill = (1-t)*before + t*after
    native = cv2.resize(mask, (W,H))
    distance = cv2.distanceTransform(255-native, cv2.DIST_L2, 3)[yy] / scale
    fade = np.clip((16 - distance) / 9, 0, 1) * area
    fade *= np.clip((np.minimum(rows-yy[0],yy[-1]-rows)/scale - 6)/9, 0, 1)
    fade *= np.clip(np.arange(W) - left + 1., 0, 1)
    iy, ix = np.nonzero(fade > 0)
    pos = np.clip(ix - rule[iy] - offset[0], 0, len(offset)-2)
    i = pos.astype(int)
    target = fill[iy, i] + (pos-i)[:, None]*(fill[iy, i+1]-fill[iy, i])
    values = src[yy[iy], ix]
    return yy[iy], ix, np.rint(values + fade[iy, ix, None] * (target - values))


def _sliver(patch, prob):
    """Estimate paper behind a shallow, cropped finger and its soft shadow."""
    h, w = prob.shape
    sy, sx = patch.shape[0] / h, patch.shape[1] / w
    ycc = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
    lum, cr, cb = cv2.split(ycc)
    tone = np.median(ycc[:, round(36*sx):], axis=(0, 1))
    if not (100 <= tone[0] and abs(tone[1]-128) < 13 and abs(tone[2]-128) < 14):
        return
    skin = (cr >= tone[1]+8) & (cr <= 174) & (cb >= 88) & (cb <= tone[2]+1)
    seed = skin & (cv2.resize(prob, patch.shape[1::-1]) > .76)
    _, y, depth, height = cv2.boundingRect(np.uint8(seed))
    if (height < 14*sy or depth > 13*sx or height < 2.4*depth
            or np.mean(seed[y:y+height, :max(1,round(sx))]) < .65
            or np.median(lum[seed]) > tone[0]-32 or np.std(cr[seed]) < 2):
        return
    if np.any(skin[:, round(16*sx):]):
        return
    detail = cv2.morphologyEx(lum, cv2.MORPH_BLACKHAT, None, iterations=2)
    # A cutoff near the ends of the contact preserves the closest printed
    # rows, even if they share the same ochre tint as the paper.
    bad = (detail > 18) | (lum < 38) | (cr < tone[1]-6) | (cb > tone[2]+6) | (cb < tone[2]-14)
    bad |= (cr > tone[1]+8) & ~skin
    rows = np.flatnonzero(bad.any(1))
    if np.any((rows >= y) & (rows < y+height)):
        return
    start = int(max(np.max(rows[rows < y], initial=-1)+1, y-round(13*sy)))
    end = int(min(np.min(rows[rows >= y+height], initial=len(lum)), y+height+round(13*sy)))
    band = np.s_[start:end]
    ref = patch[band, round(36*sx):]
    if np.max(np.std(ref.astype(float), axis=1)) > 13:
        return
    level = np.median(ref, axis=1)
    level = cv2.GaussianBlur(level, (1, 0), 4*sy)
    # Feather through the paper, only up to the first detected stroke.
    left = np.arange(patch.shape[1])/sx
    ramp = np.clip((left-11)/26, 0, 1)
    alpha = 1 - ramp*ramp*(3-2*ramp)
    line = np.arange(start,end)
    along = np.ones(len(line))
    if start > 0:
        along *= np.clip((line - start - 3*sy) / (2*sy), 0, 1)
    if end < len(lum):
        along *= np.clip((end - line - 1 - 3*sy) / (2*sy), 0, 1)
    if np.mean(along[y-start:y+height-start]) < .90:
        return
    out = patch.copy()
    out[band] = np.rint(patch[band] + (level[:,None] - patch[band]) * (along[:,None]*alpha)[...,None])
    return out


def _thin_margin(rgb, prob):
    for k in range(4):
        heat = np.rot90(prob, k)
        # Require continuous, confident contact with the image edge.
        span = cv2.findContours(np.uint8(heat[:, :1] > .79), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in span:
            _, y, _, height = cv2.boundingRect(c)
            if not 18 <= height <= 96:
                continue
            a, b = max(y-22, 0), min(y+height+22, len(heat))
            if np.max(heat[a:b, 30:48]) >= .4:
                continue
            image = np.rot90(rgb, k)
            sy, sx = image.shape[0]/heat.shape[0], image.shape[1]/heat.shape[1]
            roi = np.s_[round(a*sy):round(b*sy), :round(48*sx)]
            fill = _sliver(image[roi], heat[a:b, :48])
            if fill is None:
                continue
            dst = rgb.copy()
            np.rot90(dst, k)[roi] = fill
            local = np.zeros(prob.shape, np.uint8)
            np.rot90(local, k)[a:b, :24] = 1
            x, y, w, h = cv2.boundingRect(local)
            H, W = prob.shape
            return dst, [round(v,5) for v in (x/W, y/H, (x+w)/W, (y+h)/H)]
    return rgb, None


def _edge_repairs(rgb, small, ycc, prob, regions):
    """Repair only the portion projected onto a verified blank paper margin."""
    result = rgb
    h, w = small.shape[:2]
    height, width = rgb.shape[:2]
    if prob is None or cv2.minMaxLoc(prob)[1] < 0.70:
        return result
    for (left, top), mask, page, k in _contacts(ycc, prob):
        x, y, rw, rh = cv2.boundingRect(mask)
        # Crop before measuring the paper, the shadow and native strokes.
        cut = np.s_[max(0, y - 60) : y + rh + 60, max(0, x - 60) : x + rw + 60]
        mask, page = mask[cut], page[cut]
        x0, y0 = left + cut[1].start, top + cut[0].start
        x1, y1 = x0 + mask.shape[1], y0 + mask.shape[0]
        roi = np.s_[y0:y1, x0:x1]
        view = [np.rot90(a, k).copy() for a in (small[roi], ycc[roi], mask, page)]
        patch = _contact_fill(*view)
        if patch is None:
            continue
        field, alpha, rule = patch
        field, alpha = np.rot90(field, -k), np.rot90(alpha, -k)
        a, b = round(x0 * width / w), round(x1 * width / w)
        c, d = round(y0 * height / h), round(y1 * height / h)
        size = b - a, d - c
        src = rgb[c:d, a:b]
        corrected = _ruled_contact(*(np.rot90(arr, k) for arr in (src, page, mask, prob[roi])))
        box = [round(v, 5) for v in ((left + x) / w, (top + y) / h, (left + x + rw) / w, (top + y + rh) / h)]
        if corrected is not None:
            if result is rgb:
                result = rgb.copy()
            iy, ix, values = corrected
            np.rot90(result[c:d, a:b], k)[iy, ix] = values
            regions.append(dict(box=box, action="removed", reason="纸边细线", segmented=True))
            continue
        native = cv2.cvtColor(src, cv2.COLOR_RGB2YCrCb)
        detail = cv2.morphologyEx(native[:, :, 0], cv2.MORPH_BLACKHAT, None, iterations=2)
        ink = cv2.inRange(native, (12, 137, 82), (255, 180, 131)) == 0
        if rule:
            # The shadow of a finger crossing the verified blue border can
            # also be blue. Keep any competing strokes beyond that border.
            depth = cv2.distanceTransform(page.view(np.uint8), cv2.DIST_L2, 3)
            ink &= (
                (cv2.resize(depth, size) > 14)
                | (detail > 105)
                | (native[:, :, 0] < 48)
                | (native[:, :, 2] < 131)
            )
        alpha = cv2.resize(alpha, size)
        core = cv2.resize(mask, size) > 0
        if np.count_nonzero(ink & (detail > 58) & (alpha > 128)) >= 3:
            # A sharp stroke in the feathered surround may be separated
            # from the fingertip. Fade to zero before approaching any ink.
            step = max(1., width / w)
            if (rule or cv2.mean(prob[roi], mask=mask)[0] < .87
                    or cv2.boundingRect(np.rot90(mask, k))[0] < 12):
                continue
            obstacle = ink & (detail > 30)
            free = cv2.distanceTransform((~obstacle).view(np.uint8), cv2.DIST_L2, 3) / step
            if not core.any() or free[core].min() < .9:
                continue
            distance = cv2.distanceTransform((~core).view(np.uint8), cv2.DIST_L2, 3) / step
            clear = np.clip((free - 2) / 2, 0, 1)
            halo = np.clip((free - 8) / 7, 0, 1)
            fade = np.clip((1.4 - distance) / 1.4, 0, 1)
            alpha = np.uint8(alpha * clear * np.maximum(halo, fade))
            if not alpha.any():
                continue
        # Leave a small buffer around hairlines, minus signs and punctuation.
        thin = np.uint8(ink & (detail > 17))
        # Ignore isolated low-contrast compression noise on the nail rim.
        # Keep connected strokes, dark punctuation and even tiny hard edges.
        near = cv2.boxFilter(thin, cv2.CV_16U, (7, 7), normalize=False)
        thin[(near < 9) & (detail < 40) & (native[:, :, 0] > 108) & ~core] = 0
        guard = cv2.dilate(thin, None, iterations=2)
        if np.count_nonzero((guard != 0) & core) > (0.05 if rule else 0.035) * np.count_nonzero(core):
            continue
        alpha[guard != 0] = 0
        if result is rgb:
            result = rgb.copy()
        dst = result[c:d, a:b]
        cv2.blendLinear(
            cv2.resize(field, size), dst, alpha.astype(np.float32), (255 - alpha).astype(np.float32), dst=dst
        )
        regions.append(dict(box=box, action="removed", reason="纸边内侧", segmented=True))
    return result


def _illustrated(paper, detail):
    # A printed outline next to a warm, multicoloured area may imitate a
    # page edge. A uniformly warm cast alone is common on real paper.
    if np.mean(detail > 14) <= .06:
        return False
    chroma = paper[:, 1:]
    return np.max(abs(np.median(chroma, axis=0) - 128)) >= 10 and (
        np.ptp(np.percentile(chroma, [10, 90], axis=0), axis=0).max() >= 10
    )


def _paper_fill(rgb, ycc, mask, depth, learned, page=None, retry=0.):
    """Fit the local paper colour from an annulus outside the contact area."""
    outer = cv2.dilate(mask, None, iterations=8)
    # A saturated pencil can cross the palm and enter the adjacent paper.
    # Reject the whole edit instead of leaving a disconnected pen tip.
    colour = (ycc[:, :, 2] < 78) | (ycc[:, :, 2] > 169) | (ycc[:, :, 1] > 184)
    if np.count_nonzero(colour & (outer != 0)) >= 12:
        return None
    # The inner rim can include the object's own shadow and JPEG fringes.
    ring = (outer > 0) & (cv2.dilate(mask, None, iterations=3) == 0)
    if page is not None:
        paper_side = cv2.erode(page.astype(np.uint8), None, iterations=6) != 0
        ring &= paper_side
    paper = ycc[ring]
    if len(paper) < 48:
        return None
    luma, cr, cb = np.median(paper, axis=0)
    if luma < (68 if retry>.93 else 78) or abs(cr-128) > 17 or abs(cb-128) > 22:
        return None
    # Abort if text strokes or saturated diagrams approach the mask.
    gray = ycc[:, :, 0]
    strokes = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, None, iterations=2)
    if _illustrated(paper, strokes[ring]):
        return None
    ink = ((strokes > 23) | (gray < luma-48) |
           (cv2.inRange(ycc, (0, int(cr)-14, int(cb)-15), (255, int(cr)+14, int(cb)+15)) == 0))
    # Smooth contact shadows on light paper can occupy a large part of
    # the rim. Keep the strict limit whenever any stroke is present.
    limit = .22 if learned else .04
    if retry > .94 and luma > 200 and not np.any((strokes > 18) & ring):
        limit = .32
    if (np.count_nonzero((strokes > 23) & ring) > (.04 if learned else .025)*len(paper)
            or np.count_nonzero(ink & ring) > limit*len(paper)):
        return None
    # Interior highlights can be nails. A printed line through the mask or
    # a flat fill is more likely a chart than a finger.
    inside = cv2.erode(mask, None, iterations=2) != 0
    if page is not None:
        inside &= page
    values = ycc[inside]
    if (len(values) < 10 or values[:, 1].std() < (1.5 if learned else 2) or np.median(values[:, 1]) < cr+4
            or values[:, 0].std() < 4):
        return None
    if learned and (np.median(values[:, 0]) > luma-16 or np.median(values[:, 1]) < cr+7):
        return None
    if np.count_nonzero(inside & (strokes > 28) & (ycc[:, :, 1] < cr+1)) >= 3:
        return None
    # Estimate the paper beyond the contact shadow. Nearby samples locate
    # the edge but are poor colour references for a curved or side-lit page.
    spread = min(24, max(16, depth//2))
    distance = cv2.distanceTransform(255-mask, cv2.DIST_L2, 3)
    # Relative stroke density alone can miss a small operator beside a
    # large palm. A second warm patch may be an unsegmented nail or an
    # illustration. In both cases a partial fill would be misleading.
    nearby = (distance > 0) & (distance <= 10)
    if page is not None:
        nearby &= paper_side
    if np.count_nonzero(nearby & (strokes > 65)) >= 5:
        return None
    warm = nearby & (distance > 3) & (ycc[:,:,1] > 146) & (ycc[:,:,2] < 124)
    if cv2.countNonZero(cv2.erode(warm.view(np.uint8), None, iterations=2)) >= 8:
        return None
    neutral = cv2.inRange(ycc, (max(50,int(luma)-48),int(cr)-9,int(cb)-10),
                          (255,int(cr)+8,int(cb)+10))
    keep = (neutral != 0) & (strokes < 13) & (distance > 6) & (distance < spread+7)
    if page is not None:
        keep &= paper_side
    if np.count_nonzero(keep) < 30:
        keep = ring & ~ink
    light = np.percentile(gray[keep], 72)
    keep &= gray >= light-38
    if np.count_nonzero(keep) < 12:
        return None
    fill = _paper_field(rgb, keep, spread)
    # Feather on blank paper only. A nearby thin rule, character or colour
    # change limits the blend even when local contrast is weak.
    edges = ((strokes > 11) | (cv2.inRange(ycc, (45,int(cr)-12,int(cb)-13),
             (255,int(cr)+12,int(cb)+13)) == 0)) & (distance > 4)
    if page is not None:
        edges &= page
    safe = cv2.distanceTransform((~edges).view(np.uint8), cv2.DIST_L2, 3)
    ramp = np.clip((distance-4)/(spread-4),0,1)
    fade = (1-ramp*ramp*(3-2*ramp))*np.clip((safe-10)/6,0,1)
    # Use the original narrow transition near symbols or the outside of
    # the sheet. Stronger gradients in this zone veto the whole edit.
    target_gray = cv2.cvtColor(fill, cv2.COLOR_RGB2GRAY)
    shadow = gray.astype(np.int16)+22 < target_gray
    feather = cv2.GaussianBlur(cv2.dilate(mask,None), (5,5), 1.05)
    rim = cv2.GaussianBlur(cv2.dilate(mask,None,iterations=2), (5,5), .85)
    core = np.where(shadow, rim, feather) if learned else rim
    # Leave faint variations in the paper alone. Subtract the noise floor
    # continuously so the new outer boundary cannot form another contour.
    contrast = cv2.max(cv2.absdiff(gray, target_gray),1)
    fade = np.clip(fade - np.clip((distance-3)*2,0,6)/contrast,0,1)
    # Under grazing light the outer ring may be darker on one side. Match
    # that side locally as the fill approaches the undisturbed paper.
    near = (neutral!=0) & (distance>3) & (strokes<13)
    if page is not None:
        near &= cv2.erode(page.astype(np.uint8),None,iterations=3)!=0
    value = cv2.subtract(rgb,fill,dtype=cv2.CV_32F)
    value = cv2.blur(cv2.copyTo(value,near.view(np.uint8)), (15,15))
    density = cv2.blur(near.astype(np.float32),(15,15))
    mix = (1-fade)/(density+.13)
    fill = cv2.add(fill,value*mix[:,:,None],dtype=cv2.CV_8U)
    alpha = cv2.max(core, np.uint8(fade * 255))
    if learned:
        fill, alpha = _match_margin(rgb, ycc, distance, page, strokes, fill, alpha)
    return fill, core, alpha


def _refine_fingers(rgb, small, ycc, prob):
    """Fill only warm skin inside a predicted intersection with a blank margin."""
    if prob is None or cv2.minMaxLoc(prob)[1] < 0.7:
        return rgb, None
    heat = paper_overlap(small, prob)
    if heat is None:
        return rgb, None
    h, w = prob.shape
    contours, _ = cv2.findContours(
        cv2.compare(heat, 0.44, cv2.CMP_GT), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        x, y, a, b = cv2.boundingRect(c)
        if (
            min(a, b) < 10
            or a * b > 0.08 * w * h
            or min(x / w, y / h, 1 - (x + a) / w, 1 - (y + b) / h) > 0.14
            or cv2.contourArea(c) < 0.0016 * w * h
        ):
            continue
        k = int(np.argmin((x, y, w - x - a, h - y - b)))
        left, top = max(0, x - 74), max(0, y - 74)
        right, bottom = min(w, x + a + 74), min(h, y + b + 74)
        roi = np.s_[top:bottom, left:right]
        matte = np.zeros((bottom - top, right - left), np.uint8)
        cv2.drawContours(matte, [c], 0, 255, -1, offset=(-left, -top))
        if cv2.mean(heat[roi], mask=matte)[0] < 0.76 or cv2.mean(prob[roi], mask=matte)[0] < 0.42:
            continue
        if max(a, b) > 89:
            break
        m = matte > 0
        cr = ycc[roi][:, :, 1]
        if np.mean(cr[m] > 168) > 0.10:
            continue
        # Use skin outside the mask to orient the approach near page corners.
        expanded = cv2.dilate(matte, np.ones((25, 25), np.uint8))
        skin = (prob[roi] > 0.58) & (~m) & (expanded > 0)
        iy, ix = np.nonzero(skin)
        if len(ix) > 60:
            dx = np.mean(ix) - (x - left + a * 0.5)
            dy = np.mean(iy) - (y - top + b * 0.5)
            if max(abs(dx), abs(dy)) > 0.35 * min(a, b):
                k = int(np.argmax([-dx, -dy, dx, dy]))
        side = _page_side(np.rot90(ycc[roi], k), np.rot90(matte, k), contact=True)
        if side is None and (x, y, w - x - a, h - y - b)[k] > 6:
            continue
        page = np.rot90(side, -k) if side is not None else np.ones_like(matte, bool)
        # At a cropped corner the cast shadow extends along the sheet.
        dx, dy = min(x, w - x - a), min(y, h - y - b)
        corner = side is None and min(dx, dy) == 0 and max(dx, dy) <= 25
        px = 72 if corner and dy == 0 else 25
        py = 72 if corner and dx == 0 else 25
        x0, y0 = max(0, x - left - px), max(0, y - top - py)
        x1, y1 = x + a - left + px, y + b - top + py
        matte = matte[y0:y1, x0:x1]
        page = page[y0:y1, x0:x1]
        left += x0
        top += y0
        right = left + matte.shape[1]
        bottom = top + matte.shape[0]
        roi = np.s_[top:bottom, left:right]
        if cv2.countNonZero(matte) < 0.45 * np.count_nonzero(m):
            continue
        fit = _overlap_field(small[roi], ycc[roi], matte, page, max(8, min(a, b) // 2))
        if fit is None:
            continue
        field, tone = fit
        A, B = round(left * rgb.shape[1] / w), round(right * rgb.shape[1] / w)
        T, U = round(top * rgb.shape[0] / h), round(bottom * rgb.shape[0] / h)
        patch = rgb[T:U, A:B]
        repair = _feather_overlap(patch, matte, page, heat[roi], field, tone, rgb.shape[1] / w)
        if repair is None and corner:
            repair = _corner_shadow(patch, matte, prob[roi], tone, dx == x, dy == y)
        if repair is None:
            continue
        dst = rgb.copy()
        dst[T:U, A:B] = repair
        return dst, [round(v, 5) for v in (x / w, y / h, (x + a) / w, (y + b) / h)]
    return rgb, None


def _corner_shadow(patch, matte, prob, tone, left, top):
    """Recover a dark fingertip only on uninterrupted, unprinted paper."""
    distance = cv2.distanceTransform(255 - matte, cv2.DIST_L2, 3)
    size = patch.shape[1::-1]
    gray, cr, cb = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb))
    dist = cv2.resize(distance, size)
    warm = (cr >= tone[1] + 6) & (cr <= 180) & (cb > 86) & (cb < 128)
    skin = warm & (cv2.resize(prob, size) > .5)
    if np.mean(skin[dist <= 1]) < .78 or not np.any(skin & (gray < 35)):
        return
    # A dark crease is admissible only on warm skin. Check the native
    # pixels before lifting a shadow, including hairlines and punctuation.
    detail = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, None, iterations=2)
    if np.any((gray < 82) & ~skin) or np.any(detail > np.where(skin, 42, 18)):
        return
    paper = (np.abs(cr - tone[1]) < 11) & (np.abs(cb - tone[2]) < 12)
    if np.any(~(paper | skin | (warm & (dist < 6)))):
        return
    samples = (dist > 10) & paper & (gray >= tone[0] - 6)
    if np.mean(samples) < .15:
        return
    # Bring the dark corner up to the surrounding paper. Blend back at
    # the outside of the patch without a seam across the sheet.
    level = np.median(patch[samples], axis=0)
    h, w = matte.shape
    x, y = np.arange(w), np.arange(h)
    edge = np.minimum(x[::-1] if left else x, (y[::-1] if top else y)[:, None])
    ramp = np.clip(1 - cv2.resize(edge.astype(np.float32), size) / 24, 0, 1)
    alpha = (1 - ramp * ramp * (3 - 2 * ramp))[:, :, None]
    return np.rint(patch + (level - patch) * alpha).astype(np.uint8)


def _overlap_field(small, ycc, matte, page, spread):
    """Fit the local paper field, rejecting flat graphics and colored borders."""
    luma, cr, cb = cv2.split(ycc)
    on = matte > 0
    if np.mean(cr[on]) < 136 or np.mean(cb[on]) > 128 or np.mean(luma[on]) < 72:
        return None
    dist = cv2.distanceTransform(255 - matte, cv2.DIST_L2, 3)
    ring = (dist >= 3) & (dist <= 16) & page
    vivid = (cr < 115) | (cb > 138) | (cb < 83) | (cr > 175)
    if not ring.any() or np.mean(vivid[ring]) > 0.04:
        return None
    if np.mean(vivid[on]) > 0.12:
        return None
    core = cv2.erode(matte, None, iterations=2) != 0
    if not core.any() or np.ptp(np.percentile(cr[core], [15, 85])) < 3:
        return None
    if np.std(luma[on]) > 42 or np.mean(cr[on] > 162) > 0.4:
        return None
    paper = ring & (abs(cr.astype("i2") - 128) < 12) & (abs(cb.astype("i2") - 128) < 16) & (luma > 120)
    if np.count_nonzero(paper) < max(100, 0.64 * np.count_nonzero(ring)):
        return None
    # Estimate paper from uninterrupted patches, excluding borders and ink.
    blank = cv2.erode(paper.astype("uint8"), None) != 0
    if np.count_nonzero(blank) < 45:
        return None
    tone = np.median(ycc[blank], axis=0)
    if (
        tone[2] < 122
        or tone[1] > 134
        or tone[0] < np.mean(luma[on]) + 14
        or tone[1] > np.mean(cr[on]) - 7
    ):
        return None
    return _paper_field(small, blank, spread), tone


def _feather_overlap(patch, matte, page, heat, field, tone, s):
    """Preserve individual glyphs and thin rules at the native resolution."""
    size = patch.shape[1::-1]
    gl, red, blue = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb))
    # Native image guard for dark print, punctuation, colored rules and diagrams.
    detail = cv2.morphologyEx(gl, cv2.MORPH_BLACKHAT, None, iterations=2)
    shade = (red > tone[1] + 5) & (red < 191) & (blue < 134) & (blue > 84) & (gl >= 33)
    ink = ((detail > 22) & ~shade) | (gl < 38) | (blue > 140) | (red > 190) | (red < 112) | (blue < 80)
    page_native = cv2.resize(page.view(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    ink &= page_native
    # Ignore warm creases safely within an opaque central part of a thumb.
    coverage = cv2.resize(heat, size)
    inner = coverage > 0.9
    ink[inner & (red > 139) & (red < 183) & (gl > 36) & (blue > 85) & (blue < 128) & (detail < 45)] = (
        False
    )
    keep = cv2.distanceTransform((~ink).astype("uint8"), cv2.DIST_L2, 3)
    inside = cv2.resize(matte, size) > 127
    if np.mean(ink[inside]) > 0.024 or np.mean(shade[inside]) < 0.5:
        return None
    # Remain conservative on the side facing the hand; feather up to the native skin edge.
    near = cv2.distanceTransform((~inside).astype("uint8"), cv2.DIST_L2, 3) / s
    if np.count_nonzero((gl < 35) & (near < 1) & page_native) >= 3:
        return None
    alpha = np.clip((8 - near) / 4.0, 0, 1)
    bypass = shade & (coverage > 0.70) & (detail < 46)
    alpha *= np.where(bypass, np.clip(keep - 0.35, 0, 1), np.clip((keep / s - 3.4) / 2.6, 0, 1))
    alpha[~page_native] = 0
    if np.mean(alpha[inside]) < 0.70:
        return None
    fill = cv2.resize(field, size)
    # Feather the transition over real paper, never re-level unaffected margins.
    alpha *= np.maximum(
        np.clip((gl.astype("f") - tone[0]) / -20.0, 0, 1),
        np.maximum(np.clip(coverage * 1.8, 0, 1), shade),
    )
    alpha[(~shade) & (coverage < 0.3) & (gl >= tone[0] - 15)] = 0
    # Close isolated warm pinholes inside a confirmed fingertip. Exclude
    # neutral ink, printed strokes and the transition at the page boundary.
    warm = (red > 140) & (red < 179) & (blue > 91) & (blue < 127)
    hole = (coverage > 0.8) & page_native & warm & (gl > 19) & (detail < 64)
    support = cv2.blur(alpha, (9, 9))
    alpha[hole & (support > 0.65)] = 1
    return cv2.blendLinear(fill, patch, alpha, 1 - alpha)


def remove_fingers(rgb):
    """Return RGB uint8 and JSON-safe boxes in the supplied page's coordinates."""
    regions = []
    info = dict(applied=False, removed=0, review=0, regions=regions, warnings=[])
    height, width = rgb.shape[:2]
    scale = min(1.0, 512 / max(height, width))
    if min(height, width) * scale < 96:
        return rgb, info
    small = cv2.resize(rgb, None, fx=scale, fy=scale) if scale < 1 else rgb
    ycc = cv2.cvtColor(small, cv2.COLOR_RGB2YCrCb)
    h, w = small.shape[:2]
    prob = predict(small)
    info["model"] = "finger-seg" if prob is not None else "chroma"
    result = _edge_repairs(rgb, small, ycc, prob, regions)
    projected = len(regions)
    info["removed"] = projected
    for contour, (x, y, rw, rh), depth, learned, retry in _proposals(ycc, prob, regions):
        box = [round(z, 5) for z in (x/w, y/h, (x+rw)/w, (y+rh)/h)]
        # Keep separate hands visible to reviewers. Avoid painting across
        # an edge already verified above, or painting over another hand's ink.
        if projected:
            if any(min(c, box[2]) > max(a, box[0]) and min(d, box[3]) > max(b, box[1])
                   for a,b,c,d in (r["box"] for r in regions[:projected])):
                continue
            if not learned:
                continue
            retry = -1.
        fill = None
        if retry >= 0 and depth <= min(w, h)*(.51 if learned else .25) and max(rw, rh) <= min(w, h)*.60:
            palm = learned and max(rw,rh) > .145*min(h,w) and depth >= 24
            pad = 92 if palm else 31
            x0, x1 = max(0, x-pad), min(w, x+rw+pad)
            y0, y1 = max(0, y-pad), min(h, y+rh+pad)
            mask = np.zeros((y1-y0, x1-x0), np.uint8)
            cv2.drawContours(mask, [contour], 0, 255, -1, offset=(-x0, -y0))
            area = ycc[y0:y1, x0:x1]
            page = None
            if palm:
                k = int(np.argmin((x, y, w-x-rw, h-y-rh)))
                side = _page_side(np.rot90(area,k), np.rot90(mask,k))
                if side is not None:
                    page = np.rot90(side,-k)
                # Look far enough for a reliable page edge, then limit all
                # filling and native-resolution work to the actual finger.
                mx, my, mw, mh = cv2.boundingRect(mask)
                roi = np.s_[max(0,my-31):my+mh+31, max(0,mx-31):mx+mw+31]
                mask, area = mask[roi], area[roi]
                if page is not None:
                    page = page[roi]
                x0, y0 = x0+roi[1].start, y0+roi[0].start
                x1, y1 = x0+mask.shape[1], y0+mask.shape[0]
            # A sliver that remains after clipping to a coloured border
            # cannot give a reliable estimate of either skin or paper.
            minimum = .08 if retry > .92 else .20
            fragment = retry and page is not None and cv2.countNonZero(mask) < minimum * cv2.contourArea(contour)
            if not fragment and (not palm or page is not None or min(rw,rh) < .26*min(w,h)):
                fill = _paper_fill(small[y0:y1, x0:x1], area, mask, depth, learned, page, retry)
        if fill is not None:
            a, b = round(x0*width/w), round(x1*width/w)
            c, d = round(y0*height/h), round(y1*height/h)
            size = (b-a, d-c)
            fill, core, alpha = fill
            if page is not None:
                _binding(*(np.rot90(v, k) for v in (small[y0:y1, x0:x1], page, mask, fill)))
                alpha[~page] = 0
                core[~page] = 0
            alpha = cv2.resize(alpha, size)
            # Recheck at native resolution so a thin printed line cannot
            # vanish between samples of the reduced detection image.
            src = rgb[c:d, a:b]
            gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
            detail = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, None, iterations=2)
            strong = (cv2.resize(core,size) > 0) & (detail > 65)
            if learned:
                # A crease within a warm finger can be dark. Ink that loses
                # its skin chroma or has a saturated hue must stay untouched.
                chroma = cv2.cvtColor(src, cv2.COLOR_RGB2YCrCb)
                non_skin = cv2.inRange(chroma, (15, 139, 83), (255, 176, 130)) == 0
                strong &= non_skin
            else:
                non_skin = True
            protect = (detail > 18) & non_skin
            if retry > .92 and page is not None:
                # Smooth only shallow, warm creases inside a confirmed tip.
                crease = cv2.inRange(chroma, (64, 134, 95), (244, 150, 127))
                protect[(crease != 0) & (detail < 52) & (cv2.resize(mask, size) > 0)] = False
            alpha[cv2.dilate(np.uint8(protect),None) != 0] = 0
            if np.count_nonzero(strong) >= 3 or not alpha.any():
                fill = None
        if retry:
            # A fingertip can belong to a smaller proposal already marked
            # for review. Use the new contour instead of a duplicate alert.
            for item in regions[:]:
                if item["action"] != "review":
                    continue
                left,top,right,bottom=item["box"]
                dx=min(right,box[2])-max(left,box[0])
                dy=min(bottom,box[3])-max(top,box[1])
                if dx>0 and dy>0 and dx*dy >= .68*(right-left)*(bottom-top):
                    regions.remove(item)
                    info["review"] -= 1
        if fill is None:
            regions.append(dict(box=box, action="review", reason="附近可能有图文或遮挡较大"))
            info["review"] += 1
            continue
        patch = cv2.resize(fill, size)
        if result is rgb:
            result = rgb.copy()
        dst = result[c:d, a:b]
        cv2.blendLinear(patch, dst, alpha.astype(np.float32),
                        (255-alpha).astype(np.float32), dst=dst)
        regions.append(dict(box=box, action="removed", reason="空白页边", segmented=learned))
        info["removed"] += 1
    if not info["removed"]:
        result, box = _refine_fingers(rgb, small, ycc, prob)
        refined = box is not None
        if not refined and prob is not None and info["review"]:
            result, box = _thin_margin(rgb, prob)
        if box is not None:
            # Remove duplicate warnings for this tip, keep unrelated hand alerts.
            x, y, r, b = box
            regions[:] = [row for row in regions if not (
                row["box"][0] < r and row["box"][2] > x and row["box"][1] < b and row["box"][3] > y)]
            info["review"] = len(regions)
            regions.append(dict(box=box, action="removed", reason="纸面指尖", segmented=True))
            info["removed"] = projected = 1
            if refined:
                info["model"] = "finger-seg+refine"
    info["applied"] = bool(info["removed"])
    if projected:
        info["warnings"].append("仅清理伸进空白纸面的部分，纸外手指会保留。请检查纸边、阴影和图文。")
    if info["review"]:
        info["warnings"].append("页边疑似有手指遮挡，已保留该处。请对照原图，遮住文字时建议重拍。")
    return result, info
