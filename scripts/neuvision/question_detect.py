"""Candidate question regions from whitespace, punctuation and repeated layout.

No OCR, classification of wrong answers or external model. Geometries are
normalized on the supplied, already rectified and preferably cleaned page.
"""
import cv2
import numpy as np


def _spans(mask):
    return np.flatnonzero(np.diff(np.pad(mask.astype(np.int8), 1))).reshape(-1, 2)


def _components(rgb):
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 27)
    cv2.bitwise_and(binary, cv2.compare(gray, 200, cv2.CMP_LT), dst=binary)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(binary, 8)
    x, y, width, height, area = stats.T
    # Estimate a typical glyph height, ignoring page borders, table lines
    # and large illustrations. Keep tiny punctuation separately for anchors.
    valid = ((height >= 5) & (height <= 40) & (width > 1) & (width < 62) &
             (area >= 7) & (x > w*.04) & (x < w*.94) & (y > h*.028) & (y < h*.96))
    if valid.sum() < 5:
        return None
    unit = max(7, round(np.percentile(height[valid], 72)))
    body = ((height >= unit*.4) & (height < unit*2.2) & (width < unit*4) &
            (area >= unit*.55) & (x > .018*w) & (x < .99*w) &
            (y > .007*h) & (y < .985*h))
    mask = np.where(body, 255, 0).astype('uint8')[labels]
    return mask, unit, (x, y, width, height, area, centers, body)


def _columns(mask, unit):
    h, w = mask.shape
    # Search for a sustained gutter. Unlike a column of answer blanks, it
    # must separate substantial text on both sides over much of the page.
    strip = mask[int(.13*h):int(.93*h)]
    profile = cv2.reduce(strip, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()/255
    mass = profile.cumsum()
    candidates = []
    for a, b in _spans(profile <= max(2, .01*h)):
        mid = (a+b)//2
        if not (.30*w <= mid <= .70*w and b-a > max(.82*unit, .018*w)):
            continue
        if min(mass[mid], mass[-1]-mass[mid]) < .18*mass[-1]:
            continue
        if w < h and b-a < .065*w:
            continue
        candidates.append((b-a-abs(mid-.5*w)*.22, mid))
    if candidates:
        mid = max(candidates)[1]
        return [(0, int(mid)), (int(mid), w)]
    return [(0, w)]


def _row_boxes(mask, unit, left, right):
    """Extract rows when vertically separated. Single-row drills are common."""
    profile = cv2.reduce(mask[:, left:right], 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()/255
    rows = []
    for top, bottom in _spans(profile >= max(3, .44*unit)):
        if bottom-top < .34*unit:
            continue
        x = np.flatnonzero(cv2.reduce(mask[top:bottom, left:right], 0, cv2.REDUCE_MAX))
        if len(x) < 1.55*unit:
            continue
        rows.append((int(x[0])+left, int(top), int(x[-1])+left+1, int(bottom)))
    return rows


def _drills(rows, unit, left, right, h):
    # Repeated short, evenly spaced exercises with aligned leading symbols.
    if len(rows) < 4:
        return []
    x, y, r, b = np.array(rows).T
    ok = ((x < left+.38*(right-left)) & (y > h*.015) & (b < h*.971) &
          (b-y > .68*unit) & (b-y < 1.9*unit) & (r-x >= 3*unit))
    ids = np.flatnonzero(ok)
    if len(ids) < max(4, .41*len(rows)):
        return []
    pitch = np.median(np.diff(y[ids]))
    if pitch < 1.72*unit or np.median(b[ids]-y[ids]) < .89*unit:
        return []
    pairs = np.diff(y[ids])
    regular = ((abs(pairs-pitch) < .25*pitch) &
               (abs(np.diff(x[ids])) < .9*unit) & (y[ids[1:]] - b[ids[:-1]] > .30*unit))
    if regular.sum() < (.58 if pitch > 3*unit else .72)*len(pairs):
        return []
    valid = ids[np.r_[False, regular] | np.r_[regular, False]]
    if len(valid) < 4 or np.ptp(x[valid]) > 2.5*unit:
        return []
    if np.median(y[valid[1:]]-b[valid[:-1]]) < .48*unit:
        return []
    pad = round(unit*.39)
    return [(max(left, rows[i][0]-pad), max(0, rows[i][1]-pad),
             min(right, rows[i][2]+round(2.2*unit)), min(h, rows[i][3]+pad)) for i in valid]


def _anchors(stats, unit, left, right):
    """Find separated short marks followed by punctuation near the left margin."""
    x, y, w, h, area, centers, body = stats
    cx, cy = centers.T
    region = ((cx > left) & (cx < left+.30*(right-left)+6*unit) &
              (area >= 2) & (h <= unit*2.2))
    x, y, w, h, area, cx, cy, body = (v[region] for v in (x, y, w, h, area, cx, cy, body))
    rx, by = x+w, y+h
    dot = ((area >= max(2, unit*unit*.021)) & (w <= .46*unit) & (h <= .43*unit) &
           (w <= 2*h) & (h <= 2*w) & (cx > left+.25*unit) & (cx < left+.30*(right-left)))
    ids = np.flatnonzero(dot)
    if len(ids) > 350 or len(x) > 12000:
        # A noisy background should never cause quadratic latency.
        return []
    found = []
    for j in ids:
        a, b = cx[j], cy[j]
        before = ((cx > a-1.60*unit) & (rx <= x[j]+.22*unit) & (cx < a-.21*unit) & (cy > b-1.16*unit) &
                  (cy < b+.15*unit) & (area > .16*unit))
        if not before.any():
            continue
        ll, top, end = int(x[before].min()), int(y[before].min()), int(by[before].max())
        if end-top < .35*unit and a-ll > unit and abs(float(b)-end) < .55*unit:
            top -= round(.4*unit)
        if not (.36*unit < a-ll < 1.64*unit and .30*unit < b-top < 1.6*unit and end <= b+.6*unit):
            continue
        if (body & (cx < ll) & (cx > ll-1.25*unit) & (cy > b-unit) & (cy < b+.09*unit)).any():
            continue
        following = body & (cx > a) & (cx < min(right, a+6*unit)) & (cy > b-unit*1.2) & (cy < b+.16*unit)
        if np.count_nonzero(following) < 2:
            continue
        gap = x[following].min()-rx[j]
        if gap >= .27*unit and gap < 4.5*unit:
            found.append((ll, top, (a-ll)/unit))
    if len(found) < 2:
        return []
    # Fit a sloping left margin by consensus, allowing camera perspective.
    px, py, _ = np.array(found).T
    best = np.ones(len(found), dtype=bool)
    score = -1
    for k in range(-18, 19):
        projected = px - k*.01*(py-py.mean())
        match = abs(projected[:, None] - projected) < .66*unit
        counts = match.sum(axis=1)
        merit = counts - np.abs(k)*.012 - (px-left)/(right-left)*2
        idx = int(merit.argmax())
        if merit[idx] > score:
            best, score = match[idx], merit[idx]
    chosen = sorted((found[i] for i in np.flatnonzero(best)), key=lambda p: p[1])
    if len(chosen) < 2 or chosen[-1][1]-chosen[0][1] < 3*unit:
        return []
    result = []
    for point in chosen:
        if not result or point[1] >= result[-1][1]+1.46*unit:
            result.append(point)
    return result

def _repeated_heading(rgb, anchors, unit, left, right):
    """Look for repeated score labels beside Chinese section numerals.

    Use one local patch, e.g. the tail of “（20 分）”, as the template.
    The first digit may vary. Require both recurring structure and partial
    agreement with the punctuation detector before replacing its results.
    """
    if not 2 <= len(anchors) <= 14:
        return []
    h = rgb.shape[0]
    seeds = [a for a in anchors if 1.08 <= a[2] <= 1.52]
    # Only repair inconsistent margins. Leave uniform runs of existing
    # numbers untouched, including those on ordinary unscored worksheets.
    if len(seeds) < 2 or len(seeds) == len(anchors):
        return []
    x, y, _ = min(seeds, key=lambda a: abs(a[2]-1.24))
    col = x+round(3.1*unit)
    top = y-2
    if top < 0 or top+unit+4 > h or col+2*unit > right:
        return []
    lo = max(left, col-round(1.75*unit))
    hi = min(right, col+4*unit)
    strip = cv2.cvtColor(rgb[:, lo:hi], cv2.COLOR_RGB2GRAY)
    patch = strip[top:top+unit+4, col-lo:col-lo+2*unit]
    if patch.std() < 28:
        return []
    scores = cv2.matchTemplate(strip, patch, cv2.TM_CCOEFF_NORMED)
    peaks = cv2.reduce(scores, 1, cv2.REDUCE_MAX).ravel()
    local = cv2.dilate(peaks[:, None], np.ones((unit*3,1), np.uint8)).ravel()
    ids = np.flatnonzero((peaks >= .60) & (peaks == local))
    if not 3 <= len(ids) <= 18:
        return []
    found = []
    support = 0
    for i in ids:
        row = int(i)+2
        start = x+int(scores[i].argmax())+lo-col
        close = any(abs(y0-row) < .65*unit and abs(x0-start) < unit
                    for x0,y0,_ in anchors)
        if peaks[i] < .69 and not close:
            continue
        if start < left or (found and row-found[-1][1] < 3*unit):
            return []
        found.append((start,row,1.25))
        support += int(close)
    if (support >= max(2, .5*len(found)) and len(found) >= 3 and
            found[-1][1]-found[0][1] > .3*h):
        return found
    return []


def _include_side_diagrams(items, stats, unit):
    """Keep offset figures whose tops lie above their question number."""
    x,y,w,h,area = stats[:5]
    for i,(left,top,right,end) in enumerate(items):
        # Exclude the page frame, answer rules and isolated pen strokes.
        figure = ((x > left+.35*(right-left)) & (x+w <= right) &
                  (y < top) & (y > top-3*unit) & (y+h > top+2*unit) &
                  (y+h < end+unit) & (w > 3*unit) & (h > 3*unit) &
                  (area > 8*unit))
        if figure.any():
            items[i] = left,max(0,int(y[figure].min())-unit//3),right,end


def _sections(mask, rows, unit, left, right, anchors, structured=False):
    h = mask.shape[0]
    # Keep full column width for numbered items; narrow equations and diagrams
    # can extend well past the line containing the question number.
    density = cv2.reduce(mask[:, left:right], 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()/255
    groups = []
    if structured:
        groups = anchors
    elif len(anchors) >= 2:
        # A page can begin with an unnumbered true/false or fill-in section.
        top = anchors[0][1]
        if (top > .25*h and np.count_nonzero(density[:top-unit] > unit*2) > 5*unit
                and any(a < left+(right-left)*.18 and (d-b)>1.7*unit and b < top-unit for a,b,c,d in rows)):
            start = np.flatnonzero(density[:top-unit] > unit*2)[0]
            anchors.insert(0, (left, int(start), 1.5))
        # A whole section heading followed by the first item belongs together.
        joined = False
        for x, y, span in anchors:
            if (not joined and groups and groups[-1][2] > 1.22 and
                    span < 1.15 and y-groups[-1][1] < 4*unit):
                joined = True
                continue
            joined = False
            # A short outdented heading on the line just above the item.
            for a, top, end, bottom in reversed(rows):
                if top < y-2.5*unit:
                    break
                if (y-1.5*unit < bottom < y and a < x-unit and
                        end < left+.5*(right-left) and end-a > 3*unit and
                        (not groups or top > groups[-1][1]+2*unit)):
                    y = top
                    break
            groups.append((x, y, span))
        # Catch a final unnumbered puzzle or diagram with its own heading.
        for a, b, c, d in rows:
            if (b > groups[-1][1]+5*unit and b < h*.86 and
                    a < groups[-1][0]-unit and d-b < 1.8*unit and c-a > 3*unit and
                    max(density[max(0,b-2*unit):max(1,b-unit//2)], default=0) < unit):
                groups.append((a,b,1.5))
    elif rows:
        groups = [(rows[0][0], rows[0][1], 1)]
        for prev, row in zip(rows, rows[1:]):
            if row[1]-prev[3] > unit and row[1]-groups[-1][1] > 2.2*unit:
                groups.append((row[0],row[1],1))
    if not groups:
        return []
    # Choose nearby whitespace rather than slicing the previous line. With
    # perspective distortion a little overlap is safer than losing text.
    cuts = []
    for x, y, _ in groups:
        lo = max(0, y-round(1.02*unit))
        hi = max(lo+1, min(h, y+1))
        ys = np.arange(lo, hi)
        cut = lo+int(np.argmin(density[lo:hi]+abs(ys-(y-.37*unit))))
        cuts.append(cut)
    cuts.append(h)
    result = []
    for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
        if end-start < .78*unit:
            continue
        pad = round(.13*unit)
        if density[start] > .73*unit:
            pad += round(.6*unit)
        if i == len(groups)-1:
            active = np.flatnonzero(density[start:] > .67*unit)
            if len(active):
                end = min(h, start+int(active[-1])+unit)
        else:
            end = min(h,end+round((.9 if density[end] > .73*unit else .12)*unit))
        result.append((left,max(0,start-pad),right,end))
    return result


def detect_questions(rgb):
    """Return reading-order candidate boxes in normalized XYXY coordinates."""
    if not isinstance(rgb,np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("切题需要 RGB 彩色图像")
    h, w = rgb.shape[:2]
    if not h or not w:
        raise ValueError("切题图像不能为空")
    if max(h,w) > 1088:
        ratio = 1088/max(h,w)
        w, h = max(1,round(w*ratio)),max(1,round(h*ratio))
        rgb = cv2.resize(rgb, (w,h), interpolation=cv2.INTER_AREA)
    empty = dict(boxes=[], columns=0, warnings=["未找到清晰的题目，请检查纸张方向或手动框选。"])
    if min(h,w) < 48:
        return empty
    data = _components(rgb)
    if data is None:
        return empty
    mask, unit, stats = data
    columns = _columns(mask,unit)
    boxes, modes = [], []
    for left, right in columns:
        rows = _row_boxes(mask,unit,left,right)
        items = _drills(rows,unit,left,right,h)
        if items:
            modes.append("drills")
        else:
            anchors = _anchors(stats,unit,left,right)
            modes.append("numbers" if len(anchors)>=2 else "spacing")
            sections = _repeated_heading(rgb,anchors,unit,left,right)
            items = _sections(mask,rows,unit,left,right,sections or anchors,bool(sections))
            if sections:
                _include_side_diagrams(items,stats,unit)
            # Closed diagrams may be a single component excluded from all
            # text profiles. Preserve them below the final printed line.
            if items:
                x, y, cw, ch, area, _, _ = stats
                l, top, r, bottom = items[-1]
                # Narrow vector arrows, circuit wires and optical rays can
                # be much shorter than a glyph in their vertical direction.
                diagram = (cw >= 2*unit) & (ch >= 2*unit)
                wire = (cw >= 6*unit) & (cw < .78*(right-left)) & (ch>=2) & (y<=bottom+5*unit)
                figure = ((x >= left) & (x+cw <= right) & (y > top) & (y+ch < h) &
                          (diagram | wire) & (area > 4*unit))
                if figure.any():
                    extent = int((y+ch)[figure].max())+unit
                    items[-1] = l, top, r, min(h, max(bottom, extent))
        boxes.extend([[x/w,y/h,r/w,b/h] for x,y,r,b in items])
    if not boxes:
        return empty
    warnings = []
    if "spacing" in modes:
        warnings.append("部分题号不明显，已按行间空白分段，请检查有无连题。")
    if "numbers" in modes:
        warnings.append("请核对题干、图表和跨栏内容，复杂大题可能包含多个小问。")
    if len(boxes)>64:
        warnings.append("候选过多，仅显示前 64 个，请手动补充余下题目。")
    return dict(boxes=boxes[:64], columns=len(columns), methods=modes, warnings=warnings)
