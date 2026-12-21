"""Local, advisory review of strokes lost between aligned exam previews.

Geometry is expressed on the corrected page. A score ranks review suggestions
on one page and is not a calibrated probability or a definitive OCR result.
"""
import cv2
import numpy as np


REASONS = {
    "fraction": "检查横线或分数线", "minus": "负号或减号可能缺失", "equals": "等号可能缺少一横",
    "script": "检查上标或下标", "formula": "检查公式和上下标", "text": "检查题干或符号",
    "operand": "检查分子、分母或根号内的文字",
    "matrix": "检查成对括号和矩阵里的数字",
    "stack": "检查同排算式、分数和竖式横线",
    "rule": "图线或表格线可能中断", "figure": "检查插图或粗体",
}


def restore_red_type(source, result, exclude=None):
    """Preserve aligned runs of textbook ink without restoring single grading marks."""
    unit = max(source.shape[:2])/2400
    step = max(1, round(4*unit))

    def redness(image):
        r, g, b = cv2.split(image)
        return cv2.subtract(r, cv2.max(g, b))

    if cv2.countNonZero(cv2.compare(redness(source[::step, ::step]), 38, cv2.CMP_GT)) < 16:
        return 0
    if unit > 1.1:
        shape = tuple(max(1, round(a/unit)) for a in source.shape[1::-1])
        view = cv2.resize(source, shape, interpolation=cv2.INTER_AREA)
        unit = 1.
    else:
        view = source
    red = redness(view)
    ink = cv2.compare(red, 38, cv2.CMP_GT)
    d = max(1, round(3*unit))
    chars = cv2.dilate(ink, np.ones((d, d), np.uint8))
    stats = cv2.connectedComponentsWithStats(chars)[2][1:]
    x, y, w, h, area = stats.T
    # A close-up of a single solution can contain aligned handwritten algebra.
    limit = min(99*unit, .06*min(red.shape))
    glyphs = stats[(h >= 14*unit) & (h <= limit) & (w > .30*h) & (w < 1.22*h)
                   & (area > .13*h*w) & (area < .94*h*w)]
    if not 3 <= len(glyphs) <= 1000:
        return 0
    x, y, w, h, _ = glyphs.T
    cx, cy = x+.5*w, y+.5*h
    protect = np.zeros_like(red)
    for i, height in enumerate(h):
        dist = abs(cx-cx[i])
        row = ((dist < 2.85*height) & (abs(cy-cy[i]) <= .14*height+.05*dist)
               & (abs(h-height) < .27*height))
        if row.sum() < 3 or np.ptp(cx[row]) < 1.5*height:
            continue
        left = max(0, int(x[row].min()-.60*height))
        right = int((x[row]+w[row]).max()+1.85*height)
        top = max(0, int(y[row].min()-.12*height))
        bottom = int((y[row]+h[row]).max()+.12*height)
        protect[top:bottom, left:right] = 255
    if not protect.any():
        return 0
    # Transfer only red strokes and their anti-aliased edges inside the line.
    protect[red < 14] = 0
    cv2.bitwise_and(protect, cv2.dilate(ink, np.ones((2*d+1, 2*d+1), np.uint8)), dst=protect)
    if view is not source:
        protect = cv2.resize(protect, source.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        protect[redness(source) < 14] = 0
    protect[redness(result) >= 14] = 0
    if exclude is not None:
        protect[exclude != 0] = 0
    cv2.copyTo(source, protect, result)
    return cv2.countNonZero(protect)


def _matrix_spans(rows, kept, lost):
    """Look for paired tall delimiters around two rows of partly surviving type."""
    ink = cv2.compare(cv2.add(kept, lost), 28, cv2.CMP_GT)
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((15, 1), np.uint8))
    contours, _ = cv2.findContours(vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars = sorted((x, y, w, h) for x, y, w, h in map(cv2.boundingRect, contours)
                  if 15 <= h <= 60 and w <= .27*h)
    if len(bars) > 100:  # Too many candidates on a grid or noisy page.
        return
    for i, (x, y, w, h) in enumerate(bars):
        for r, t, width, height in bars[i+1:]:
            if r-x > 3*h:
                break
            if r-x < .65*h or max(abs(y-t), abs(y+h-t-height)) > .23*h:
                continue
            inside = np.s_[y:y+h, x+w+1:r-1]
            cells = ink[inside]
            mid = h//2
            if (cv2.countNonZero(cells[mid-1:mid+1]) > .25*cells.shape[1]
                    or cv2.countNonZero(cells) > .42*cells.size
                    or cv2.countNonZero(kept[inside]) < 6
                    or min(cv2.countNonZero(cells[:mid]), cv2.countNonZero(cells[mid:])) < 6):
                continue
            pad = h//3
            rows[max(0, min(y,t)-pad):max(y+h,t+height)+pad, max(0,x-2):r+width+2] = 255
            break


def _fraction_rows(rows, kept, ink):
    """Follow repeated short fraction bars across a sloping row of equations."""
    bars = cv2.morphologyEx(cv2.compare(ink, 38, cv2.CMP_GE), cv2.MORPH_OPEN,
                            np.ones((1, 6), np.uint8))
    contours, _ = cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = []
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        if not (6 <= w <= 15 and h <= 2 and 10 < y < rows.shape[0]-11):
            continue
        u = x+w//2
        # A fraction has white space just next to its bar and ink farther
        # above and below it. Reject crossbars of text and connected strokes.
        profile = cv2.reduce(ink[y-9:y+10,x:x+w],1,cv2.REDUCE_AVG).ravel()
        if (min(profile[7:9]) <= 15 and min(profile[10:12]) <= 22
                and min(profile[:7].mean(),profile[12:].mean()) > 12):
            points.append((u,y,cv2.mean(kept[y-5:y+6,x:x+w])[0] > 8))
    if not 6 <= len(points) <= 240:
        return
    # Fit a row using the toner in this photo. Reject grids with no
    # surviving type and rows that consist entirely of handwriting.
    x,y,anchor = np.array(points).T
    for angle in range(-6,7):
        offset = y - x*(angle/100)
        idx = np.argsort(offset)
        starts = np.flatnonzero(offset[idx[5:]]-offset[idx[:-5]] <= 2.7)
        for j in starts:
            k = idx[j]
            if rows[y[k],x[k]]:
                continue
            inside = (offset>=offset[k]) & (offset<=offset[k]+2.7)
            if np.sum(anchor[inside]) < 2:
                continue
            xs = x[inside]
            if np.ptp(xs) < .42*rows.shape[1] or np.count_nonzero(np.diff(np.sort(xs))>27)<2:
                continue
            l,r = int(xs.min()-13),int(xs.max()+13)
            a = int(round(offset[k]+1.35 + l*angle/100))
            b = int(round(offset[k]+1.35 + r*angle/100))
            cv2.line(rows,(l,a),(r,b),255,18)


def _number_rows(rows, kept, lost):
    """Preserve compact typeset continuations and repeated columns of calculations."""
    line = cv2.blur(kept, (37, 5))
    base = cv2.compare(line, 17, cv2.CMP_GE)
    run = cv2.morphologyEx(base, cv2.MORPH_OPEN, np.ones((1, 27), np.uint8))
    nearby = cv2.dilate(run, np.ones((9, 9), np.uint8))
    cv2.subtract(nearby, cv2.compare(cv2.blur(lost,(19,9)), 28, cv2.CMP_GT), dst=nearby)
    cv2.bitwise_or(rows, nearby, dst=rows)
    # On elementary worksheets a whole grid of small equations can disappear.
    # Require groups with the same height on two parallel rows.
    ink = cv2.compare(lost, 24, cv2.CMP_GT)
    blobs = cv2.dilate(ink, np.ones((3, 10), np.uint8))
    contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blocks = [(x,y,w,h) for x,y,w,h in map(cv2.boundingRect, contours)
              if 7 <= h <= 20 and 2*h <= w <= 6*h]
    if not 5 <= len(blocks) <= 64:
        return
    for x,y,w,h in blocks:
        aligned = sum(abs(yy-y) <= 4 and abs(hh-h) <= 4 for _,yy,_,hh in blocks)
        if aligned >= 3 and any(abs(xx-x) < 8 and 1.1*h < abs(yy-y) < 2.6*h
                                for xx,yy,_,_ in blocks):
            rows[y:y+h,x:x+w] = 255


def _exclude_answer_strokes(rows, kept, lost):
    """Keep the row guard from bringing back pen strokes next to a formula."""
    # At 544 px a single sign often fits inside one 5 px band. Require
    # sustained loss across adjacent bands before following ink into a row.
    vertical = np.ones((8, 1), np.uint8)

    def sustained(mask, size):
        return cv2.erode(cv2.blur(mask, size), vertical)

    base = sustained(kept, (87, 5))
    isolated = cv2.bitwise_and(cv2.compare(base, 0, cv2.CMP_EQ),
                               cv2.compare(sustained(lost, (87, 5)), 22, cv2.CMP_GE))
    block = cv2.bitwise_and(cv2.compare(base, 7, cv2.CMP_LT),
                            cv2.compare(sustained(lost, (151, 7)), 26, cv2.CMP_GT))
    # A compact, dense pen stroke can be attached to a thin printed bar.
    pen = cv2.bitwise_and(cv2.compare(sustained(lost, (9, 7)), 66, cv2.CMP_GE),
                          cv2.compare(base, 9, cv2.CMP_LT))
    veto = cv2.dilate(cv2.bitwise_or(pen, cv2.bitwise_or(isolated, block)),
                      np.ones((1, 3), np.uint8))
    if not cv2.countNonZero(veto):
        return
    # A continuous original bar with surviving ink on both sides of the
    # crossing wins over the pen. Only source pixels can be copied later.
    horizontal = np.ones((1, 15), np.uint8)
    sides = cv2.morphologyEx(cv2.compare(kept, 28, cv2.CMP_GT), cv2.MORPH_CLOSE,
                             horizontal, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    bar = cv2.morphologyEx(cv2.compare(cv2.add(kept, lost), 28, cv2.CMP_GT),
                           cv2.MORPH_OPEN, horizontal)
    cv2.subtract(veto, cv2.bitwise_and(bar, sides), dst=veto)
    cv2.subtract(rows, veto, dst=rows)


def _fraction_ends(restore, ink, clean, erased):
    """Use a surviving fraction's upper digit height to bound its lower end."""
    unit = max(1, round(max(ink.shape)/544))
    bars = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, (5*unit)|1), np.uint8))
    contours, _ = cv2.findContours(bars, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 850:
        return
    fractions = []
    for x, y, w, h in map(cv2.boundingRect, contours):
        if h > 1.5*unit or w > 15*unit or y < w or y+h+w >= ink.shape[0]:
            continue
        strip = np.s_[y-w:y+h+w, x:x+w]
        if not cv2.countNonZero(erased[strip]):
            continue
        # Require white gaps around the rule and two distinct digit bands.
        profile = cv2.reduce(ink[strip][:,1:-1], 1, cv2.REDUCE_MAX).ravel()
        upper, lower = profile[:w][::-1], profile[w+h:]
        gap = int(upper.argmax())
        bottom = int(lower.argmax())
        if not (0 < gap < .35*w and 0 < bottom < .35*w):
            continue
        height = gap + int(upper[gap:].argmin()) if not upper[gap:].all() else w
        if height-gap < max(3*unit, .4*w) or cv2.countNonZero(lower[:height]) < .45*height:
            continue
        # Require either a surviving bar or a surviving top digit and
        # another part of the typeset expression on the same baseline.
        supported = cv2.mean(clean[y:y+h,x:x+w])[0] < 195 or (
            cv2.mean(clean[y-height:y,x:x+w])[0] <= 246 and
            cv2.mean(clean[y-2*unit:y+2*unit, max(0,x-3*w):x+4*w])[0] <= 250)
        # A stroke continuing past the expected digit can belong to the
        # working below it. Stop at the inner edge of that overlap.
        end = y + h + height
        if height + unit <= w and lower[height:].all():
            end -= 2*unit
        if supported:
            restore[y-height:end, x:x+w] = 255
        fractions.append((x, y, w, end, height, supported))
    # Limit the gap between aligned fractions to the operator's height.
    fractions.sort()
    for i, (x, y, w, end, height, supported) in enumerate(fractions):
        for r, t, width, stop, depth, other in fractions[i+1:]:
            if r > x + 2.25*w:
                break
            if (supported or other) and r > x+w and abs(y-t) <= unit and abs(w-width) <= 2*unit:
                restore[y-height:end, x:x+w] = 255
                restore[t-depth:stop, r:r+width] = 255
                pad = min(height, depth)//2
                restore[y-pad:y+unit+pad, x+w:r] = 255
                break


def _calculation_rows(rows, kept, lost):
    """Separate a printed row from the working directly underneath in three columns."""
    h,w=rows.shape
    if h<480 or w<260:
        return
    margin=w//10
    def bands(mask):
        return cv2.resize(mask[:,margin:-margin],(3,h),interpolation=cv2.INTER_AREA)
    anchor,missing=bands(kept),bands(lost)
    ink=cv2.add(anchor,missing)
    # Require blank space before all three problems, printed anchors in
    # two columns, then a narrow valley above three lines of missing ink.
    active=(ink>9).any(axis=1)
    starts=np.flatnonzero(active[1:] & ~active[:-1])+1
    for y in starts:
        if y<5 or y+19>=h or active[y-4:y].any():
            continue
        first=ink[y:y+4]
        if (first.max(0)<12).any() or (anchor[y:y+7].max(0)>=7).sum()<2:
            continue
        if (missing[y+10:y+16].mean(0)<8).any() or (anchor[y+10:y+16].mean(0)>3).any():
            continue
        cuts=[]
        for col,start in enumerate((first>=10).argmax(0)+y):
            gap=ink[start+5:start+10,col]
            if gap.min()>6:
                break
            cuts.append(int(start+5+gap.argmin()))
        if len(cuts)==3 and max(cuts)-min(cuts)<=4:
            for col,cut in enumerate(cuts):
                left=margin+col*(w-2*margin)//3
                right=margin+(col+1)*(w-2*margin)//3
                rows[y-1:cut,left:right]=255
                rows[cut+2:cut+9,left:right]=0


def _boxed_equations(rows, kept, lost):
    """Keep matching exercises inside repeated narrow printed rectangles."""
    bars = cv2.morphologyEx(cv2.compare(cv2.add(kept,lost),46,cv2.CMP_GE),
                            cv2.MORPH_OPEN,np.ones((1,21),np.uint8))
    contours,_ = cv2.findContours(bars,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    lines = sorted((x,y,w) for x,y,w,h in map(cv2.boundingRect,contours) if 21<=w<=44 and h<=3)
    if not 8<=len(lines)<=100:
        return
    boxes=[]
    for i,(x,y,w) in enumerate(lines):
        for r,t,b in lines[i+1:]:
            if r-x>3:
                break
            lo,hi=sorted((y,t))
            if .30*w<=hi-lo<=.52*w and abs(x+w-r-b)<=4:
                boxes.append((x,lo,x+w,hi,cv2.mean(kept[lo+2:hi-1,x+4:x+w-4])[0]>12))
    for x,y,r,b,_ in boxes:
        aligned=[q for q in boxes if abs(y-q[1])<=5 and abs(b-q[3])<=5]
        if len(aligned)>=4 and sum(q[4] for q in aligned)>=2 and aligned[-1][0]-aligned[0][0]>3*(r-x):
            # Preserve the frame and printed term, not an appended answer
            # squeezed against the right edge of the box.
            rows[max(0,y-1):b+2,max(0,x-1):r+2]=255
            rows[y+2:b-1,r-round(.19*(r-x)):r-1]=0


def answer_slots(gray, evidence):
    """Locate repeated printed equals signs followed by high-confidence answers."""
    h, w = gray.shape
    if max(h,w) < 800:
        return []
    scale = 1088/max(h,w)
    sheet = cv2.resize(gray,(round(w*scale),round(h*scale))) if scale != 1 else gray
    strokes = cv2.morphologyEx(cv2.compare(sheet,155,cv2.CMP_LT),cv2.MORPH_OPEN,
                               np.ones((1,9),np.uint8))
    contours,_ = cv2.findContours(strokes,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if len(contours)>1800:
        return []
    bars = sorted((x,y,a) for x,y,a,b in map(cv2.boundingRect,contours)
                  if 10<=a<=21 and b<=2 and 35<x<sheet.shape[1]-43 and 20<y<sheet.shape[0]-20)
    if not 4<=len(bars)<=640:
        return []
    slots=[]
    for i,(x,y,a) in enumerate(bars):
        for j in range(i+1,len(bars)):
            r,t,b=bars[j]
            if r-x>2:
                break
            if abs(a-b)>3 or not 2<=abs(y-t)<=5 or abs(x+a-r-b)>3:
                continue
            mid=(y+t)//2
            left=min(x+a,r+b)
            # Require a printed term to the left and white space surrounding
            # both rules. Avoid treating strokes inside a glyph as equals.
            sample=sheet[mid-7:mid+8,x+2:x+a-2]
            if np.count_nonzero(sample<155) > 4.8*sample.shape[1]:
                continue
            if np.count_nonzero(sheet[mid-6:mid+7,x-29:x-1]<155)<12:
                continue
            x0,y0,x1,y1=(round(v/scale) for v in (left,mid-a,left+2*a,mid+a+1))
            roi=np.s_[max(0,y0):y1,x0:x1]
            ink=cv2.compare(gray[roi],155,cv2.CMP_LT)
            count=cv2.countNonZero(ink)
            if count<.15*(a/scale)**2 or cv2.countNonZero(cv2.bitwise_and(ink,evidence[roi]))<.58*count:
                continue
            # Follow long answers a digit at a time. Stop at a blank gutter
            # or the first stroke with insufficient handwriting evidence.
            step=round(a/scale)
            for _ in range(2):
                extra=np.s_[max(0,y0):y1,x1:x1+step]
                if x1+step>w:
                    break
                ink=cv2.compare(gray[extra],155,cv2.CMP_LT)
                support=cv2.bitwise_and(ink,evidence[extra])
                if (not cv2.countNonZero(support[:,:step//2]) or
                        cv2.countNonZero(support)<.68*cv2.countNonZero(ink)):
                    break
                x1+=step
            slots.append((left,mid,a,(max(0,y0),y1,x0,x1)))
    return [box for x,y,a,box in slots
            if any(abs(t-y)<11 and abs(b-a)<=4 and abs(r-x)>55 for r,t,b,_ in slots)]


def protect_print(source, result, *, preview):
    """Keep neutral strokes on established rows of type, before any user redaction.

    Only take pixels from this page. The coarser map controls where a stroke
    may survive, never the shapes of glyphs at the original resolution.
    """
    if preview:
        if __package__:
            from .ink_cpu import _paper
        else:
            from ink_cpu import _paper
        source = _paper(source)
    h, w = result.shape[:2]
    scale = min(544/max(w,h), 1.)
    size = max(1, round(w*scale)), max(1, round(h*scale))
    clean = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
    anchors = cv2.compare(clean,145,cv2.CMP_LT)
    kept = cv2.resize(anchors, size, interpolation=cv2.INTER_AREA)
    # Use horizontal runs of surviving characters as anchors. Require evidence
    # on both sides of wider gaps, without mirroring an anchor at a page edge.
    core = cv2.compare(cv2.blur(kept,(12,6)),24,cv2.CMP_GT)
    runs = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((1,21),np.uint8))
    # On low-contrast sheets isolated equations often survive as thin strokes
    # too light to form a dense text row. Count lighter pixels only when they
    # extend horizontally, and require some surviving dark type in the patch.
    sparse = cv2.mean(kept)[0] < .055*255
    if sparse:
        faint = cv2.resize(cv2.compare(clean,185,cv2.CMP_LT),size,interpolation=cv2.INTER_AREA)
        faint = cv2.compare(cv2.blur(faint,(9,7)),8,cv2.CMP_GE)
        weak = cv2.morphologyEx(faint,cv2.MORPH_OPEN,np.ones((1,15),np.uint8))
        support = cv2.compare(cv2.blur(kept,(23,11)),2,cv2.CMP_GE)
        cv2.bitwise_or(runs,cv2.bitwise_and(weak,support),dst=runs)
    if not cv2.countNonZero(runs):
        return result, 0
    rows = cv2.morphologyEx(runs, cv2.MORPH_CLOSE, np.ones((1,141),np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    rows = cv2.dilate(rows, np.ones((13,35),np.uint8))
    # A handwritten paragraph extends well above/below its individual lines.
    # Discount those regions; do not globally undo the handwriting model.
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    white = cv2.compare(clean,255,cv2.CMP_EQ)
    dark = cv2.compare(gray,145,cv2.CMP_LT)
    erased = cv2.bitwise_and(dark,white)
    lost = cv2.resize(erased,size,interpolation=cv2.INTER_AREA)
    excess = cv2.subtract(cv2.blur(lost,(31,9)),cv2.blur(kept,(31,9)))
    band = cv2.copyMakeBorder(excess,15,15,0,0,cv2.BORDER_CONSTANT,value=0)
    outside = cv2.max(band[:-30],band[30:])
    # A neighbouring line of calculations alone should not veto a fraction
    # within an established row. Avoid restoring long, dense blocks of answers.
    support = cv2.blur(kept, (55, 11))
    spill = cv2.blur(lost, (51, 21))
    veto = cv2.bitwise_and(cv2.compare(outside,22,cv2.CMP_GT), cv2.compare(support,20,cv2.CMP_LT))
    broad = cv2.bitwise_and(cv2.compare(spill,13,cv2.CMP_GT), cv2.compare(support,11,cv2.CMP_LT))
    cv2.subtract(rows, cv2.bitwise_or(veto, broad), dst=rows)
    cv2.subtract(rows, cv2.compare(spill,50,cv2.CMP_GT), dst=rows)
    if sparse:
        _number_rows(rows, kept, lost)
    r,g,b = cv2.split(source)
    strong = cv2.compare(cv2.subtract(b, cv2.max(r,g)), 38, cv2.CMP_GE)
    cv2.bitwise_and(strong, erased, dst=strong)
    blue_pen = cv2.countNonZero(strong) > max(.001*gray.size, .42*cv2.countNonZero(erased))
    if not blue_pen:
        _exclude_answer_strokes(rows, kept, lost)
        _calculation_rows(rows, kept, lost)
    if sparse:
        _matrix_spans(rows, kept, lost)
        if max(w,h) > 1200:
            _fraction_rows(rows, kept, cv2.resize(dark, size, interpolation=cv2.INTER_AREA))
    _boxed_equations(rows, kept, lost)
    # Keep coloured writing out, including ink touching an equation.
    chroma = cv2.subtract(cv2.max(r,cv2.max(g,b)),cv2.min(r,cv2.min(g,b)))
    if sparse:
        # Old phone photos often have a colour cast on the surviving print.
        # Permit similar fringes only in that direction, never saturated ink.
        tint = cv2.mean(source, mask=anchors)[:3]
        shift = tint[0]-tint[2]
        smooth = cv2.blur(chroma,(3,3))
        neutral = cv2.compare(smooth,38,cv2.CMP_LT)
        if 12 < abs(shift) < 40:
            direction = cv2.compare(r,b,cv2.CMP_GT if shift > 0 else cv2.CMP_LT)
            fringe = cv2.compare(smooth, min(98,38+2*abs(shift)), cv2.CMP_LT)
            cv2.bitwise_or(neutral,cv2.bitwise_and(fringe,direction),dst=neutral)
        cv2.subtract(neutral,cv2.compare(chroma,125,cv2.CMP_GT),dst=neutral)
    else:
        neutral = cv2.compare(chroma,38,cv2.CMP_LT)
    restore = cv2.resize(rows,(w,h),interpolation=cv2.INTER_NEAREST)
    # When blue pen dominates the erased strokes, retain neutral print in
    # arithmetic stacks, separated from both the pen cores and their fringes.
    if blue_pen:
        near = cv2.resize(strong, size, interpolation=cv2.INTER_AREA)
        # Exclude large blocks of colour on a desk or an illustration.
        cv2.subtract(near, cv2.compare(cv2.blur(near,(17,13)), 64, cv2.CMP_GT), dst=near)
        field = cv2.dilate(cv2.compare(near, 40, cv2.CMP_GE), np.ones((53,57),np.uint8))
        plain = cv2.compare(cv2.blur(chroma,(3,3)), 18, cv2.CMP_LT)
        cv2.bitwise_and(plain, cv2.resize(field,(w,h),interpolation=cv2.INTER_NEAREST),dst=plain)
        cv2.bitwise_or(restore, plain, dst=restore)
    ink = cv2.compare(gray, 198, cv2.CMP_LT)
    if not blue_pen:
        _fraction_ends(restore, ink, clean, erased)
        for top,bottom,left,right in answer_slots(gray, erased):
            restore[top:bottom,left:right] = 0
    for mask in (white, ink, neutral):
        cv2.bitwise_and(restore,mask,dst=restore)
    count = cv2.countNonZero(restore)
    if not count:
        return result, 0
    return cv2.copyTo(source, restore, result.copy()), count


def _rect(box, w, h):
    coords = np.asarray(box, dtype=float)
    if (coords.shape != (4,) or not np.all(np.isfinite(coords)) or
            np.any(coords < 0) or np.any(coords > 1) or np.any(coords[2:] <= coords[:2])):
        raise ValueError("检查区域需要归一化的左上和右下坐标。")
    x, y, right, bottom = coords * (w, h, w, h)
    return int(x), int(y), int(np.ceil(right)), int(np.ceil(bottom))


def _parts(mask, pad_x, pad_y):
    kernel = np.ones((2*pad_y+1, 2*pad_x+1), np.uint8)
    contours, _ = cv2.findContours(cv2.dilate(mask, kernel), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w > 2*pad_x and h > 2*pad_y:
            yield x+pad_x, y+pad_y, w-2*pad_x, h-2*pad_y


def _density(area):
    return cv2.countNonZero(area)/area.size if area.size else 0.


def _broken_rules(dark, lost, kept, unit, vertical, add):
    # Demand a surviving segment on both sides of a gap, or surviving
    # typeset content above and below a wholly missing fraction bar.
    if vertical:
        dark, lost, kept = cv2.transpose(dark), lost.T, kept.T
    length = max(15, int(2*unit) | 1)
    centres = cv2.erode(dark, np.ones((1, length), np.uint8))
    h, w = dark.shape
    for x, y, width, height in _parts(centres, 0, 0):
        if height > max(3, unit*.24):
            continue
        x = max(0, x-length//2)
        end = min(w, x+width+length-1)
        band = np.s_[y:y+height, x:end]
        # Long runs through solid print, illustrations or overlapping text
        # are not standalone rules.
        lo, hi = max(0,y-3), min(h,y+height+3)
        above, below = _density(dark[lo:y, x:end]), _density(dark[y+height:hi, x:end])
        if max(above, below) > .38:
            continue
        fraction = (not vertical and end-x < 7*unit and
                    _density(kept[max(0, y-unit):y, x:end]) > .08 and
                    _density(kept[y+height:y+height+unit, x:end]) > .08 and
                    _density(lost[max(0, y-unit):y, x:end]) < .075 and
                    _density(lost[y+height:y+height+unit, x:end]) < .075)
        # A narrow fraction may survive intact while its leading symbol
        # has vanished. Inspect only the adjacent equation baseline.
        if fraction and min(above, below) < .1 and _density(kept[band]) > .75:
            l = max(0,x-4*unit)
            t = max(0,y-unit//2)
            side = np.s_[t:y+unit//2, l:x]
            if cv2.countNonZero(lost[side]) > .20*unit*unit and _density(kept[side])>.04:
                dx,dy,dw,dh = cv2.boundingRect(lost[side])
                add(l+dx, t+dy, dw, dh, "formula", .95)
        offset, _, size, _ = cv2.boundingRect(lost[band])
        if size < max(3, .25*unit) or cv2.countNonZero(lost[band]) < size*.5:
            continue
        left, right = x+offset, x+offset+size
        if (left-x >= .7*unit and end-right >= .7*unit and
                _density(kept[y:y+height, x:left]) > .55 and
                _density(kept[y:y+height, right:end]) > .55):
            reason, score = "rule", .92 if size > .6*unit else .82
        elif fraction and size > .55*(end-x):
            reason, score = "fraction", .96
        else:
            continue
        coords = (y, left, height, size) if vertical else (left, y, size, height)
        add(*coords, reason, score)


def _lost_operands(dark, lost, kept, rgb, unit, add, *, compact=False):
    """A surviving short rule can be the last visible part of a fraction."""
    width = max(7, int(.67*unit) | 1) if compact else unit | 1
    runs = cv2.erode(kept, np.ones((1,width), np.uint8))
    H, W = kept.shape
    for x,y,w,h in _parts(runs,0,0):
        x -= width//2
        w += width-1
        if w > (unit if compact else 6*unit) or h > max(2,.21*unit) or min(y,H-y-h,x,W-x-w)<unit:
            continue
        if _density(dark[y-1:y, x:x+w]) + _density(dark[y+h:y+h+1,x:x+w]) > .66:
            continue
        for t in ((y+h,) if compact else (y-unit, y+h)):
            roi = np.s_[t:t+unit,x:x+w]
            a,b,c,d = cv2.boundingRect(lost[roi])
            if c < .24*w or d < .32*unit or _density(lost[roi]) < .052:
                continue
            other = y+h if t<y else y-unit
            if _density(dark[other:other+unit,x:x+w]) < .06:
                continue
            if compact:
                # A compact denominator needs separated, aligned digits
                # above the bar, unlike a crossed-out answer or underline.
                above = kept[other:other+unit,x:x+w]
                if (d < .45*unit or b < 1 or c < .32*w or
                        _density(above) < .07 or cv2.boundingRect(above)[3] < .5*unit):
                    continue
            mean = cv2.mean(rgb[roi],mask=lost[roi])[:3]
            if max(mean)-min(mean)<40:
                add(x+a,t+b,c,d,"operand",.935 if compact else .93)


def _figures(lost, kept, unit, add):
    # Ink-heavy pictograms on primary maths sheets often sit on a scale
    # or above a printed caption. Require some of the structure to remain.
    edge = max(3, int(unit*.3) | 1)
    core = cv2.erode(lost, np.ones((edge, edge), np.uint8))
    for x,y,w,h in _parts(core, unit//2, unit//2):
        if not (1.2*unit <= w < 9*unit and unit <= h < 5*unit):
            continue
        roi = np.s_[y:y+h, x:x+w]
        if _density(core[roi]) < .30 or _density(lost[roi]) < .36:
            continue
        if _density(kept[y+h:y+h+unit, x:x+w]) > .02:
            add(x,y,w,h, "figure", .81)


def _text_gaps(gray, lost, kept, rgb, unit, add):
    # Coloured writing often sits exactly between two printed brackets.
    # Compare hue with the neighbouring surviving type before flagging it.
    H, W = gray.shape
    reach = round(1.8*unit)
    kernel = np.ones((3, reach), np.uint8)
    supported = cv2.bitwise_and(cv2.dilate(kept,kernel,anchor=(0,1)),
                                cv2.dilate(kept,kernel,anchor=(reach-1,1)))
    # Separate overwritten print from a long pen stroke into the margin.
    anchored = cv2.bitwise_and(supported, lost)
    for x, y, w, h in _parts(anchored, max(2, unit//5), max(1, unit//8)):
        if not (.30*unit <= w < 9*unit and .29*unit <= h < 2.25*unit):
            continue
        if x < unit or y < 2*unit or x+w > W-unit or y+h > H-2*unit:
            continue
        roi = np.s_[y:y+h, x:x+w]
        area = cv2.countNonZero(lost[roi])
        density = area/(w*h)
        if density < .095 or area < .073*unit*unit:
            continue
        r = max(h//7, 1)
        r0, r1 = y-r, y+h+r
        l = max(0, x-2*unit)
        end = x+w
        left = np.s_[r0:r1, l:x]
        right = np.s_[r0:r1, end:end+2*unit]
        dl, dr = _density(kept[left]), _density(kept[right])
        if min(dl, dr) < .065 or max(dl, dr) < .10:
            continue
        # Dark page edges and desk grain can act as false text anchors.
        # Require some paper between strokes on both sides of the gap.
        if any(_density(cv2.compare(gray[side], 185, cv2.CMP_GE)) < .12
               for side in (left,right)):
            continue
        m = cv2.mean(rgb[roi], mask=lost[roi])
        s = cv2.mean(rgb[left], mask=kept[left])
        t = cv2.mean(rgb[right], mask=kept[right])
        chroma = abs(m[2]-m[0] - .5*(s[2]-s[0]+t[2]-t[0]))
        if chroma > 56:
            continue
        if abs(m[1]-.5*(s[1]+t[1])) > 65:
            continue
        score = (.40 + min(.18, min(dl, dr)*1.20) + min(.20, density*.55)
                 + min(.15, area/(unit*unit)*.27) - .003*chroma)
        score += min(.015, max(0., dl+dr-.70)*.08)
        if score >= .675:
            add(x, y, w, h, "text", score)


def _small_symbols(dark, lost, kept, rgb, unit, add):
    """Review isolated small components that the longer line/text tests miss."""
    H, W = lost.shape
    contours, _ = cv2.findContours(lost, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    brackets = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 2*unit <= h <= 6*unit and w <= .35*h:
            color = cv2.mean(rgb[y:y+h, x:x+w], mask=lost[y:y+h, x:x+w])[:3]
            if max(color)-min(color) < 65:
                brackets.append((x, y, w, h))
            continue
        # A short operator or raised/lowered index must be separated from a
        # larger pen stroke. Check the surviving neighbours in its own font scale.
        bar = max(4, .35*unit) <= w <= 2*unit and h <= max(2, .22*unit) and w >= 3*h
        small = .18*unit <= w <= .75*unit and .32*unit <= h <= .8*unit
        r, b = x+w, y+h
        if not (bar or small) or min(x,y,W-r,H-b) < unit:
            continue
        roi = np.s_[y:b, x:r]
        area = cv2.countNonZero(lost[roi])
        if area < (.66 if bar else .22)*w*h or area < 4:
            continue
        if cv2.countNonZero(dark[y-1:b+1,x-1:r+1]) > area + 1:
            continue
        color = cv2.mean(rgb[roi], mask=lost[roi])[:3]
        if max(color)-min(color) > 42 or min(color) > 129:
            continue
        if bar:
            top, bottom = kept[y-unit:y-1,x:r], kept[b+1:b+unit,x:r]
            # Vertically stacked operands have ink across several scan lines.
            above, below = (cv2.boundingRect(side)[3] for side in (top,bottom))
            if min(above, below) >= .28*unit and min(_density(top), _density(bottom)) > .09:
                add(x, y, w, h, "fraction", .97)
                continue
            span = max(3, unit//2)
            left, right = kept[y-span:b+span,x-unit:x], kept[y-span:b+span,r:r+unit]
            if min(_density(left), _density(right)) < .07:
                continue
            pair = any(cv2.minMaxLoc(cv2.reduce(side,1,cv2.REDUCE_AVG,dtype=cv2.CV_32F))[1] >= 205
                       for side in (top[-span:], bottom[:span]))
            add(x, y, w, h, "equals" if pair else "minus", .94)
        else:
            # Superscripts/subscripts sit beside a larger, vertically offset
            # base character. Reject aligned text and isolated answer marks.
            left = kept[y-unit:b+unit, x-unit:x]
            dx, dy, dw, dh = cv2.boundingRect(left)
            if not (.65*unit <= dh <= 1.7*unit and dh >= 1.3*h and
                    dx+dw >= .63*unit and dw >= .25*unit and _density(left) > .065):
                continue
            offset = abs((dy + dh/2) - (unit+h/2))
            if .38*dh <= offset <= .86*dh and cv2.countNonZero(lost[y-unit:b+unit,x-unit:x]) <= 2:
                add(x, y, w, h, "script", .89)

    # Paired, tall delimiters may be all that identifies an isolated matrix.
    # Check for entries in both halves, ignoring empty frames and margin rules.
    brackets.sort()
    for i, (x, y, w, h) in enumerate(brackets):
        for l, t, dw, dh in brackets[i+1:i+5]:
            if not 1.5*unit < l-x < 8*unit or max(abs(t-y), abs(t+dh-y-h)) > .45*unit:
                continue
            inside = kept[y:y+h, x+w+1:l-1]
            if min(_density(inside[:h//2]), _density(inside[h//2:])) > .02:
                top = min(y, t)
                add(x, top, l+dw-x, max(y+h,t+dh)-top, "matrix", .99)
                break


def _stacked(gray, white, rgb, unit, add):
    """Review repeated columns of arithmetic, including slightly slanted rules."""
    dark = cv2.compare(gray,185,cv2.CMP_LT)
    if not .025 < _density(dark) < .16:
        return
    # Blue and red pen strokes often intersect the rule and extend into answers.
    red,_,blue=cv2.split(rgb)
    cv2.bitwise_and(dark,cv2.compare(cv2.absdiff(red,blue),35,cv2.CMP_LT),dst=dark)
    width=max(7,int(.6*unit)|1)
    bars=cv2.morphologyEx(dark,cv2.MORPH_CLOSE,np.ones((1,3),np.uint8))
    bars=cv2.dilate(bars,np.ones((3,1),np.uint8))
    centres=cv2.erode(bars,np.ones((1,width),np.uint8))
    H,W=gray.shape
    rows=[]
    for x,y,w,h in _parts(centres,0,0):
        x-=width//2
        w+=width-1
        long=3*unit<=w<=8*unit
        if (not long and w>1.8*unit) or h>(8 if long else 4):
            continue
        if x<unit or x+w>=W-unit or y<3*unit or y+h+unit>=H:
            continue
        top=y-(3 if long else 1)*unit
        bottom=y+h if long else y+h+unit
        above=_density(dark[top:y,x:x+w])
        below=_density(dark[y+h:y+h+unit,x:x+w])
        if not .025<above<.22 or (not long and not .04<below<.28):
            continue
        if _density(dark[y:y+h,x:x+w])<.11: continue
        rows.append((x,y,w,h,top,bottom))
    for i,(x,y,w,h,top,bottom) in enumerate(rows):
        long=w>=3*unit
        low, high = (.70*w, 1.40*w) if long else (.78*w, 1.28*w)
        similar=sum(abs(b-y)<unit*(1.6 if long else 1.2) and abs(a-x)>w*1.3 and low<c<high
                    for a,b,c,_,_,_ in rows[max(0,i-16):i+17])
        if similar < (1 if long else 2):continue
        roi=np.s_[top:bottom,x:x+w]
        missing=cv2.bitwise_and(white[roi],dark[roi])
        n=cv2.countNonZero(missing)
        if n<max(6,.09*cv2.countNonZero(dark[roi])):continue
        line=np.s_[y:y+h,x:x+w]
        fraction=_density(cv2.bitwise_and(white[line],dark[line]))/_density(dark[line])
        if not long and (fraction>.3 or n>.175*w*(bottom-top)):
            # The bar can disappear together with the denominator. Require
            # an intact numerator and two other aligned fraction bars.
            upper = np.s_[top:y,x:x+w]
            if (w < unit or fraction < .7 or _density(dark[upper]) < .05 or
                    cv2.countNonZero(missing[:y-top]) > 2):
                continue
        # Restore only the missing part of the expression, avoiding the
        # student's answer above or below the printed arithmetic.
        dx, dy, dw, dh = cv2.boundingRect(missing)
        if long:
            if n<.11*unit*unit or n>.29*w*(bottom-top): continue
            # Subtraction can lose both digits but leave the rule intact.
            # Avoid mistaking the full-width sides of a diagram for digits.
            if fraction < .12 and (n < .22*unit*unit or dh < .6*unit or
                                   dw > .9*w or dw < .70*dh):
                continue
        elif dh > 1.4*unit or (dh < .30*unit and fraction < .10 and n < .065*unit*unit):
            continue
        elif cv2.minMaxLoc(cv2.reduce(dark[line],1,cv2.REDUCE_AVG,dtype=cv2.CV_32F))[1] < 150:
            continue
        add(x+dx, top+dy, dw, dh, "stack", .96 if long else .94)
    # Entire comparisons may disappear, leaving no surviving anchors at all.
    # Require a repeated baseline of similarly sized, separated ink clusters.
    groups=[]
    neutral=cv2.bitwise_and(dark,white)
    for x,y,w,h in _parts(neutral,unit//2,unit//5):
        if not (3*unit<=w<=8*unit and .8*unit<=h<=1.8*unit):
            continue
        if .06<_density(neutral[y:y+h,x:x+w])<.17:
            groups.append((x,y,w,h))
    for i,(x,y,w,h) in enumerate(groups):
        if sum(abs(y-b)<.7*unit and abs(a-x)>w and abs(d-h)<unit//2 for a,b,c,d in groups[max(0,i-8):i+9])>=2:
            add(x,y,w,h,"stack",.97)


def _formula_gaps(gray, white, rgb, unit, add):
    """Look for pale groups of erased glyphs near surviving mathematical type."""
    # Blur, JPEG colour fringing and fading can leave almost no pixels below
    # the normal dark threshold. Compare with nearby ink on the same line.
    dark = cv2.compare(gray, 182, cv2.CMP_LT)
    lost = cv2.bitwise_and(dark, white)
    if cv2.countNonZero(lost) < .09*unit*unit:
        return
    kept = cv2.bitwise_xor(dark, lost)
    _lost_operands(dark, lost, kept, rgb, unit, add, compact=True)
    sparse = _density(kept) < .095
    H, W = gray.shape
    area = unit * unit
    for x, y, w, h in _parts(lost, unit//2, unit//5):
        if not (.25*unit <= w <= 7*unit and .35*unit <= h <= 3.4*unit):
            continue
        r, b = x+w, y+h
        if min(x,y,W-r,H-b) < unit:
            continue
        roi = np.s_[y:b, x:r]
        n = cv2.countNonZero(lost[roi])
        if n < max(.09*area, .065*w*h):
            continue
        # A missing condition at the end of a formula may only have one
        # neighbour. On crowded sheets require anchors on both sides.
        top, end = y-unit//4, b+unit//4
        left, right = np.s_[top:end, max(0,x-3*unit):x], np.s_[top:end, r:r+3*unit]
        dl, dr = cv2.countNonZero(kept[left])/area, cv2.countNonZero(kept[right])/area
        if max(dl, dr) < .28:
            continue
        # A solitary numeral at the end of a line is often an answer.
        # Require stronger type nearby than for a multi-symbol expression.
        if w <= 1.3*unit and min(dl,dr) < .10 and max(dl,dr) < .48:
            continue
        if dr < .15 and dl >= .28:
            # Two parallel surviving bars directly before a one-sided gap
            # usually indicate the answer after a printed equals sign.
            bars = kept[top:end, max(0,x-unit-unit//2):x]
            line = cv2.reduce(bars, 1, cv2.REDUCE_AVG, dtype=cv2.CV_32F)
            ys = np.flatnonzero(line > 85)
            if len(ys) >= 2 and 2 <= ys[-1]-ys[0] <= .5*unit and np.any(np.diff(ys)>1):
                continue
        above, below = np.s_[y-unit:y, x:r], np.s_[b:b+unit, x:r]
        outside = (cv2.countNonZero(lost[above])+cv2.countNonZero(lost[below]))/area
        if outside > 1.6*n/area:
            continue
        if not sparse and (min(dl,dr)<.22 or w>3*unit or h>2*unit or outside>.25 or
                           cv2.countNonZero(kept[roi]) < .05*area):
            continue
        ink = cv2.mean(rgb[roi], mask=lost[roi])[:3]
        side = left if dl >= dr else right
        near = cv2.mean(rgb[side], mask=kept[side])
        shade = abs(ink[1]-near[1])
        if (max(ink)-min(ink)>76 or shade>40 or
                abs(ink[0]-ink[2]-near[0]+near[2])>40):
            continue
        # Downweight crowded annotations spanning multiple lines.
        vertical = (cv2.countNonZero(kept[above])+cv2.countNonZero(kept[below]))/area
        score = (.84 + min(.07,.11*min(dl,dr)) + min(.04,.08*max(dl,dr)) +
                 .085*min(1.,n/area) - .08*(outside+min(1.,vertical)) - .002*shade)
        if score > .865 and (not sparse or vertical < .3):
            add(x,y,w,h, "formula", min(.97,score))


def _likely_answer(gray, white, unit, kind, x, y, r, b):
    """Check the short list against nearby print, without changing any pixels."""
    if kind not in ("stack", "operand", "formula", "text", "figure"):
        return False
    pad = 2 if kind == "stack" else max(2, unit//3)
    x, y, r, b = x+pad, y+pad, r-pad, b-pad
    h, w, area = b-y, r-x, unit*unit
    if min(h,w) <= 0:
        return False
    side = np.s_[max(0,y-unit):b+unit, max(0,x-unit):r+unit]
    around = gray[side]
    # A textured background has little light paper between the strokes.
    if kind in ("text", "figure", "formula") and h > .6*unit and (around >= 200).mean() < .4:
        return True
    if kind == "figure":
        return False
    patch = gray[y:b,x:r]
    ink = patch < 185
    gone = ink & (white[y:b,x:r] != 0)
    n = np.count_nonzero(gone)
    remain = np.count_nonzero(ink)-n
    if kind == "operand":
        return w < .6*unit and h <= .55*unit and remain == 0
    if kind == "text":
        return remain < .10*n and n < .25*area
    kept = (around < 185) & (white[side] == 0)
    if not n or not kept.any():
        return False
    def anchors(start, stop):
        return np.count_nonzero((gray[y:b,start:stop] < 185) & (white[y:b,start:stop] == 0))
    shade = patch[gone].mean()-around[kept].mean()
    right = anchors(r,r+2*unit)
    if kind == "formula":
        # Large upright answers after a printed expression, or a pen much darker than type.
        return (shade < -45 or (w < .5*unit and h < 1.3*unit and abs(shade) < 6) or
                (right < .08*area and w < 4*unit and
                (h > 1.5*unit or (shade < -25 and n > .4*area))))
    # A tiny fragment away from type needs stronger evidence than a whole digit.
    if w < 1.5*unit and anchors(max(0,x-2*unit),x)+right < .15*area:
        return (n < .24*area and abs(shade) < 18 and remain < .05*area and
                (h >= .35*unit or n < .07*area) and patch[gone].mean() > 60)
    return False


def review_erasures(before, after, masks=(), restores=()):
    """Find a few potential erasures in aligned uint8 RGB previews, without editing."""
    if (not isinstance(before, np.ndarray) or not isinstance(after, np.ndarray)
            or before.shape != after.shape or before.ndim != 3 or before.shape[2] != 3
            or min(before.shape[:2]) == 0 or before.dtype != np.uint8 or after.dtype != np.uint8):
        raise ValueError("误擦检查需要对齐的同尺寸 RGB 图像。")
    h, w = before.shape[:2]
    if max(h, w) > 1200:
        scale = 1200/max(h, w)
        h, w = max(1, round(h*scale)), max(1, round(w*scale))
        before = cv2.resize(before, (w, h), interpolation=cv2.INTER_AREA)
        after = cv2.resize(after, (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY)
    white = cv2.compare(cv2.cvtColor(after, cv2.COLOR_RGB2GRAY), 220, cv2.CMP_GE)
    excluded = [_rect(box, w, h) for group in (masks, restores) for box in group]
    for x, y, r, b in excluded:
        gray[max(0, y-1):b+1, max(0, x-1):r+1] = 255
    dark = cv2.compare(gray, 155, cv2.CMP_LT)
    lost = cv2.bitwise_and(dark, white)
    unit = max(7, round(max(w, h)/78))
    integrity = dict(status="no_findings", counts={}, analysis_size=[w,h])
    if cv2.countNonZero(dark) < max(24, w*h//2000) or max(w,h)<480:
        integrity["status"] = "low_detail"
    candidates = []

    def add(x, y, width, height, reason, score):
        pad = 2 if reason == "stack" else max(2, unit//3)
        box = (max(0, x-pad), max(0, y-pad), min(w, x+width+pad), min(h, y+height+pad))
        if any(box[0]<r and box[1]<b and l<box[2] and t<box[3] for l,t,r,b in excluded):
            return
        if reason not in ("rule", "figure", "minus", "equals", "fraction"):
            # The neutral pixels of a blue pen stroke alone can resemble a
            # denominator. Check the complete missing ink in the original RGB.
            roi = np.s_[y:y+height, x:x+width]
            missing = cv2.bitwise_and(white[roi], cv2.compare(gray[roi], 185, cv2.CMP_LT))
            red, green, blue, _ = cv2.mean(before[roi], mask=missing)
            if (blue-red > 23 and blue-green > 12) or (red-blue > 58 and red-green > 15):
                nearby = before[max(0,y-unit):y+height+unit, max(0,x-unit):x+width+unit]
                r, _, b, _ = cv2.mean(nearby)
                if abs((blue-red)-(b-r)) > 18:
                    return
        candidates.append((score, box, reason))

    if cv2.countNonZero(lost) >= max(3, unit//4):
        kept = cv2.bitwise_xor(dark, lost)
        _broken_rules(dark, lost, kept, unit, False, add)
        _broken_rules(dark, lost, kept, unit, True, add)
        _small_symbols(dark, lost, kept, before, unit, add)
        _lost_operands(dark, lost, kept, before, unit, add)
        _figures(lost, kept, unit, add)
        _text_gaps(gray, lost, kept, before, unit, add)
    _formula_gaps(gray, white, before, unit, add)
    _stacked(gray, white, before, unit, add)
    regions = []
    secondary = []
    selected = []
    for score, (x, y, r, b), kind in sorted(candidates, reverse=True):
        if len(selected) >= 4:
            break
        gap_x, gap_y = (unit, unit//2) if kind == "stack" else (5*unit, 3*unit)
        if any(x < x1+gap_x and x0 < r+gap_x and y < y1+gap_y and y0 < b+gap_y
               for x0, y0, x1, y1 in selected):
            continue
        selected.append((x,y,r,b))
        entry = dict(box=[x/w, y/h, r/w, b/h], kind=kind, reason=REASONS[kind], score=round(score, 3))
        if _likely_answer(gray, white, unit, kind, x, y, r, b):
            secondary.append(entry)
            continue
        regions.append(entry)
        counts = integrity["counts"]
        counts[kind] = counts.get(kind, 0) + 1
    if regions:
        integrity["status"] = "review"
    elif secondary and integrity["status"] != "low_detail":
        integrity["status"] = "optional"
    return {"regions": regions, "secondary": secondary, "integrity": integrity}
