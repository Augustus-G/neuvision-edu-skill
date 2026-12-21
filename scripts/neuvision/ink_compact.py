"""Conservative, single-sheet preview for small CPU configurations.

Use existing compact networks for sparse sheets and tightly cropped exercises.
An ambiguous page falls back to the main model.
"""
import cv2
import numpy as np

if __package__:
    from . import ink_cpu,ink_detail,ink_fractions,ink_speed
else:
    import ink_cpu,ink_detail,ink_fractions,ink_speed

seed_mask = ink_cpu.seed_mask


def cyan_print(rgb):
    """Require a green component across blue print before protecting it.

    Vivid ballpoint ink can occupy several horizontal bands too. When its
    hue is predominantly indigo, use the main network at the original grid.
    """
    r,g,b=cv2.split(rgb[::4,::4])
    span=cv2.subtract(b,r)
    marks=cv2.bitwise_and(cv2.compare(span,55,cv2.CMP_GE),cv2.compare(r,169,cv2.CMP_LT))
    teal=cv2.compare(cv2.subtract(g,r),cv2.convertScaleAbs(span,alpha=.35),cv2.CMP_GT)
    return cv2.countNonZero(cv2.bitwise_and(marks,teal))>.50*cv2.countNonZero(marks)


def use_main_for_blue(rgb):
    path=ink_cpu.model_path(True,1)
    return path.name=="ink-cpu-color.onnx" and ink_speed.enabled(path) and not cyan_print(rgb)


def candidate(rgb):
    h,w=rgb.shape[:2]
    if 800<=w<=1088 and h<.5*w and cyan_print(rgb):
        return "red"
    if not (h>w and 800<=h<=1088):
        return None
    if w>=.5*h and ink_detail.sparse_blue(rgb):
        return "colour"
    # Test whitespace between rows away from the table/background at the edges.
    area=rgb[h//12:-h//12,w//20:-w//20]
    small=cv2.resize(area,(256,256),interpolation=cv2.INTER_AREA)
    grey=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
    dark=cv2.compare(grey,175,cv2.CMP_LT)
    rows=cv2.reduce(dark,1,cv2.REDUCE_MAX)
    if cv2.countNonZero(rows)<.68*len(rows) and cv2.countNonZero(dark)<.075*dark.size:
        return "open"
    if w<.6*h:
        ink=cv2.compare(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),145,cv2.CMP_LT)
        # Detect local bands of type. A sideways phone crop often contains
        # long columns of small characters instead of horizontal rows.
        def bands(image):
            contrast=cv2.subtract(cv2.blur(image,(81,6)),cv2.blur(image,(81,30)))
            return cv2.mean(cv2.subtract(contrast,35))[0]
        rows,cols=bands(ink),bands(cv2.transpose(ink))
        if max(rows,cols)>.15:
            return "sideways" if cols>1.45*rows else "exercise"
    return None


def pen_mask(gray,chroma,logits,kernel,*,faint=False):
    # Recover a weak colour rim only near a predicted pen core. Keep neutral
    # dark strokes even where the handwritten answer touches a printed digit.
    core=cv2.bitwise_and(cv2.compare(chroma,22,cv2.CMP_GT),cv2.compare(logits,-3.,cv2.CMP_GT))
    near=cv2.dilate(core,np.ones((9,9),np.uint8))
    colour=cv2.compare(chroma,9 if faint else 10,cv2.CMP_GT)
    rim=cv2.bitwise_and(near,colour)
    if faint:
        fade=cv2.bitwise_and(cv2.compare(logits,1.,cv2.CMP_GT),cv2.compare(gray,56,cv2.CMP_GT))
        keep=cv2.bitwise_or(colour,cv2.compare(gray,130,cv2.CMP_GT))
        return cv2.bitwise_and(cv2.dilate(rim,kernel),cv2.bitwise_or(keep,fade))
    keep=cv2.bitwise_or(cv2.compare(chroma,24,cv2.CMP_GT),cv2.compare(gray,150,cv2.CMP_GT))
    return cv2.bitwise_and(cv2.dilate(rim,kernel),keep)


def answer_boxes(gray,logits,mask):
    """Keep the printed outline of repeated square answer boxes."""
    ink=cv2.compare(gray,190,cv2.CMP_LT)
    contours,_=cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    boxes={}
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if not (22<=min(w,h) and max(w,h)<=45 and min(w,h)>.85*max(w,h)):
            continue
        if cv2.contourArea(c)<.78*w*h:
            continue
        inside=np.s_[y+3:y+h-3,x+3:x+w-3]
        # Filled tiles and solid icons are not answer cells.
        if not .02<cv2.countNonZero(ink[inside])/ink[inside].size<.22:
            continue
        # Inner and outer contours can describe the same printed square.
        if any(abs(x-a)<4 and abs(y-b)<4 for a,b in boxes):
            continue
        boxes[x,y]=(inside,cv2.minMaxLoc(logits[inside],mask=ink[inside])[1])
        if len(boxes)>100:
            return
    if sum(score>1. for _,score in boxes.values())<3:
        return
    # On illustration-heavy worksheets prefer the explicitly detected
    # interiors; the connecting lines and captions can also resemble ink.
    mask.fill(0)
    for inside,score in boxes.values():
        if score>-1.5:
            mask[inside]=cv2.compare(logits[inside],-5.,cv2.CMP_GT)


def worksheet_mask(gray,tint,logits,kernel):
    """Resolve ambiguous colour pages with the existing full-grid scores.

    Ballpoint strokes tend to agree with the network across several rows.
    If the blue comes from illustrations instead, seek neutral pencil strokes
    and guard printed colours, fraction bars and square response cells.
    """
    blue,saturation,chroma=tint
    support=cv2.bitwise_and(blue,cv2.compare(logits,-1.,cv2.CMP_GT))
    count=cv2.countNonZero(blue)
    if cv2.countNonZero(support)>.35*count:
        neutral=cv2.bitwise_and(cv2.compare(gray,125,cv2.CMP_LT),cv2.compare(chroma,16,cv2.CMP_LT))
        black=cv2.countNonZero(cv2.bitwise_and(neutral,cv2.compare(logits,3.9,cv2.CMP_GT)))
        if black>.001*gray.size or sum(cv2.countNonZero(p)>.04*count for p in np.array_split(support,6))<3:
            return None
        return pen_mask(gray,chroma,logits,kernel,faint=True),"blue-answers"
    strong=cv2.compare(logits,2.35,cv2.CMP_GT)
    near=cv2.dilate(strong,np.ones((17,17),np.uint8))
    weak=cv2.bitwise_and(near,cv2.compare(logits,-.6,cv2.CMP_GT))
    mask=cv2.dilate(weak,kernel)
    art=cv2.dilate(cv2.compare(saturation,18,cv2.CMP_GT),np.ones((7,7),np.uint8))
    cv2.bitwise_and(mask,cv2.bitwise_not(art),dst=mask)
    if count>.3*cv2.countNonZero(cv2.compare(gray,125,cv2.CMP_LT)):
        answer_boxes(gray,logits,mask)
    mask=ink_fractions.protect(gray,mask,logits)
    mask=ink_fractions.short_fractions(gray,mask,logits)
    return ink_detail.protect_print(gray,mask,logits),"neutral-answers"


def blue_mask(gray,tint,logits,kernel):
    # A repeated weak blue cast or a coloured logo alone must not authorize
    # erasure. Require model support on a majority of saturated pen pixels.
    blue,saturation=tint[:2]
    count=cv2.countNonZero(blue)
    if count<.0008*blue.size or count>.025*blue.size:
        return None
    support=cv2.bitwise_and(blue,cv2.compare(logits,-1.,cv2.CMP_GT))
    if cv2.countNonZero(support)<.70*count:
        return None
    dark=cv2.compare(gray,125,cv2.CMP_LT)
    black=cv2.countNonZero(cv2.bitwise_and(dark,cv2.compare(logits,3.9,cv2.CMP_GT)))
    dark_n=cv2.countNonZero(dark)
    if black>.003*gray.size and black>.045*dark_n:
        # Do not extend the mask into neutral type that the network assigns
        # less than 10% probability, even one pixel away from a seed.
        mask=seed_mask(logits,-.40,kernel)
        cv2.bitwise_and(mask,cv2.compare(logits,ink_cpu._logit(.10),cv2.CMP_GT),dst=mask)
        extra=cv2.bitwise_and(cv2.compare(saturation,19,cv2.CMP_GT),cv2.compare(logits,-4.1,cv2.CMP_GT))
        cv2.bitwise_or(mask,cv2.dilate(extra,kernel),dst=mask)
        return ink_detail.protect_print(gray,mask,logits),"mixed"
    if dark_n>.025*gray.size or black>.00045*gray.size:
        if len(tint)==3 and black<.001*gray.size:
            # Distinguish dispersed blue answers from a single coloured logo.
            if sum(cv2.countNonZero(part)>.05*count for part in np.array_split(support,6))>=3:
                return pen_mask(gray,tint[2],logits,kernel),"ballpoint"
        return None
    # Faint print and vivid annotations: weak chroma must be next to a
    # recognised coloured stroke. Preserve isolated, neutral printed text.
    seed=cv2.bitwise_and(cv2.compare(saturation,20,cv2.CMP_GT),cv2.compare(logits,-2.,cv2.CMP_GT))
    growth=cv2.bitwise_and(cv2.dilate(seed,np.ones((7,7),np.uint8)),cv2.compare(saturation,14,cv2.CMP_GT))
    mask=cv2.bitwise_or(seed_mask(logits,3.89,kernel),cv2.dilate(growth,kernel))
    return mask,"colour"


def open_mask(gray,logits,kernel):
    h,w=gray.shape
    body=np.s_[h//12:-h//12,w//20:-w//20]
    dark=cv2.compare(gray[body],160,cv2.CMP_LT)
    if cv2.countNonZero(dark)>.07*dark.size:
        return None
    votes=cv2.bitwise_and(dark,cv2.compare(logits[body],.5,cv2.CMP_GT))
    if cv2.countNonZero(votes)>.001*dark.size:
        return None
    # Sparse question sheet. An isolated label should not be mistaken for
    # a short answer. A broad or uncertain response uses the full network.
    mask=seed_mask(logits,2.2,kernel)
    return ink_detail.protect_print(gray,mask,logits),"open"


def protect_math_rows(gray, logits, mask):
    """Guard grouped symbols when a sparse worksheet loses dark type."""
    dark = cv2.bitwise_and(cv2.compare(gray, 90, cv2.CMP_LT), mask)
    if cv2.countNonZero(dark) < .003 * gray.size:
        return mask
    # Follow the row of strongly supported print across short gaps between
    # operators. Do not protect isolated answers above long blank rules.
    anchor = cv2.bitwise_and(cv2.compare(gray, 155, cv2.CMP_LT),
                             cv2.compare(logits, -2., cv2.CMP_LT))
    groups = cv2.compare(cv2.blur(anchor, (23, 11)), 8, cv2.CMP_GT)
    rows = cv2.dilate(groups, np.ones((25, 137), np.uint8))
    strokes = cv2.dilate(cv2.compare(gray, 204, cv2.CMP_LT), np.ones((3, 1), np.uint8))
    lines = cv2.morphologyEx(strokes, cv2.MORPH_OPEN, np.ones((1, 48), np.uint8))
    above = cv2.dilate(lines, np.ones((32, 13), np.uint8), anchor=(6, 0))
    rows[above > 0] = 0
    return ink_fractions.short_fractions(gray, cv2.bitwise_and(mask, cv2.bitwise_not(rows)), logits)


def exercise_mask(gray,votes,kernel):
    # A strong seed may recruit neighbouring weak fragments of the answer.
    core=cv2.compare(votes,2.5,cv2.CMP_GT)
    near=cv2.dilate(core,np.ones((21,21),np.uint8))
    mask=cv2.dilate(cv2.bitwise_and(near,cv2.compare(votes,-1.,cv2.CMP_GT)),kernel)
    # A chart or closed geometry figure can look handwritten to the model.
    ink=cv2.compare(gray,155,cv2.CMP_LT)
    connected=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_=cv2.findContours(connected,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    edge=max(gray.shape)
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if min(w,h)>.055*edge and max(w,h)<.45*edge and cv2.contourArea(c)>.29*w*h:
            # Also keep adjacent labels and circled figure numbers.
            pad=round(.026*edge) if max(w,h)<.11*edge else 8
            mask[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]=0
    # Exclude large regions of dense texture, including QR codes.
    texture=cv2.compare(cv2.blur(ink,(43,43)),115,cv2.CMP_GT)
    cv2.bitwise_and(mask,cv2.bitwise_not(cv2.dilate(texture,np.ones((41,41),np.uint8))),dst=mask)
    return ink_detail.protect_print(gray,mask,votes)


def try_preview(rgb,n,*,illustrated=False):
    path=ink_cpu.model_path(True,1)
    if path.name!="ink-cpu-color.onnx" or not ink_speed.enabled(path):
        return None
    scene="illustrated" if illustrated else candidate(rgb)
    if scene is None:
        return None
    crop=scene in ("exercise","sideways","illustrated")
    if crop:
        path=ink_cpu.WEIGHTS/"ink-formula.onnx"
        if not path.is_file():
            return None
    net,sha,engine=ink_cpu.preview_session(path,n)
    if engine is None or sha!=(ink_cpu.FORMULA_HASH if crop else ink_cpu.COLOR_HASH):
        return None
    src=cv2.rotate(rgb,cv2.ROTATE_90_COUNTERCLOCKWISE) if scene=="sideways" else rgb
    gray=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY)
    if crop:
        src=cv2.cvtColor(cv2.GaussianBlur(gray,(3,3),.95),cv2.COLOR_GRAY2RGB)
    tint=lifted=None
    def prepare():
        nonlocal tint,lifted
        if scene=="colour":
            r,g,b=cv2.split(rgb)
            blue=cv2.subtract(b,cv2.max(r,g))
            saturation=cv2.max(blue,cv2.subtract(r,cv2.max(g,b)))
            tint=(cv2.compare(blue,25,cv2.CMP_GT),saturation,blue)
        lifted=cv2.LUT(rgb,ink_cpu._LIFT)
    logits,wh=engine.forward(net,src,1088,during=prepare)
    kernel=np.ones((3,3),np.uint8)
    if crop:
        # On small colour pages an illustration can produce strong votes
        # over its entire bounding box, even between the coloured pixels.
        if illustrated:
            r,g,b=cv2.split(rgb)
            cyan=cv2.compare(cv2.subtract(cv2.min(g,b),r),24,cv2.CMP_GT)
            logits=logits.copy()
            logits[cv2.dilate(cyan,np.ones((17,17),np.uint8))!=0]=-10.
            # Coloured corrections may cross neutral type. Require local
            # chroma support for all but the strongest neutral strokes.
            pen=cv2.max(cv2.subtract(r,cv2.max(g,b)),cv2.subtract(b,cv2.max(g,r)))
            broad=cv2.morphologyEx(pen,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
            pen[cv2.dilate(broad,np.ones((15,15),np.uint8))>30]=0
            mask=np.zeros_like(gray)
            # Isolated peaks on repeated numerals and icons are common on
            # larger colourful spreads. Require evidence beyond a few dots.
            strong = cv2.countNonZero(cv2.compare(logits, 5., cv2.CMP_GT))
            supported = max(gray.shape) <= 640 or strong >= .00004 * gray.size
            if supported and cv2.countNonZero(cv2.compare(logits,4.,cv2.CMP_GT))>=12:
                mask=pen_mask(gray,pen,logits,kernel)
                if strong >= 12:
                    neutral=exercise_mask(gray,logits,kernel)
                    cv2.bitwise_or(mask,cv2.bitwise_and(neutral,cv2.compare(logits,2.,cv2.CMP_GT)),dst=mask)
        else:
            mask=exercise_mask(gray,logits,kernel)
        if scene=="sideways":
            mask=cv2.rotate(mask,cv2.ROTATE_90_CLOCKWISE)
        result=mask,scene
    elif scene=="red":
        r,g,b=cv2.split(rgb)
        red=cv2.subtract(r,cv2.max(g,b))
        # Exclude broad warm-coloured areas such as hands and illustrations.
        broad=cv2.morphologyEx(red,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
        mask=pen_mask(gray,cv2.subtract(red,broad),logits,kernel)
        if cv2.countNonZero(mask)<.0003*gray.size:
            return None
        result=mask,scene
    else:
        result=blue_mask(gray,tint,logits,kernel) if scene=="colour" else open_mask(gray,logits,kernel)
        if result is None and scene=="colour":
            result=worksheet_mask(gray,tint,logits,kernel)
        elif result is None:
            # A sparsely printed sheet with sizeable pencil answers. Reuse
            # the colour net's scores instead of starting a second network.
            mask=seed_mask(logits,.25,kernel)
            mask=ink_detail.protect_print(gray,mask,logits)
            result=protect_math_rows(gray,logits,mask),"pencil"
    if result is None:
        return None
    mask,mode=result
    fraction=cv2.countNonZero(mask)/mask.size
    if illustrated and fraction>.08:
        mask.fill(0)
        fraction=0.
    elif fraction>.20 or (not fraction and scene=="colour"):
        return None
    model="NEUVision/InkFormula" if crop else "NEUVision/InkMobile"
    info=ink_cpu._cpu_info(model,sha,n,wh,engine,blue_print_protected=False,
                           color_cast_compensated=False,preview_route=mode)
    if illustrated:
        info["warnings"].append("彩色练习页已优先保留题面，可能留有手写。请放大核对预览和导出结果。")
    return ink_cpu._preview_result(rgb,mask,lifted,info,fraction=fraction)
