"""Recover printed fraction bars and faint coloured marks in CPU previews."""
import cv2
import numpy as np


def protect_print(gray, mask, logits):
    """Protect printed fractions and diagram labels in neutral documents.

    gray is uint8 and illumination-corrected. mask is uint8 (0, 255) and
    logits are float32 on the same grid. This can only reduce erasure.
    """
    e = max(gray.shape)
    length = max(15, round(.023*e) | 1)
    black = cv2.compare(gray, 130, cv2.CMP_LT)
    # Eroding once finds the centres of straight horizontal runs.
    centre = cv2.erode(black, np.ones((1,length),np.uint8))
    cnt, _ = cv2.findContours(centre,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result = mask.copy()
    radius = max(2,round(e*.003))
    span = max(3,int(e*.016))
    pad = int(e*.014)
    extra = int(e*.010)
    # Coarse previews tend to merge adjacent printed symbols into one
    # apparent pen stroke. Repeated fraction bars share the same baseline.
    small=e<=1100
    fractions=[]
    for c in cnt:
        x,y,w,h = cv2.boundingRect(c)
        x = max(0,x-length//2)
        w = min(gray.shape[1]-x,w+length-1)
        if w>e*.085 and h<e*.01:
            # Guard only a thin graph axis where multiple orthogonal
            # segments cross and are continuous on both sides of the axis.
            rad = round(e*.017)
            if rad<=y<gray.shape[0]-rad:
                vertical = black[y-rad:y+rad,x:x+w]
                if small:
                    vertical=cv2.dilate(vertical,np.ones((1,3),np.uint8))
                span_x = np.flatnonzero(cv2.reduce(vertical,0,cv2.REDUCE_AVG,dtype=cv2.CV_32F)>.90*255)
                if 2<=len(span_x)<w*.12 and (small or span_x[-1]-span_x[0] > 1.5*rad):
                    for col in span_x[np.r_[True,np.diff(span_x)>2]]:
                        cx = x + col
                        roi = np.s_[max(0,y-2*rad):y+2*rad,max(0,cx-2*rad):cx+2*rad]
                        if cv2.minMaxLoc(logits[roi])[1]<3.90:
                            result[roi] = 0
            continue
        if h>e*.006 or w>e*.085:
            continue
        top, left = max(0,y-pad), max(0,x-6)
        patch = np.s_[top:y+h+pad, left:x+w+6]
        if small and x>0 and y>=span and y+h+span<=gray.shape[0] and h<=2:
            line=np.s_[y:y+h,x:x+w]
            if (cv2.mean(gray[line])[0]<80 and cv2.minMaxLoc(logits[line])[1]<1.5
                    and cv2.mean(black[y-span:y,x:x+w])[0]>25
                    and cv2.mean(black[y+h:y+h+span,x:x+w])[0]>25):
                fractions.append((x,y,w,h))
        if not cv2.countNonZero(mask[patch]):
            continue
        # Avoid overriding strong handwriting and bar-like strokes in text.
        peak = cv2.minMaxLoc(logits[patch])[1]
        if peak>5.2933:  # logit(.995)
            continue
        bar = np.s_[y:y+h, x:x+w]
        band = black[max(0,y-radius):y+h+radius, x:x+w]
        if cv2.countNonZero(band)-cv2.countNonZero(black[bar]) > .5*w*radius:
            continue
        if cv2.mean(gray[bar], mask=black[bar])[0]>96:
            continue
        # Require dark strokes both above and below. Otherwise the line
        # may be a blank for a handwritten answer, not a fraction bar.
        top_half = gray[max(0,y-span):y,x:x+w]
        bottom_half = gray[y+h:y+h+span,x:x+w]
        if any(not side.size or cv2.countNonZero(cv2.compare(side,145,cv2.CMP_LT))
               < .075*w*span for side in (top_half,bottom_half)):
            continue
        # A handwritten fraction tends to receive high scores on the bar
        # itself or on nearby symbols. Compute probabilities only locally.
        prob = cv2.divide(1.,cv2.add(cv2.exp(-logits[patch]),1.))
        mean = cv2.mean(prob,mask=black[patch])[0]
        if mean>.80 or (mean>.70 and peak>4.5951):
            continue
        stroke = prob[y-top:y-top+h, x-left:x-left+w]
        if cv2.mean(stroke,mask=black[bar])[0]>.85:
            continue
        result[max(0,y-span):y+h+span, max(0,x-extra):x+w+extra] = 0
    for x,y,w,h in fractions:
        if any(abs(y-b)<=2 and (a>=x+w or x>=a+c) and abs(x-a)<.25*e
               for a,b,c,_ in fractions):
            result[y-span:y+h+span,max(0,x-span):x+w+span]=0
    return result


def sparse_blue(rgb):
    """Is there a sparse population of strongly blue strokes on otherwise neutral paper?"""
    r,g,b=cv2.split(rgb[::4,::4])
    v=cv2.bitwise_and(cv2.compare(cv2.subtract(b,cv2.max(r,g)),40,cv2.CMP_GT),
                      cv2.compare(g,190,cv2.CMP_LT))
    return .0008<cv2.countNonZero(v)/v.size<.015


def indigo_mask(rgb,gray,logits):
    """Remove network-supported indigo strokes while retaining cyan type."""
    r,g,b=cv2.split(rgb)
    chroma=cv2.subtract(b,cv2.max(r,g))
    cyan=cv2.subtract(g,r)
    span=cv2.subtract(b,g)
    def indigo(level,ratio):
        hue=cv2.compare(cyan,cv2.convertScaleAbs(span,alpha=ratio),cv2.CMP_LE)
        return cv2.bitwise_and(hue,cv2.compare(chroma,level,cv2.CMP_GT))
    core=cv2.bitwise_and(indigo(40,.25),cv2.compare(gray,195,cv2.CMP_LT))
    cv2.bitwise_and(core,cv2.compare(logits,-2.,cv2.CMP_GT),dst=core)
    if cv2.countNonZero(core)<.008*gray.size:
        return None
    near=cv2.dilate(core,np.ones((11,11),np.uint8))
    faint=cv2.bitwise_and(cv2.compare(gray,180,cv2.CMP_GT),cv2.compare(logits,0.,cv2.CMP_GT))
    mark=cv2.bitwise_and(near,cv2.bitwise_or(indigo(16,.35),faint))
    keep=cv2.bitwise_or(cv2.compare(gray,145,cv2.CMP_GT),indigo(25,.4))
    return cv2.bitwise_and(cv2.dilate(mark,np.ones((3,3),np.uint8)),keep)


def protect_grid(gray,mask):
    """Keep crossing long printed rules, including where answers touch them."""
    ink=cv2.compare(gray,168,cv2.CMP_LT)
    h=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,60),np.uint8))
    v=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((60,1),np.uint8))
    if cv2.countNonZero(cv2.bitwise_and(h,v))>=12:
        lines=cv2.dilate(cv2.bitwise_or(h,v),np.ones((5,5),np.uint8))
        cv2.bitwise_and(mask,cv2.bitwise_not(lines),dst=mask)
    return mask


def colour_pixels(rgb,red_only):
    r,g,b=cv2.split(rgb)
    red=cv2.subtract(r,cv2.max(g,b))
    signal=red if red_only else cv2.max(red,cv2.subtract(b,cv2.max(r,g)))
    return cv2.compare(signal,19,cv2.CMP_GT)


def protect_tables(rgb,mask):
    """Preserve neutral numbers in ruled tables on pages with coloured answers."""
    h,w=mask.shape
    scale=min(1.,1088/max(w,h))
    reduced=cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else rgb
    gray=cv2.cvtColor(reduced,cv2.COLOR_RGB2GRAY)
    ink=cv2.morphologyEx(cv2.compare(gray,205,cv2.CMP_LT),cv2.MORPH_CLOSE,None)
    contours,tree=cv2.findContours(ink,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    for index,c in enumerate(contours):
        x,y,rw,rh=cv2.boundingRect(c)
        if rw<.25*gray.shape[1] or not 2*rh<rw<12*rh or cv2.contourArea(c)<.72*rw*rh:
            continue
        # Require several closed cells. A box around an answer is insufficient.
        cells=0
        child=tree[0,index,2]
        while child>=0 and cells<5:
            if cv2.contourArea(contours[child])>.006*rw*rh:
                cells+=1
            child=tree[0,child,0]
        if cells>=5:
            roi=np.s_[int(y/scale):round((y+rh)/scale),int(x/scale):round((x+rw)/scale)]
            r,g,b=cv2.split(rgb[roi])
            ink_colour=cv2.max(cv2.subtract(r,cv2.max(g,b)),cv2.subtract(b,cv2.max(r,g)))
            mask[roi][cv2.dilate(ink_colour,None)<35]=0


def recover_colour(rgb,mask,logits,red_only,*,tint=None):
    """Grow coloured marks only where the model has weak support."""
    if tint is None:
        tint=colour_pixels(rgb,red_only)
    if not cv2.countNonZero(tint):
        return mask
    if red_only and cv2.countNonZero(tint)>.01*tint.size:
        return mask
    extra=cv2.bitwise_and(tint,cv2.compare(logits,-5.8 if red_only else -4.1,cv2.CMP_GT))
    result=cv2.bitwise_or(mask,cv2.dilate(extra,np.ones((3,3),np.uint8)))
    if not red_only:
        protect_tables(rgb,result)
    return result
