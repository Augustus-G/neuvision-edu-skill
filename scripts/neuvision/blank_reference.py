"""Recover only erased ink seen in both an exam photo and a matching blank."""
import cv2
import numpy as np

from .page_pair import register_page
from .scan_core import _check_image


def _ink(rgb):
    # Require local contrast as well as darkness. A broad shadow on both
    # photos must not turn into evidence for a handwritten answer.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    size = max(11, round(max(gray.shape) / 75) | 1)
    contrast = cv2.subtract(cv2.blur(gray, (size, size)), gray)
    return cv2.inRange(gray, 0, 169) & cv2.inRange(contrast, 26, 255)


def protect_from_blank(original, cleaned, blank):
    """All boxes use normalized coordinates on the corrected, unmasked page.

    The blank only supplies a stencil. No pixel from another paper is pasted.
    Run the user's restores, replacement text and privacy masks afterwards.
    """
    for image in (original, cleaned, blank):
        _check_image(image)
    if original.shape != cleaned.shape:
        raise ValueError("原卷与去手写结果的尺寸必须一致。")
    report = dict(applied=False, registered=False, restored_pixels=0, warnings=[], regions=[])

    def skip(reason):
        report["warnings"].append(reason)
        return cleaned, report

    source = _ink(original)
    lost = source & cv2.inRange(cv2.cvtColor(cleaned, cv2.COLOR_RGB2GRAY), 214, 255)
    if not cv2.countNonZero(lost):
        return skip("未发现可用空白原卷核对的缺笔，保留去手写结果。")
    try:
        aligned, valid, _ = register_page(original, blank)
    except (ValueError, cv2.error):
        return skip("空白原卷无法对齐，已保留去手写结果。请确认同版、同页和方向。")

    height, width = source.shape
    unit = max(1, round(max(height, width) / 1200))
    stencil = _ink(aligned) & cv2.erode(valid, np.ones((5, 5), np.uint8))
    # Detect different editions even when the heading and layout align.
    missing = stencil & ~cv2.dilate(source, None)
    total = cv2.countNonZero(stencil)
    if total < max(80, source.size // 2000) or cv2.countNonZero(missing) > .16 * total:
        return skip("空白原卷与题面差异较大，未恢复笔画。请核对卷别与页码。")
    report["registered"] = True
    evidence = lost & stencil
    for rgb in (original, aligned):
        red, green, blue = cv2.split(rgb)
        span = cv2.max(cv2.max(red, green), blue) - cv2.min(cv2.min(red, green), blue)
        evidence &= cv2.inRange(span, 0, 42)
    # An unexpectedly large match often means a filled copy was selected.
    if cv2.countNonZero(evidence) > .12 * total:
        return skip("与空白原卷重合的擦除范围过大。请确认参考页未作答，本页未恢复。")

    surviving = _ink(cleaned)
    anchors = surviving & stencil
    mismatch = missing | (surviving & ~cv2.dilate(stencil, None))
    joined = cv2.dilate(evidence, np.ones((6*unit+1, 6*unit+1), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    restore = np.zeros_like(evidence)
    minimum = max(3, round(max(height, width) / 300))
    for x, y, w, h in sorted(map(cv2.boundingRect, contours), key=lambda r: (r[1], r[0])):
        if w > .22*width or h > .08*height:
            continue
        region = np.s_[y:y+h, x:x+w]
        # Nearby bounding boxes may overlap. Never count one stroke twice.
        count = cv2.countNonZero(cv2.subtract(evidence[region], restore[region]))
        if count < minimum or cv2.countNonZero(mismatch[region]) > 2*unit:
            continue
        # Require surviving print nearby, not just a dark pixel crossing
        # another dark pixel in an otherwise empty answer box.
        pad = 25*unit
        around = np.s_[max(0,y-pad):y+h+pad, max(0,x-pad):x+w+pad]
        support = cv2.countNonZero(anchors[around])
        if support < 12*unit or cv2.countNonZero(mismatch[around]) > .12*support:
            continue
        restore[region] = evidence[region]
        report["regions"].append(dict(box=[x/width, y/height, (x+w)/width, (y+h)/height],
                                      pixels=count, reason="原卷与空白页均可见的笔画"))
    if not report["regions"]:
        return skip("缺少可信的重合笔画，已保留去手写结果。请核对公式。")
    result = cleaned.copy()
    cv2.copyTo(original, restore, result)
    report.update(applied=True, restored_pixels=cv2.countNonZero(restore))
    report["warnings"].append(f"已对照空白原卷恢复 {len(report['regions'])} 处笔画，请核对公式和重叠的答案。")
    return result, report
