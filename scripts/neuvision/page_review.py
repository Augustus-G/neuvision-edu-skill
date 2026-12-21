"""Read-only CPU analysis of completed previews. No effect on the exported pixels."""
from pathlib import Path
import re
from time import perf_counter
import cv2
import numpy as np

if __package__:
    from .capture_quality import inspect_quality
    from .ink_review import review_erasures
    from .scan_batch import _normalized, aligned_reference, load_preview, mask_regions
    from .scan_core import EXAM_MODES, STUDENT_MODES, _geometry, _order
else:
    from capture_quality import inspect_quality
    from ink_review import review_erasures
    from scan_batch import _normalized, aligned_reference, load_preview, mask_regions
    from scan_core import EXAM_MODES, STUDENT_MODES, _geometry, _order


HEAVY_REMOVAL = .70


def dark_loss(orig, result):
    """Estimate dark ink removed; handwriting-only pages need special review."""
    stride = max(3, max(orig.shape[:2]) // 360)
    base = cv2.cvtColor(orig[::stride, ::stride], cv2.COLOR_RGB2GRAY)
    out = cv2.cvtColor(result[::stride, ::stride], cv2.COLOR_RGB2GRAY)
    dark = base < 165
    count = np.count_nonzero(dark)
    if count > .002 * dark.size:
        return round(float(np.count_nonzero(dark & (out >= 220)) / count), 4)
    return None


def inspect_page(raw, result, page, edge):
    start=perf_counter()
    quality=inspect_quality(raw)
    t1=perf_counter()
    review = {"regions": []}
    removed=None
    if page["mode"] in EXAM_MODES:
        h,w=raw.shape[:2]
        quad=page.get("corners")
        pts=None if quad is None else (np.asarray(quad)*(w-1,h-1)).tolist()
        if page["mode"] in STUDENT_MODES:
            # Match the preview paper correction, without a second full colour scan.
            if __package__:
                from .ink_cpu import _paper
            else:
                from ink_cpu import _paper
            orig = _paper(raw if pts is None and raw.shape == result.shape else _geometry(raw,pts,edge))
        else:
            orig=aligned_reference(raw,result,pts,edge,preview=True)
        review = review_erasures(orig, result, page.get("masks", ()), page.get("restores", ()))
        if not page.get("masks"):
            # Warn about answer-only sheets; never use the ratio to label an
            # answer correct/incorrect or silently remove a page.
            removed=dark_loss(orig,result)
            if removed is not None and removed>HEAVY_REMOVAL:
                quality["codes"].insert(0,"heavy_removal")
                quality["warnings"].insert(0,"去除内容较多，请检查是否为手写答题页")
    end=perf_counter()
    return dict(quality=quality, **review, removed=removed,
                quality_ms=round((t1-start)*1000,3),review_ms=round((end-t1)*1000,3))


def _series(path, page):
    """Use source numbers only, never infer printed pagination from the image."""
    if "pdf_page" in page:
        return ("pdf", path), page["pdf_page"]
    # Exclude time stamps and bucket only the same directory and name pattern.
    number = re.search(r"(?<!\d)([0-9]{1,5})([页頁]?)$", path.stem)
    if number:
        return ("file", path.parent, path.stem[:number.start()], number[2]), int(number[1])
    return None, None


def _page_sample(spec):
    # Work on source thumbnails. Avoid OCR, handwriting removal, book dewarping
    # and even automatic corner detection for pages that have not been opened.
    # Localize capture problems before rectification. A crop or redaction
    # may deliberately hide private content. Never navigate behind it.
    photo = ("pdf_page" not in spec and not spec.get("masks") and not spec.get("text_edits")
             and (spec.get("corners") is None or spec.get("edge") == "自动"))
    rgb = load_preview(spec, 672 if photo else 384, thumbnail=True)
    quality = inspect_quality(rgb) if photo else None
    h, w = rgb.shape[:2]
    if max(h, w) > 384:
        scale = 384 / max(h, w)
        rgb = cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    corners = spec.get("corners")
    if corners is not None:
        points = _normalized(corners, (4, 2)) * (np.array(rgb.shape[1::-1]) - 1)
        rgb = _geometry(rgb, _order(points, rgb.shape), 384)
    if spec.get("masks"):
        rgb = mask_regions(rgb, spec["masks"])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    light, spread = cv2.meanStdDev(gray)
    blank = (not spec.get("text_edits") and light[0, 0] > 220 and spread[0, 0] < 6
             and np.count_nonzero(gray < light[0, 0] - 22) < max(3, gray.size // 12000))
    return rgb, blank, quality


def _fingerprint(rgb):
    """A coarse filter plus the colour image to reject small changed answers."""
    h, w = rgb.shape[:2]
    if w > h:
        rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
    image = cv2.resize(rgb, (240, 240), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    coarse = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    return min(h, w) / max(h, w), coarse, image


def _matches(sample, other):
    ratio, coarse, image = sample
    aspect, hint, ref = other
    if abs(ratio - aspect) > .015:
        return False
    for rotation in (None, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        if rotation in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE) and ratio < .99:
            break
        test = hint if rotation is None else cv2.rotate(hint, rotation)
        if cv2.norm(coarse, test, cv2.NORM_L1) > 3 * coarse.size:
            continue
        diff = cv2.absdiff(image, ref if rotation is None else cv2.rotate(ref, rotation))
        # High global similarity can still hide an edited digit or checkmark.
        if max(cv2.mean(diff)) < 3 and cv2.blur(diff, (3, 3)).max() < 34:
            return True
    return False


def audit_pages(pages, expected=None, progress=None):
    """Flag potential submission problems without changing a page or its order."""
    pages = list(pages)
    count = len(pages)
    if expected is not None and (type(expected) is not int or expected < 1):
        raise ValueError("预计页数需要为正整数")
    if not count:
        raise ValueError("请至少添加一页")
    issues, groups, seen, samples = [], {}, {}, []
    checked = photos = 0

    def flag(kind, rows, message):
        issues.append(dict(kind=kind, pages=rows, message=message))

    if expected is not None and count != expected:
        flag("count", [], f"预计 {expected} 页，当前 {count} 页，请核对总数。")
    for i, page in enumerate(pages, 1):
        if progress:
            progress((i-1) / count, f"正在检查第 {i} / {count} 页")
        try:
            path = Path(page["path"]).resolve()
            rgb, blank, quality = _page_sample(page)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, cv2.error):
            flag("unreadable", [i], f"第 {i} 页无法检查，请确认原件可读并重新导入。")
            continue
        checked += 1
        if quality is not None:
            photos += 1
            for point in quality["locations"]:
                issues.append(dict(kind=point["code"], pages=[i], capture=point,
                                   message=f"第 {i} 页  ·  {point['message']}"))
            for code, tip in zip(quality["codes"], quality["warnings"]):
                if code in ("blur", "dark") and not blank:
                    flag(code, [i], f"第 {i} 页  ·  {tip}")
        group, number = _series(path, page)
        if group:
            # Repeated source numbers from intentional splits are not gaps.
            groups.setdefault(group, {}).setdefault(number, i)
        if blank:
            flag("blank", [i], f"第 {i} 页接近空白，请核对。")
        if any(page.get(k) for k in ("masks", "restores", "text_edits", "question_boxes")):
            continue
        # Imported crops, split spreads and question extracts can share a
        # source without referring to the same content.
        if page.get("corners") is not None and page.get("edge") != "自动":
            continue
        source = (path, page.get("pdf_page"))
        style = (page.get("mode", "color"), page.get("fingers"))
        prior = seen.setdefault((source, style), i)
        if prior != i:
            flag("duplicate", [prior, i], f"第 {prior}、{i} 页来自同一原页，请核对。")
        elif not blank:
            sample = _fingerprint(rgb)
            for j, mode, old in samples:
                if style == mode and _matches(sample, old):
                    flag("similar", [j, i], f"第 {j}、{i} 页内容很相似，请核对是否重复。")
                    break
            else:
                samples.append((i, style, sample))

    for group, positions in groups.items():
        source = "原 PDF 页码" if group[0] == "pdf" else "文件序号"
        ordered = list(positions)
        # Unrelated camera/library IDs often share a prefix. Require a
        # plausible short run unless the numbers explicitly designate pages.
        if group[0] == "file" and group[2] and not group[3]:
            span = max(ordered) - min(ordered) + 1
            if span > 2 * len(ordered):
                continue
        for a, b in zip(ordered, ordered[1:]):
            if a > b:
                x, y = positions[a], positions[b]
                flag("order", [x, y], f"第 {x}、{y} 页的{source}从 {a} 到 {b}，请核对顺序。")
        ordered.sort()
        for a, b in zip(ordered, ordered[1:]):
            if b > a + 1:
                x, y = positions[a], positions[b]
                missing = str(a+1) if b == a+2 else f"{a+1} 至 {b-1}"
                flag("gap", [x, y], f"第 {x}、{y} 页之间的{source}缺少 {missing}，请核对选页。")
    if progress:
        progress(1., "查页完成")
    return dict(count=count, expected=expected, checked=checked, photos=photos, issues=issues)
