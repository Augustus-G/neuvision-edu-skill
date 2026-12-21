"""Compare each finished PDF page to its own post-edit image. No OCR or inference."""
import time
import zlib

import cv2
import numpy as np


_SIDE = 96
_BYTES = _SIDE * _SIDE * 3


def _sample(rgb):
    # Average before comparing. PDFium may antialias vectors, tiny type and hairlines
    # differently from an area reduction of the original, high-resolution scan.
    return cv2.blur(cv2.resize(rgb, (_SIDE, _SIDE), interpolation=cv2.INTER_AREA), (3, 3))


def snapshot(rgb, teaching):
    """Called on the sanitized RGB arrays, before handing any page to the PDF writer."""
    main = _sample(rgb)
    return main, main if teaching is None else _sample(teaching)


def _compare(page, library, expected, signature, positions):
    width, height = page.get_size()
    if not 0 < min(width, height) <= max(width, height) < 1e6:
        raise ValueError("PDF 页面尺寸异常")
    bitmap = page.render(scale=(384 - 1e-6) / max(width, height), rev_byteorder=True, draw_annots=True)
    try:
        actual = _sample(bitmap.to_numpy()[:, :, :3])
    finally:
        bitmap.close()
    diff = cv2.absdiff(expected, actual)
    if actual.min() > 247 and (actual.mean() - expected.mean() > 1.5 or np.count_nonzero(expected < 215) > 15):
        return "blank", "成品接近空白，请核对原扫描页。"
    # Rendered thumbnails alone can miss a one-digit difference between two
    # students' answers on the same form. Also check the actual embedded stream
    # for our own single-image pages, independent of rendering and OCR overlays.
    if signature is not None:
        images = list(page.get_objects(filter=[library.raw.FPDF_PAGEOBJ_IMAGE], max_depth=1))
        if len(images) != 1:
            return "mismatch", "页面图像数量异常。"
        crc = zlib.crc32(images[0].get_data())
        if crc != signature:
            if crc in positions:
                return "wrong_page", f"图像与预期的第 {positions[crc]} 页相同，请检查重页或错序。"
            return "mismatch", "嵌入的图像与写入时不符。"
    if max(cv2.mean(diff)) > 10 or cv2.blur(diff, (4, 4)).max() > 70:
        return "mismatch", "页面内容与扫描结果有明显差异，请核对顺序和图像。"
    return None


def verify(backend, staged, samples, checksums, count, progress):
    """Read one page and its thumbnail at a time. Return findings without altering files."""
    start = time.perf_counter()
    total = count * len(checksums)
    try:
        library = backend._library() if backend is not None else None
    except (ImportError, RuntimeError):
        library = None
    if library is None:
        return dict(status="unavailable", checked=0, total=total, issues=[], seconds=0,
                    message="缺少 PDF 组件，未核对页数和成品内容。请打开 PDF 逐页检查。")
    issues = []
    checked = 0
    stride = _BYTES * (2 if "teaching.pdf" in checksums else 1)
    errors = (library.PdfiumError, ValueError, RuntimeError, OSError, cv2.error, IndexError)

    def flag(name, number, kind, message):
        issues.append(dict(pdf=name, page=number, kind=kind, message=f"{name} 第 {number} 页，{message}"))

    with samples.open("rb") as refs:
        for index, (name, signatures) in enumerate(checksums.items()):
            offset = _BYTES if name == "teaching.pdf" else 0
            positions = {crc: n for n, crc in enumerate(signatures, 1) if crc is not None}
            notifying = False
            try:
                with backend._open({"path": staged / name}) as doc:
                    actual = len(doc)
                    if actual > count:
                        flag(name, count + 1, "extra", f"从此处起多出 {actual-count} 页。")
                    for i in range(count):
                        notifying = True
                        progress(.92 + .08 * ((index*count + i) / total), f"核对成品 {name}  第 {i+1} / {count} 页")
                        notifying = False
                        if i >= actual:
                            flag(name, i+1, "missing", "成品中缺少该页。")
                            continue
                        try:
                            refs.seek(i*stride + offset)
                            expected = np.frombuffer(refs.read(_BYTES), np.uint8).reshape(_SIDE, _SIDE, 3)
                            page = doc[i]
                            try:
                                finding = _compare(page, library, expected, signatures[i], positions)
                            finally:
                                page.close()
                        except errors:
                            flag(name, i+1, "unreadable", "无法完成核对，请手动打开检查。")
                            continue
                        checked += 1
                        if finding:
                            flag(name, i+1, *finding)
            except errors:
                if notifying:  # Cancellation from the export callback must roll back staging.
                    raise
                flag(name, 1, "unreadable", "无法读取成品，请检查整个文件。")
    message = (f"已核对 {checked} / {total} 页次，有 {len(issues)} 项提示。{issues[0]['message']}"
               if issues else f"已逐页核对 {checked} 页次，未发现明显内容差异。")
    return dict(status="review" if issues else "ok", checked=checked, total=total, issues=issues,
                seconds=round(time.perf_counter() - start, 4), message=message)
