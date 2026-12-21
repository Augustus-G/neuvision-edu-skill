"""Page-backed PDF scans. Never load PDFium during normal photo startup."""
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path
from threading import RLock

import numpy as np

# PDFium can be called by thumbnails, preview, and the batch writer. All
# native objects, including bitmap buffers, must stay inside this lock.
_lock = RLock()


def _library():
    try:
        import pypdfium2 as pdf
        return pdf
    except (ImportError, OSError) as exc:
        raise RuntimeError("缺少 PDF 组件。请使用 Windows 便携版，或安装 pypdfium2。") from exc


def _stamp(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


@contextmanager
def _open(spec):
    with _lock:
        pdf = _library()
        path = Path(spec["path"])
        if "_pdf_stamp" in spec and tuple(spec["_pdf_stamp"]) != _stamp(path):
            raise ValueError(f"{path.name} 已被修改，请重新导入后再编辑。")
        try:
            with pdf.PdfDocument(path) as doc:
                if pdf.raw.FPDF_GetSignatureCount(doc) or pdf.raw.FPDF_GetSecurityHandlerRevision(doc) >= 0:
                    raise ValueError("不直接编辑加密或已签名的 PDF，请使用有权编辑的普通副本。")
                if not len(doc):
                    raise ValueError("PDF 没有可用页面。")
                yield doc
        except pdf.PdfiumError as exc:
            raise ValueError(f"无法读取或编辑 {path.name}，请检查文件是否损坏、加密或受限。") from exc


def page_numbers(value, count):
    """One-based ranges, in the order given by the teacher."""
    if not value:
        return list(range(1, count+1))
    result = []
    for part in str(value).replace("，", ",").split(","):
        pair = part.strip().split("-")
        if len(pair) > 2 or not all(n.strip().isdecimal() for n in pair):
            raise ValueError("页码格式有误，例如 1,3-5,8。")
        first, last = int(pair[0]), int(pair[-1])
        if not 1 <= first <= last <= count:
            raise ValueError(f"页码应在 1 到 {count} 之间，页码范围请从小到大填写。")
        result.extend(range(first, last+1))
    return result


def pdf_pages(path, *, mode=None, selection=None):
    """Read metadata once. Defer rendering until a page is actually needed."""
    path = Path(path)
    spec = {"path": str(path), "_pdf_stamp": _stamp(path)}
    with _open(spec) as doc:
        count = len(doc)
    if callable(selection):
        selection = selection(path, count) if count > 1 else ""
        if selection is None:
            return []
    return [dict(spec, pdf_page=n, mode=mode or "original", crop="none", rotation=0,
                 corners=None, masks=[], restores=[]) for n in page_numbers(selection, count)]


def native_page(spec):
    return (spec.get("pdf_page") is not None and spec.get("mode") == "original"
            and spec.get("crop") == "none" and spec.get("corners") is None
            and not any(spec.get(k) for k in ("masks", "restores", "text_edits")))


def render_page(spec, edge=None, *, text=False):
    """Return owned, contiguous RGB pixels. Raster-only edits never read source text."""
    with _open(spec) as doc:
        index = spec.get("pdf_page")
        if type(index) is not int or not 1 <= index <= len(doc):
            raise ValueError("PDF 页码超出范围。")
        page = doc[index-1]
        raw = _library().raw
        for i in range(raw.FPDFPage_GetAnnotCount(page)):
            annot = raw.FPDFPage_GetAnnot(page, i)
            try:
                if raw.FPDFAnnot_GetSubtype(annot) == raw.FPDF_ANNOT_WIDGET:
                    raise ValueError("此页包含交互表单，请先另存为普通 PDF。")
            finally:
                raw.FPDFPage_CloseAnnot(annot)
        width, height = page.get_size()
        if not 0 < min(width, height) <= max(width, height) < 1e6:
            raise ValueError("PDF 页面尺寸异常。")
        rotation = spec.get("rotation", 0)
        if not isinstance(rotation, int) or rotation % 90:
            raise ValueError("旋转角度必须是 90° 的整数倍")
        # PDFium rounds up. Keep floating point noise from adding a pixel and
        # triggering a second, slightly blurry resize in the scanner.
        scale = (min(edge or 4096, 4800) - 1e-6) / max(width, height)
        bitmap = page.render(scale=scale, rotation=rotation % 360, rev_byteorder=True, draw_annots=True)
        try:
            pixels = bitmap.to_numpy()[:, :, :3].copy()
        finally:
            bitmap.close()
        if text and native_page(spec):
            return pixels, page.get_textpage().get_text_bounded().strip()
        return pixels, ""


def merge_originals(target, pages, records):
    """Copy only untouched pages. Derive edited pages from the sanitized PDF."""
    if not any(record.get("pdf_native") for record in records):
        return
    staged = target.with_suffix(".merged.pdf")
    with _lock, _library().PdfDocument.new() as out:
        def source(i):
            return pages[i]["path"] if records[i].get("pdf_native") else None

        for path, indices in groupby(range(len(records)), source):
            rows = list(indices)
            with _open(pages[rows[0]] if path else {"path": target}) as doc:
                # Import a run at once to share fonts and other resources.
                selected = [pages[i]["pdf_page"]-1 for i in rows] if path else rows
                out.import_pages(doc, selected)
                if path:
                    for i in rows:
                        rotation = pages[i].get("rotation", 0)
                        if rotation:
                            page = out[i]
                            page.set_rotation((page.get_rotation()+rotation) % 360)
                            page.close()
        if len(out) != len(records):
            raise RuntimeError("合并 PDF 页数异常，已停止导出。")
        out.save(staged)
    staged.replace(target)
