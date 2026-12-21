"""Portable photo scanner. Copy alongside scan_core.py to run without Qt."""
import argparse
from contextlib import nullcontext
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import zlib

import cv2
import numpy as np
from PIL import Image, ImageOps

if __package__:
    from .scan_core import EXAM_MODES, FAST_MODES, MODES, scan_page
else:
    from scan_core import EXAM_MODES, FAST_MODES, MODES, scan_page


def _pdf():
    if __package__:
        from . import pdf_source
    else:
        import pdf_source
    return pdf_source


def source_edge(spec, edge, *, preview=True):
    # Register on the same input grid for previews and standard exports.
    if spec.get("aid", {}).get("kind") == "glare":
        return max(edge, 2400) if edge else None
    return edge if preview else None


def load_preview(spec, edge, *, thumbnail=False):
    if "pdf_page" in spec:
        return _pdf().render_page(spec, edge)[0]
    rotation = spec.get("rotation", 0)
    if not thumbnail and spec["mode"] in FAST_MODES and spec.get("aid", {}).get("kind") != "glare":
        return load_ink_preview(spec["path"], rotation, edge)
    return load_photo(spec["path"], rotation=rotation, max_edge=edge)


def _preview_size(size, edge):
    scale = edge / max(size)
    return tuple(max(1, round(length * scale)) for length in size)


def load_ink_preview(path, rotation, edge):
    """Use scaled JPEG decoding and avoid full-sized RGB copies on WebP."""
    with Image.open(path) as src:
        # Keep transparency, orientation metadata and animation on Pillow's
        # original path. OpenCV builds without WebP support can fall back.
        webp = (src.format == "WEBP" and not src.is_animated
                and "exif" not in src.info and "transparency" not in src.info)
        if (src.format=="JPEG" or webp) and src.mode=="RGB" and rotation%90==0:
            # imdecode honours EXIF orientation before manual rotation.
            size = max(src.size)
            flag = cv2.IMREAD_REDUCED_COLOR_2 if not webp and size >= edge*1.7 else cv2.IMREAD_COLOR
            # Reuse Pillow's open JPEG handle, including on remote folders.
            if src.format == "JPEG" and src.fp is not None:
                src.fp.seek(0)
                encoded = np.frombuffer(src.fp.read(), np.uint8)
            else:
                encoded = np.fromfile(path, np.uint8)
            bgr = cv2.imdecode(encoded, flag)
            if bgr is not None:
                if max(bgr.shape[:2]) > edge:
                    method = cv2.INTER_AREA if webp else cv2.INTER_LINEAR
                    bgr = cv2.resize(bgr, _preview_size(bgr.shape[1::-1], edge), interpolation=method)
                if rotation%360:
                    bgr = cv2.rotate(bgr,{90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,
                                          270:cv2.ROTATE_90_COUNTERCLOCKWISE}[rotation%360])
                return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    return load_photo(path,rotation=rotation,max_edge=edge)


def load_photo(path, *, rotation=0, max_edge=None):
    """Apply EXIF orientation first, then clockwise quarter-turns, then optional preview scaling."""
    if not isinstance(rotation, int) or rotation % 90:
        raise ValueError("旋转角度必须是 90° 的整数倍")
    if max_edge is not None and max_edge < 1:
        raise ValueError("预览尺寸必须大于零")
    with Image.open(path) as source:
        if max_edge is not None and source.format in ("JPEG", "MPO") and max(source.size) > max_edge:
            source.draft(None, _preview_size(source.size, max_edge))
        ImageOps.exif_transpose(source, in_place=True)
        photo = source
        if "A" in photo.getbands() or "transparency" in photo.info:
            rgba = photo if photo.mode == "RGBA" else photo.convert("RGBA")
            photo = Image.new("RGB", source.size, "white")
            photo.paste(rgba, mask=rgba)
            del rgba
        rgb = np.asarray(photo if photo.mode == "RGB" else photo.convert("RGB"))
    if max_edge is not None and max(rgb.shape[:2]) > max_edge:
        rgb = cv2.resize(rgb, _preview_size(rgb.shape[1::-1], max_edge), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(np.rot90(rgb, -rotation // 90))


def _normalized(value, shape):
    try:
        coords = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("选区坐标必须是数字") from exc
    if coords.shape != shape or not np.isfinite(coords).all() or np.any((coords < 0) | (coords > 1)):
        raise ValueError("选区需要完整的 0 到 1 归一化坐标")
    return coords


def _edit_regions(rgb, boxes, reference=None):
    result = rgb.copy()
    h, w = rgb.shape[:2]
    for box in boxes:
        left, top, right, bottom = _normalized(box, (4,)) * (w, h, w, h)
        if left >= right or top >= bottom:
            label = "留白" if reference is None else "还原"
            raise ValueError(f"{label}区域需要从左上到右下的两个不同角点")
        region = np.s_[int(top):int(np.ceil(bottom)), int(left):int(np.ceil(right))]
        result[region] = 255 if reference is None else reference[region]
    return result


def mask_regions(rgb, boxes):
    """Permanently blank rectangles in corrected page coordinates, before OCR or encoding."""
    return _edit_regions(rgb, boxes)


def apply_local_edits(rgb, spec):
    """Set replacement text inside its box, then burn in privacy masks last."""
    edits = spec.get("text_edits")
    if edits is not None and not isinstance(edits, (list, tuple)):
        raise ValueError("text_edits 必须是换字列表。")
    if edits:
        from PIL import ImageDraw
        if __package__:
            from .workbook import _font, _font_file
        else:
            from workbook import _font, _font_file
        page = Image.fromarray(rgb)
        w, h = page.size
        for edit in edits:
            if not isinstance(edit, dict) or "box" not in edit or not isinstance(edit.get("text"), str):
                raise ValueError("每处换字需要矩形 box 和单行字符串 text。")
            x0, y0, x1, y1 = _normalized(edit["box"], (4,)) * (w, h, w, h)
            x, y = int(x0), int(y0)
            width, height = int(np.ceil(x1))-x, int(np.ceil(y1))-y
            text = edit["text"].strip()
            if min(width, height) < 4 or not text or len(text) > 200 or len(text.splitlines()) != 1:
                raise ValueError("请框选更大的区域，每次仅替换一行文字，最多 200 字。")
            if not _font_file() and not text.isascii():
                raise ValueError("需要安装中文字体才能替换文字。")
            patch = Image.new("RGB", (width, height), "white")
            box = _font(100).getbbox(text)
            scale = min((width-2)/max(1, box[2]-box[0]), (height-2)/max(1, box[3]-box[1]))
            font = _font(max(1, int(scale*94)))
            l, t, r, b = font.getbbox(text)
            if b-t < 3 or r-l > width or b-t > height:
                raise ValueError("选区放不下这行文字，请缩短文字或扩大选区。")
            ImageDraw.Draw(patch).text((1-l, (height-b-t)//2), text, fill="#181818", font=font)
            page.paste(patch, (x, y))
        rgb = np.asarray(page)
    return mask_regions(rgb, spec["masks"]) if spec.get("masks") else rgb


def restore_regions(rgb, reference, boxes):
    """Recover selected regions on a copy. Always apply privacy masks afterwards."""
    if not isinstance(reference, np.ndarray) or reference.shape != rgb.shape or reference.dtype != rgb.dtype:
        raise ValueError("还原参考图必须与试卷图像的尺寸和像素类型一致")
    return _edit_regions(rgb, boxes, reference)


def aligned_reference(source, result, corners, max_edge, *, preview=False):
    """Reproduce the exam's geometry on a colour scan of the rotated source.

    corners are the actual pixel coordinates returned by scan_page. An absent
    quad means no crop. Do not run the colour page detector a second time.
    """
    shrink = not preview and 0 < max_edge < 2048
    reference, _ = scan_page(source, mode="color", crop="none", corners=corners,
                             max_edge=2048 if shrink else max_edge, preview=preview)
    # Small practice exports are processed at up to 2048 px before resizing.
    if shrink and max(reference.shape[:2]) > max_edge:
        reference = cv2.resize(reference, result.shape[:2][::-1], interpolation=cv2.INTER_AREA)
    if reference.shape != result.shape:
        raise ValueError("彩色参考与试卷没有对齐，请重新检查四角")
    return reference


def _read_ocr():
    """Create a reader per export. Never touch Qt or share OCR state between workers."""
    if __package__:
        try:
            from .ocr import PageReader
            reader = PageReader(recognition="mobile")
            return reader.read, reader.model_name, []
        except Exception:
            pass  # A portable package might not include the optional ONNX weights.
    exe = shutil.which("tesseract")
    if exe:
        try:
            result = subprocess.run([exe, "--list-langs"], capture_output=True, check=True, timeout=10)
            langs = result.stdout.decode("utf-8", "replace").split()
            lang = "+".join(name for name in ("chi_sim", "chi_tra", "eng") if name in langs)
            if lang:
                note = ["本机 Tesseract 仅启用英文，中文可能无法识别。"] if lang == "eng" else []
                return lambda rgb: _tesseract(exe, lang, rgb), "Tesseract " + lang, note
        except (OSError, subprocess.SubprocessError):
            pass
    return None, None, ["未找到本地 OCR，图像页无文字层。未编辑的 PDF 原页仍保留原文字层。"]


def _tesseract(exe, lang, rgb):
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("无法编码 OCR 图像")
    result = subprocess.run([exe, "stdin", "stdout", "-l", lang, "tsv"], input=encoded.tobytes(),
                            capture_output=True, timeout=120, check=True)
    groups = {}
    for row in result.stdout.decode("utf-8", "replace").splitlines():
        fields = row.split("\t", 11)
        if len(fields) == 12 and fields[0] == "5" and fields[-1].strip():
            x, y, w, h = map(int, fields[6:10])
            line_id = tuple(fields[1:5])
            groups.setdefault(line_id, []).append((fields[11].strip(), float(fields[10]), x, y, x + w, y + h))
    lines = []
    for group in groups.values():
        words, scores, xs, ys, rights, bottoms = zip(*group)
        text = words[0]
        for word in words[1:]:
            text += (" " if text[-1].isascii() and word[0].isascii() else "") + word
        x, y, r, b = min(xs), min(ys), max(rights), max(bottoms)
        lines.append({"text": text, "confidence": sum(scores) / (100 * len(group)),
                      "box": [[x, y], [r, y], [r, b], [x, b]]})
    return lines


class _ScanPDF:
    """Write one raster page at a time, with optional invisible Unicode text."""
    def __init__(self, stream, *, submission_quality=None, checksums=None):
        self.stream = stream
        self.submission_quality = submission_quality
        self.checksums = checksums
        stream.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        self.offsets = [0, 0, 0]  # reserve IDs 1 and 2 for catalog and page tree
        self.pages = []
        self.codes = {}
        self.font = None

    def _object(self, attrs, data=None, number=None):
        if number is None:
            number = len(self.offsets)
            self.offsets.append(0)
        self.offsets[number] = self.stream.tell()
        length = f" /Length {len(data)}" if data is not None else ""
        self.stream.write(f"{number} 0 obj\n<< {attrs}{length} >>\n".encode("ascii"))
        if data is not None:
            self.stream.write(b"stream\n")
            self.stream.write(data)
            self.stream.write(b"\nendstream\n")
        self.stream.write(b"endobj\n")
        return number

    def _image(self, photo, lossless):
        # Binary and low-entropy pages benefit from lossless Flate. For photos
        # retain all pixels and use high-quality JPEG without chroma subsampling.
        w, h = photo.size
        color = "DeviceRGB" if photo.mode == "RGB" else "DeviceGray"
        bits = 1 if photo.mode == "1" else 8
        quality = self.submission_quality
        data = None
        if lossless or bits == 1:
            data, codec = zlib.compress(photo.tobytes(), level=5), "FlateDecode"
        if quality is not None and bits != 1 and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"):
            # OpenCV grows its JPEG output on demand. A fixed-size optimized
            # Pillow encoder buffer can overflow on very noisy phone photos.
            pixels = np.asarray(photo)
            if photo.mode == "RGB":
                pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            ok, jpeg = cv2.imencode(".jpg", pixels, [
                cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
            ])
            if not ok:
                raise OSError("无法压缩页面")
            if data is None or jpeg.nbytes < len(data):
                data, codec = memoryview(jpeg).cast("B"), "DCTDecode"
        elif data is None:
            buf = BytesIO()
            photo.save(buf, "JPEG", quality=quality or 93, subsampling=0)
            data, codec = buf.getvalue(), "DCTDecode"
        if self.checksums is not None:
            # Capture the encoded stream before the writer assigns PDF objects.
            self.checksums.append(zlib.crc32(data))
        return self._object(f"/Type /XObject /Subtype /Image /Width {w} /Height {h} "
                            f"/ColorSpace /{color} /BitsPerComponent {bits} /Filter /{codec}", data)

    def _text(self, lines, w, h):
        # PDF text rendering mode 3 is invisible. Match each OCR line's bounding
        # box in pixel coordinates so copying and highlighting track the scan.
        commands = []
        for line in lines:
            text = line["text"]
            points = np.asarray(line["box"])
            x, y = np.maximum(points.min(axis=0), 0)
            right, bottom = np.minimum(points.max(axis=0), (w, h))
            if right <= x or bottom <= y or not text:
                continue
            codes = "".join(f"{self.codes.setdefault(c, len(self.codes) + 1):04X}" for c in text)
            if len(self.codes) > 65535:
                raise ValueError("文字层的不同字符过多，请分批扫描")
            width = (right - x) / len(text)
            height = bottom - y
            commands.append(f"BT /F 1 Tf 3 Tr {width:.5f} 0 0 {height:.5f} {x:.3f} "
                            f"{h - bottom + .2 * height:.3f} Tm <{codes}> Tj ET")
        return "\n".join(commands)

    def add(self, photo, lines, lossless, *, a4=False, media_size=None):
        w, h = photo.size
        scale = 842 / max(w, h)
        page_w, page_h = (210*72/25.4, 297*72/25.4) if a4 else media_size or (w*scale,h*scale)
        image = self._image(photo, lossless)
        text = self._text(lines, w, h)
        font = ""
        if text:
            if self.font is None:
                self.font = len(self.offsets)
                self.offsets.append(0)
            font = f"/Font << /F {self.font} 0 R >>"
        ops = (f"q {page_w/w:.9f} 0 0 {page_h/h:.9f} 0 0 cm\n"
               f"q {w} 0 0 {h} 0 0 cm /Im Do Q\n{text}\nQ")
        content = self._object("", ops.encode("ascii"))
        self.pages.append(self._object(
            f"/Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.5f} {page_h:.5f}] "
            f"/Resources << /XObject << /Im {image} 0 R >> {font} >> /Contents {content} 0 R"))

    def _font(self):
        # A ToUnicode map decouples search and text extraction from local fonts.
        cmap = ["/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
                "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
                "/CMapName /ScanUnicode def /CMapType 2 def",
                "1 begincodespacerange <0000> <FFFF> endcodespacerange"]
        entries = [f"<{number:04X}> <{c.encode('utf-16be').hex()}>" for c, number in self.codes.items()]
        for start in range(0, len(entries), 100):
            chunk = entries[start:start + 100]
            cmap.extend([f"{len(chunk)} beginbfchar", *chunk, "endbfchar"])
        cmap.append("endcmap CMapName currentdict /CMap defineresource pop end end")
        table = self._object("", "\n".join(cmap).encode("ascii"))
        descriptor = self._object("/Type /FontDescriptor /FontName /Arial /Flags 32 /ItalicAngle 0 "
                                  "/FontBBox [0 -200 1000 800] /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80")
        cid = self._object("/Type /Font /Subtype /CIDFontType2 /BaseFont /Arial /DW 1000 "
                           "/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
                           f"/FontDescriptor {descriptor} 0 R /CIDToGIDMap /Identity")
        self._object("/Type /Font /Subtype /Type0 /BaseFont /Arial /Encoding /Identity-H "
                     f"/DescendantFonts [{cid} 0 R] /ToUnicode {table} 0 R", number=self.font)

    def finish(self):
        if self.font is not None:
            self._font()
        kids = " ".join(f"{p} 0 R" for p in self.pages)
        self._object(f"/Type /Pages /Count {len(self.pages)} /Kids [{kids}]", number=2)
        self._object("/Type /Catalog /Pages 2 0 R", number=1)
        start, count = self.stream.tell(), len(self.offsets)
        self.stream.write(f"xref\n0 {count}\n0000000000 65535 f \n".encode("ascii"))
        for offset in self.offsets[1:]:
            self.stream.write(f"{offset:010d} 00000 n \n".encode("ascii"))
        self.stream.write(f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode("ascii"))


def _encode_page(rgb):
    if np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(rgb[:, :, 0], rgb[:, :, 2]):
        gray = cv2.extractChannel(rgb, 0)
        image = Image.fromarray(gray)
        if not cv2.countNonZero(cv2.inRange(gray, 1, 254)):
            return image.convert("1", dither=Image.Dither.NONE)
        return image
    return Image.fromarray(rgb)


def _regions(spec, key, label):
    boxes = spec.get(key, [])
    if not isinstance(boxes, (list, tuple)):
        raise ValueError(f"{label}区域必须是矩形列表")
    return [_normalized(box, (4,)).tolist() for box in boxes]


def _scan_pair(spec, max_edge, companion, *, review=False):
    if not isinstance(spec, dict) or not spec.get("path"):
        raise ValueError("每页必须提供照片路径 path")
    if "_source_stamp" in spec:
        source = Path(spec["path"])
        stat = source.stat()
        if tuple(spec["_source_stamp"]) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError(f"{source.name} 在导入后发生变化，请重新导入并核对留白和四角。")
    mode, crop = spec.get("mode", "color"), spec.get("crop", "auto")
    rotation, corners = spec.get("rotation", 0), spec.get("corners")
    masks = _regions(spec, "masks", "留白")
    restores = _regions(spec, "restores", "还原")
    if restores and mode not in EXAM_MODES:
        raise ValueError("仅去手写试卷可使用框选还原")
    if restores and crop != "none" and corners is None:
        raise ValueError("还原前请固定四角，或设置 crop=none，以免自动裁切改变位置")
    if (masks or spec.get("text_edits")) and mode == "book":
        raise ValueError("展平会改变图像坐标，请先展平导出，再对结果留白。")
    if (masks or spec.get("text_edits")) and crop != "none" and corners is None:
        raise ValueError("留白前请固定四角，或设置 crop=none，以免自动裁切改变位置")
    if "pdf_page" in spec:
        edge = max(max_edge, 2048) if max_edge and mode in EXAM_MODES else max_edge
        rgb, native_text = _pdf().render_page(spec, edge, text=True)
    else:
        # Bound the memory of a multi-photo registration. Ordinary scans
        # retain their original decoding and export path.
        rgb = load_photo(spec["path"], rotation=rotation, max_edge=source_edge(spec, max_edge, preview=False))
    h, w = rgb.shape[:2]
    if corners is not None:
        corners = (_normalized(corners, (4, 2)) * (w - 1, h - 1)).tolist()
    if "aid" in spec:
        from .scan_aid import scan_with_reference
        result, info = scan_with_reference(spec, rgb, corners=corners, max_edge=max_edge)
    else:
        result, info = scan_page(rgb, mode=mode, crop=crop, corners=corners, max_edge=max_edge,
                                 fingers=spec.get("fingers"))
    if "pdf_page" in spec:
        info.update(pdf_page=spec["pdf_page"], pdf_native=_pdf().native_page(spec))
        if native_text:
            info["_source_text"] = native_text
    actual = info.get("corners")
    reference = None
    if restores or ((companion or review) and mode in EXAM_MODES):
        reference = aligned_reference(rgb, result, actual, max_edge)
    if restores:
        result = restore_regions(result, reference, restores)
        info["restores"] = restores
    if not companion and not review:
        reference = None
    # A redaction always wins, even if a larger restore rectangle includes it.
    result = apply_local_edits(result, spec)
    if reference is not None:
        reference = apply_local_edits(reference, spec)
    if spec.get("text_edits"):
        info["replaced_lines"] = len(spec["text_edits"])
    normalized = None if actual is None else (np.asarray(actual) / (w - 1, h - 1)).tolist()
    info = {**info, "rotation": rotation % 360, "corners_normalized": normalized, "masks": masks}
    if review:
        if __package__:
            from .capture_quality import inspect_quality
            from .ink_review import review_erasures
        else:
            from capture_quality import inspect_quality
            from ink_review import review_erasures
        quality = inspect_quality(rgb)
        details = review_erasures(reference, result, masks, restores) if reference is not None else {"regions": []}
        risks = details["regions"]
        info["review"] = dict(quality=quality, **details)
        info["warnings"] = list(info.get("warnings", [])) + quality["warnings"]
        if risks:
            info["warnings"].append(f"请核对 {len(risks)} 处疑似误擦，位置见 report.json")
        if not companion:
            reference = None
    return result, info, reference


def _scan_one(spec, max_edge):
    result, info, _ = _scan_pair(spec, max_edge, False)
    return result, info


def _require_empty(output):
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("输出路径需要是新目录或空目录，以免覆盖已有文件")


def _publish(staged, output):
    """Check for intervening writes and restore an empty directory on failure."""
    _require_empty(output)
    existed = output.exists()
    if existed:
        output.rmdir()  # Windows does not rename onto even an empty directory.
    try:
        staged.rename(output)
    except OSError:
        if existed and not output.exists():
            output.mkdir()
        raise


def _prepare_page(spec, max_edge, destination, need_rgb=True, companion=False, review=False, snapshot=None):
    start = time.perf_counter()
    rgb, info, reference = _scan_pair(spec, max_edge, companion, review=review)
    photo = _encode_page(rgb)
    if photo.mode == "RGB" and max(photo.size) <= 2400:
        # Lossless PNG. Avoid the extra colour copy on large originals, and
        # leave greyscale and packed one-bit documents in their native modes.
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError("无法编码扫描图像")
        with destination.open("wb") as stream:
            stream.write(memoryview(encoded))
    else:
        photo.save(destination, compress_level=3)
    teaching = _encode_page(reference) if reference is not None else None
    samples = snapshot(rgb, reference) if snapshot else None
    return rgb if need_rgb else None, photo, teaching, info, samples, time.perf_counter() - start


def _submission_limit(mb):
    if isinstance(mb, bool) or not isinstance(mb, (int, float)) or not .1 <= mb <= 100:
        raise ValueError("提交副本大小上限应为 0.1 到 100 MB 之间的数字")
    from decimal import Decimal
    return int(Decimal(str(mb)) * 1_000_000)


def _verify_pages(path, expected, native=()):
    """Reopen finished files before publishing. Photo-only installs may lack PDFium."""
    try:
        reader = _pdf()
        reader._library()
    except (ImportError, RuntimeError):
        return None, {}
    with reader._open({"path": path}) as doc:
        actual = len(doc)
        if actual != expected:
            raise ValueError(f"{path.name} 实际 {actual} 页，与应有的 {expected} 页不符")
        return actual, {i: doc.get_page_size(i) for i in native}


def _submission(staged, records, limit, media, progress, checksums):
    """Re-encode only sanitized PNGs, never inputs or the companion with answers."""
    primary = staged / "scan.pdf"
    trial = staged.parent / "submission.pdf"  # Never publish a partial or oversized trial.
    result = dict(created=False, bytes=0, limit_bytes=limit, rasterized=False, verified_pages=None)
    count = len(records)
    quality = None
    native = any(r.get("pdf_native") for r in records)
    progress(.8, "核对提交副本大小")
    notifying = False
    try:
        size = primary.stat().st_size
        if size <= limit:
            shutil.copyfile(primary, trial)
        else:
            if native and not media:
                return dict(result, message="无法核对原 PDF 纸张尺寸，仅保留主卷。")
            # One page at a time, at the exported pixel dimensions and full chroma.
            # Try high quality first. An oversized prefix cannot fit after adding pages.
            levels = (93, 88, 82, 76)
            for attempt, quality in enumerate(levels):
                with trial.open("wb") as stream:
                    candidate = []
                    pdf = _ScanPDF(stream, submission_quality=quality, checksums=candidate)
                    for i, row in enumerate(records):
                        fraction = (attempt + i / count) / len(levels)
                        notifying = True
                        progress(.8 + .12 * fraction, f"压缩提交副本  第 {i+1} / {count} 页")
                        notifying = False
                        path = staged / row["image"]
                        with Image.open(path) as photo:
                            compact = path.stat().st_size < .35 * photo.width * photo.height
                            pdf.add(photo, row["lines"], lossless=compact, media_size=media.get(i))
                        if stream.tell() > limit:
                            break
                    else:
                        pdf.finish()
                        size = stream.tell()
                        if size <= limit:
                            break
            else:
                return dict(result, message="保持原分辨率和最低清晰度仍超限，未生成提交副本。请提高上限或分批导出。")
        if size != trial.stat().st_size or not 0 < size <= limit:
            raise ValueError("提交副本大小校验失败")
        actual, _ = _verify_pages(trial, count)
        trial.replace(staged / "submission.pdf")
        checksums[trial.name] = checksums["scan.pdf"] if quality is None else candidate
    except InterruptedError:
        raise
    except (OSError, ValueError, RuntimeError, cv2.error):
        if notifying:  # A caller's cancellation must abort the entire export.
            raise
        return dict(result, message="提交副本未通过写入或校验，仅保留主卷。")
    rasterized = quality is not None and native
    message = ("主卷已符合上限，提交副本与主卷相同。" if quality is None else
               "提交副本已压缩，请放大核对小字、笔迹和公式。")
    if rasterized:
        message += "原 PDF 页已转为图片，原文字层和矢量内容请查看主卷。"
    if actual is None:
        message += "缺少 PDF 组件，未复核页数。"
    return dict(result, created=True, bytes=size, message=message, pdf="submission.pdf",
                rasterized=rasterized, verified_pages=actual, jpeg_quality=quality)


def export_scans(pages, output, *, max_edge=2400, ocr=False, progress=None, companion=False, review=False,
                 submission_mb=None, check_pages=False, expected_pages=None, verify_pages=False,
                 review_sheet=False, video=None):
    """Process pages in order. A progress callback may raise to cancel before publication."""
    started = time.perf_counter()
    pages = list(pages)
    if not isinstance(companion, bool):
        raise ValueError("请明确是否另存含笔迹的讲评卷")
    if not pages:
        raise ValueError("请至少选择一张照片")
    budget = _submission_limit(submission_mb) if submission_mb is not None else None
    output = Path(output)
    _require_empty(output)
    progress = progress or (lambda fraction, message: None)
    progress(0, "准备扫描")
    checks = None
    if check_pages or expected_pages is not None:
        if __package__:
            from .page_review import audit_pages
        else:
            from page_review import audit_pages
        checks = audit_pages(pages, expected=expected_pages, progress=lambda f, m: progress(.05*f, m))
    scan_start = .05 if checks is not None else 0
    verify = checks is not None or budget is not None or verify_pages
    scan_end = .8 if budget else .92 if verify else 1
    snapshot = None
    checksums = {}
    if verify:
        if __package__:
            from . import pdf_check
        else:
            import pdf_check
        checksums["scan.pdf"] = []
        if companion:
            checksums["teaching.pdf"] = []
        snapshot = pdf_check.snapshot

    def scan_progress(fraction, message):
        progress(scan_start + (scan_end-scan_start) * fraction, message)

    reader, model, warnings = None, None, []
    reader_pending = bool(ocr)
    records, notes = [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    count = len(pages)
    with TemporaryDirectory(dir=output.parent, prefix=".scan-") as folder:
        staged = Path(folder) / "scans"
        (staged / "pages").mkdir(parents=True)
        # Bound the queue as well as the thread count. Native image decoders
        # and encoders can overlap. Keep OCR and PDF serial in original order.
        # Only one exam can use the model at a time. A second worker can
        # overlap encoding with inference without queuing a third large image.
        limit = 2 if any(isinstance(p, dict) and p.get("mode") in ("book", *EXAM_MODES) for p in pages) else 3
        if any(isinstance(p, dict) and "aid" in p for p in pages):
            limit = 1
        workers = min(count, limit if 0 < max_edge <= 2400 else 1)
        # Never include private reference thumbnails in the published directory.
        samples = Path(folder) / "reference.bin"
        with ((samples.open("wb") if verify else nullcontext()) as reference,
              (staged / "scan.pdf").open("wb") as stream,
              ((staged / "teaching.pdf").open("wb") if companion else nullcontext()) as teaching_stream,
              ThreadPoolExecutor(workers) as pool):
            pdf = _ScanPDF(stream, checksums=checksums.get("scan.pdf"))
            teaching_pdf = _ScanPDF(teaching_stream, checksums=checksums.get("teaching.pdf")) if companion else None
            pending = {}
            for i in range(count):
                n = i + 1
                status = f"第 {n} / {count} 页"
                scan_progress(i / count, "扫描" + status)
                for j in range(i + len(pending), min(count, i + workers)):
                    pending[j] = pool.submit(_prepare_page, pages[j], max_edge,
                                             staged / f"pages/{j+1:03d}.png", reader_pending or reader is not None, companion, review, snapshot)
                rgb, photo, teaching, info, thumbs, prepare_seconds = pending.pop(i).result()
                if verify:
                    reference.write(thumbs[0])
                    if companion:
                        reference.write(thumbs[1])
                tick = time.perf_counter()
                image = f"pages/{n:03d}.png"
                lines = []
                issues = list(info.get("warnings", []))
                original = info.pop("_source_text", "")
                if not original and reader_pending:
                    # Native text stays searchable. Only pay for OCR on the first image page.
                    reader, model, notices = _read_ocr()
                    warnings.extend(notices)
                    reader_pending = False
                if original:
                    info["source_text_lines"] = len(original.splitlines())
                elif reader is not None:
                    scan_progress((i + .6) / count, "识别" + status)
                    try:
                        lines = [line for line in reader(rgb) if line["text"].strip()]
                    except Exception:
                        issues.append("文字识别失败，本页只保留图像。")
                    else:
                        if not lines:
                            issues.append("本页未识别出文字。")
                if lines and info.get("pdf_native"):
                    # A scan-only source gained a searchable layer. Keep that new page.
                    info["pdf_native"] = False
                scan_progress((i + .9) / count, "写入" + status)
                compact = (staged / image).stat().st_size < .35 * photo.width * photo.height
                pdf.add(photo, lines, lossless=compact or bool(info["masks"] or info.get("replaced_lines")))
                if teaching_pdf is not None:
                    # No OCR of the extra handwritten copy. Mixed documents
                    # repeat the same masked non-exam pages in both PDFs.
                    teaching_pdf.add(photo if teaching is None else teaching, [],
                                     lossless=bool(info["masks"]) or (teaching is None and compact))
                if ocr:
                    notes.append(f"第 {n} 页\n" + (original or "\n".join(line["text"] for line in lines)))
                records.append({**info, "image": image, "page": n, "warnings": issues, "lines": lines,
                                "seconds": round(prepare_seconds + time.perf_counter() - tick, 4)})
                warnings.extend(f"第 {n} 页  {issue}" for issue in issues)
                del rgb, photo, teaching
            pdf.finish()
            if teaching_pdf is not None:
                teaching_pdf.finish()
        if any(row.get("pdf_native") for row in records):
            for name in (("scan.pdf", "teaching.pdf") if companion else ("scan.pdf",)):
                _pdf().merge_originals(staged / name, pages, records)
        line_count = sum(len(r["lines"]) + r.get("source_text_lines", 0) for r in records)
        if ocr and line_count:
            (staged / "text.txt").write_text("\n\n".join(notes), encoding="utf-8")
        report = {
            "pages": records, "pdf": "scan.pdf", "max_edge": max_edge, "ocr_requested": ocr,
            "ocr_model": model, "line_count": line_count, "warnings": warnings, "page_workers": workers,
            "seconds": round(time.perf_counter() - started, 4),
        }
        if companion:
            report["companion_pdf"] = "teaching.pdf"
        if checks is not None:
            report["page_check"] = checks
        if verify:
            native = [i for i, row in enumerate(records) if row.get("pdf_native")]
            for i in native:
                for signatures in checksums.values():
                    signatures[i] = None  # Untouched pages use original vectors or image streams.
            try:
                actual, media = _verify_pages(staged / "scan.pdf", count, native)
                backend = _pdf() if actual is not None else None
            except (OSError, RuntimeError, ValueError):
                actual, media, backend = None, {}, _pdf()
                warnings.append("scan.pdf 页数核对失败，请手动检查主卷。")
            report["verified_pages"] = actual
            if budget is not None:
                copy = _submission(staged, records, budget, media, progress, checksums)
                if copy["created"] and any(p.get("mode") in EXAM_MODES for p in pages):
                    message = "提交版沿用试卷去手写设置。需要提交手写作答时，请改用彩色模式。"
                    copy["message"] = message + copy["message"]
                report["submission"] = copy
                if not copy["created"] or copy["rasterized"]:
                    warnings.append(copy["message"])
            audit = pdf_check.verify(backend, staged, samples, checksums, count, progress)
            report["content_check"] = audit
            if audit["status"] == "unavailable":
                warnings.append(audit["message"])
            warnings.extend(issue["message"] for issue in audit["issues"])
            report["seconds"] = round(time.perf_counter() - started, 4)
        if review_sheet:
            from .review_sheet import write_sheet
            write_sheet(staged, report, video)
            report["seconds"] = round(time.perf_counter() - started, 4)
        (staged / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
        )
        progress(1, "扫描完成")
        _publish(staged, output)
    return report


def add_scan_arguments(parser):
    parser.add_argument("photos", nargs="*", type=Path)
    parser.add_argument("--manifest", type=Path, help="扫描草稿 .neuscan 或有序 JSON 页面列表。相对路径以清单目录为准")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pdf-pages", help="PDF 页码，按指定顺序导入，例如 1,3-5,2。默认全部")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--glare-photo", action="append", type=Path,
                           help="同页不同角度的补拍照片，可重复 1 至 3 次，需单张照片输入")
    reference.add_argument("--blank", type=Path, help="试卷模式用同版空白卷辅助核对，限单页输入")
    parser.add_argument("--blank-page", type=int, help="空白 PDF 对应的页码，从 1 开始")
    parser.add_argument("--fingers", action=argparse.BooleanOptionalAction, default=None,
                        help="清理页边手指。书页默认开启，试卷、彩色、灰度和黑白模式可开启")
    parser.add_argument("--mode", choices=MODES, default=None,
                        help="exam 标准去手写，exam_lite 优先 CPU 快扫，exam_guard 加强文字与公式保护，exam_detail 高清精修并尝试 CUDA 复查，exam_accel 使用 PyTorch 蒸馏模型，book 展平书页")
    parser.add_argument("--no-crop", action="store_true")
    parser.add_argument("--rotate", type=int, default=0, help="顺时针旋转，90° 的整数倍")
    parser.add_argument("--max-edge", type=int, help="最长边像素，默认沿用草稿或 2400，0 保持原尺寸")
    parser.add_argument("--ocr", action="store_true", help="尝试识别文字，写入 PDF 搜索层和 text.txt")
    parser.add_argument("--submission-mb", type=float,
                        help="另存限大小的 submission.pdf，范围 0.1 至 100 MB，1 MB 为 1000000 字节")
    parser.add_argument("--check-pages", action="store_true", help="检查页序和照片质量，导出后逐页核对 PDF 内容")
    parser.add_argument("--expected-pages", type=int, help="应有页数，填写后自动检查页序")
    parser.add_argument("--companion", action="store_true",
                        help="同时生成 teaching.pdf 彩色讲评卷，保留试卷笔迹和批改，两版均执行留白。OCR 仅用于主卷。")
    parser.add_argument("--workbook", action="store_true", help="按选区或自动切题并生成 A4 错题本")
    parser.add_argument("--review", action="store_true", help="扫描时记录拍摄质量和试卷疑似误擦位置")
    parser.add_argument("--answer-lines", type=int, choices=range(9),
                        help="错题本默认答题行数，未指定时沿用草稿设置或 3 行。单题设置优先。")
    return parser


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("页面设置有重复字段，请合并后重试。")
    return fields


def _read_manifest(path):
    # Never silently ignore a misspelt privacy mask or page selection.
    pages = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_fields)
    if not isinstance(pages, list):
        raise ValueError("清单需要是 JSON 页面列表")
    allowed = {"path", "pdf_page", "mode", "crop", "rotation", "corners", "fingers", "text_edits",
               "masks", "restores", "question_boxes", "question_lines", "edge", "edge_note",
               "_edit_order", "_extra_boxes", "glare_photos", "blank", "blank_page"}
    for i, page in enumerate(pages, 1):
        if not isinstance(page, dict) or not isinstance(page.get("path"), str) or not page["path"]:
            raise ValueError(f"清单第 {i} 页需要有效的 path 字段")
        unknown = page.keys() - allowed
        if unknown:
            raise ValueError(f"清单第 {i} 页有未知字段 {', '.join(sorted(unknown))}。留白请用 masks。")
        page["path"] = path.parent / page["path"]
        if (page["path"].suffix.lower() == ".pdf") != ("pdf_page" in page):
            raise ValueError(f"清单第 {i} 页的 PDF 文件与 pdf_page 必须同时指定。")
        if "fingers" in page and type(page["fingers"]) is not bool:
            raise ValueError(f"清单第 {i} 页的 fingers 只能填写 true 或 false。")
        if type(page.get("rotation", 0)) is not int or page.get("rotation", 0) % 90:
            raise ValueError(f"清单第 {i} 页的 rotation 应为 90 的整数倍。")
    return pages


def run_scan(args):
    default_lines, default_edge = 3, 2400
    submission_mb = getattr(args, "submission_mb", None)
    check_pages = getattr(args, "check_pages", False)
    expected_pages = getattr(args, "expected_pages", None)
    if getattr(args, "workbook", False) and (submission_mb is not None or check_pages or expected_pages is not None):
        raise ValueError("错题本单独排版，不能同时指定提交副本或页序检查")
    if bool(args.manifest) == bool(args.photos):
        raise ValueError("请提供照片路径或使用 --manifest，二选一")
    selection = getattr(args, "pdf_pages", None)
    if selection is not None:
        if args.manifest:
            raise ValueError("--pdf-pages 不能和 --manifest 同用，请在清单或草稿中逐页选取。")
        if not selection.strip() or not any(Path(p).suffix.lower() == ".pdf" for p in args.photos):
            raise ValueError("--pdf-pages 需要 PDF 文件和有效页码。")
    if args.manifest and args.manifest.suffix.lower() == ".neuscan":
        if __package__:
            from .scan_project import load_project
        else:
            from scan_project import load_project
        project = load_project(args.manifest)
        pages, default_lines, default_edge = project["pages"], project["answer_lines"], project["edge"]
        if (args.mode is not None and any(p["mode"] != args.mode for p in pages)
                or args.rotate or args.no_crop or getattr(args, "fingers", None) is not None):
            raise ValueError("草稿已保存各页扫描效果与位置。请移除冲突选项，或在桌面版修改后另存草稿。")
    elif args.manifest:
        pages = _read_manifest(args.manifest)
    else:
        pages = []
        for path in args.photos:
            if Path(path).suffix.lower() == ".pdf":
                batch = _pdf().pdf_pages(path, mode=args.mode, selection=selection)
                for spec in batch:
                    spec["rotation"] = args.rotate
                pages.extend(batch)
            else:
                pages.append({"path": path})
    max_edge = default_edge if args.max_edge is None else args.max_edge
    glare = getattr(args, "glare_photo", None)
    blank = getattr(args, "blank", None)
    blank_page = getattr(args, "blank_page", None)
    if glare or blank or blank_page is not None:
        if args.manifest or len(pages) != 1:
            raise ValueError("命令行参考文件只适用于单页，请在清单里逐页指定。")
        if blank_page is not None and blank is None:
            raise ValueError("--blank-page 需要同时指定 --blank。")
        if glare:
            pages[0]["glare_photos"] = glare
        if blank:
            pages[0].update(blank=blank, blank_page=blank_page)
    for page in pages:
        is_pdf = "pdf_page" in page
        page.setdefault("mode", args.mode or ("original" if is_pdf else "color"))
        page.setdefault("fingers", getattr(args, "fingers", None))
        page.setdefault("rotation", args.rotate)
        page.setdefault("crop", "none" if args.no_crop or is_pdf else "auto")
        if page.keys() & {"glare_photos", "blank", "blank_page"}:
            if not __package__:
                raise ValueError("使用补拍或空白卷时，请通过 teach.cmd 或 Skill 的 teach.py 扫描。")
            from .scan_aid import reference_files
            if ("glare_photos" in page) == ("blank" in page):
                raise ValueError("请为本页选择同页补拍或空白原卷中的一种。")
            kind = "blank" if "blank" in page else "glare"
            names = [page.pop("blank")] if kind == "blank" else page.pop("glare_photos")
            if not isinstance(names, list) or not all(isinstance(n, (str, Path)) and n for n in names):
                raise ValueError("补拍照片需使用路径列表，空白卷需使用单个文件路径。")
            if args.manifest:
                names = [args.manifest.parent / n for n in names]
            page["aid"] = reference_files(page, kind, names, page.pop("blank_page", None))
    if getattr(args,"workbook",False):
        if args.companion or args.ocr or getattr(args,"review",False):
            raise ValueError("错题本会自动检查试卷误擦。请移除 --review，讲评版和 OCR 需另行扫描。")
        if __package__:
            from .workbook import export_workbook
        else:
            from neuvision.workbook import export_workbook
        lines = args.answer_lines if args.answer_lines is not None else default_lines
        result = export_workbook(pages, args.output_dir, max_edge=max_edge, answer_lines=lines,
                                 review_sheet=True)
        return dict(pages=result["pages"],questions=result["count"],pdf=str(args.output_dir/result["pdf"]),
                    content_check=result["content_check"], review_questions=result["review_questions"],
                    review_sheet=result["review_sheet"], warnings=result["warnings"])
    report = export_scans(pages, args.output_dir, max_edge=max_edge, ocr=args.ocr,
                          submission_mb=submission_mb, check_pages=check_pages, expected_pages=expected_pages,
                          # The minimal two-file photo script ships without the PDF reader.
                          companion=getattr(args, "companion", False), verify_pages=bool(__package__), review_sheet=bool(__package__),
                          review=getattr(args, "review", False) or any(p["mode"] in ("exam_guard", "exam_detail") for p in pages))
    result = {"pages": len(pages), "pdf": str(args.output_dir / "scan.pdf"),
              "line_count": report["line_count"], "warnings": report["warnings"]}
    if any("aid" in p for p in pages):
        result["assistance"] = [
            dict(page=i, kind=a["kind"], applied=a["applied"], regions=len(a["regions"]))
            for i, row in enumerate(report["pages"], 1) if (a := row.get("assistance"))]
    if "companion_pdf" in report:
        result["companion_pdf"] = str(args.output_dir / report["companion_pdf"])
    for key in ("submission", "page_check", "verified_pages", "content_check", "review_sheet"):
        if key in report:
            result[key] = report[key]
    if report.get("submission", {}).get("created"):
        result["submission_pdf"] = str(args.output_dir / report["submission"]["pdf"])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="按顺序将多张照片导出为无水印扫描件")
    add_scan_arguments(parser)
    try:
        print(json.dumps(run_scan(parser.parse_args(argv)), ensure_ascii=False))
        return 0
    except (ValueError, TypeError, RuntimeError, OSError, cv2.error) as exc:
        print(f"扫描失败，{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
