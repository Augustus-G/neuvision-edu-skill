"""Optional local reference pages shared by the GUI, Skill and workbook."""
from pathlib import Path

from .scan_core import EXAM_MODES, scan_page


def reference_files(spec, kind, paths, pdf_page=None, *, rotation=0):
    """Bind a single set of sources to this page, never to the whole import."""
    from .scan_project import IMAGE_SUFFIXES, stamp
    if kind == "blank":
        if spec["mode"] not in EXAM_MODES or len(paths) != 1:
            raise ValueError("请在试卷模式下为当前页选择一张同版空白卷。")
    elif kind == "glare":
        if "pdf_page" in spec or not 1 <= len(paths) <= 3:
            raise ValueError("请为一张原始照片添加 1 至 3 张同页补拍照片。")
    else:
        raise ValueError("未知的参考方式。")
    if type(rotation) is not int or rotation not in (0, 90, 180, 270):
        raise ValueError("参考页旋转角度无效。")
    files = []
    seen = {Path(spec["path"]).absolute()}
    for name in paths:
        if not isinstance(name, (str, Path)) or str(name).startswith(("//", "\\\\")):
            raise ValueError("请使用本机参考文件。")
        path = Path(name).absolute()
        if ":" in str(path)[len(path.drive):] or path in seen:
            raise ValueError("请选另一张同一页的照片，不能重复使用相同文件。")
        seen.add(path)
        pdf = path.suffix.lower() == ".pdf"
        if pdf:
            if kind != "blank" or type(pdf_page) is not int or pdf_page < 1:
                raise ValueError("空白 PDF 请用 blank_page 指定从 1 开始的页码。")
        elif path.suffix.lower() not in IMAGE_SUFFIXES or pdf_page is not None:
            raise ValueError("参考照片格式不支持，照片无需指定页码。")
        try:
            current = stamp(path)
        except OSError as error:
            raise ValueError(f"找不到参考文件“{path.name}”，请恢复到原位置或重新选择。") from error
        files.append(dict(path=str(path), stamp=list(current)))
    return dict(kind=kind, files=files, pdf_page=pdf_page, rotation=rotation)


def validate_reference(spec):
    """Do not reuse edits against a replaced source, including a reopened draft."""
    aid = spec["aid"]
    if not isinstance(aid, dict) or not isinstance(aid.get("files"), list):
        raise ValueError("参考页信息不完整，请重新选择。")
    names = []
    for item in aid["files"]:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not Path(item["path"]).is_absolute():
            raise ValueError("参考文件路径无效。")
        names.append(item["path"])
    current = reference_files(spec, aid["kind"], names, aid["pdf_page"], rotation=aid["rotation"])
    if current != aid:
        raise ValueError("参考文件已更改，请重新选择并核对修改位置。")
    return current


def scan_with_reference(spec, rgb, *, corners, max_edge, preview=False):
    """Use supplementary observations only before user restores, text and masks."""
    from .scan_batch import aligned_reference, load_photo
    aid = validate_reference(spec)
    kind = aid["kind"]
    edge = max(rgb.shape[:2])
    turn = aid["rotation"]
    source = rgb
    if kind == "glare":
        from .page_pair import reduce_glare
        photos = [load_photo(f["path"], rotation=turn, max_edge=edge) for f in aid["files"]]
        source, detail = reduce_glare(rgb, photos)
        del photos
        detail["coordinates"] = "rotated_input"
    result, info = scan_page(source, mode=spec["mode"], crop=spec.get("crop", "auto"), corners=corners,
                             max_edge=max_edge, preview=preview, fingers=spec.get("fingers"))
    if kind == "blank":
        from .blank_reference import protect_from_blank
        item = aid["files"][0]
        if aid["pdf_page"] is not None:
            from .pdf_source import render_page
            blank = render_page(dict(path=item["path"], pdf_page=aid["pdf_page"], rotation=turn,
                                     _pdf_stamp=item["stamp"]), max(result.shape[:2]))[0]
        else:
            blank = load_photo(item["path"], rotation=turn, max_edge=max(result.shape[:2]))
        original = aligned_reference(rgb, result, info.get("corners"), max_edge, preview=preview)
        result, detail = protect_from_blank(original, result, blank)
        detail["coordinates"] = "output"
    detail.update(kind=kind, source_count=len(aid["files"]), pdf_page=aid["pdf_page"])
    info["assistance"] = detail
    info["warnings"] = list(detail["warnings"]) + info.get("warnings", [])
    return result, info
