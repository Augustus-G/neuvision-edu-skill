"""Local scan recipes and optional, portable snapshots of their originals."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile, TemporaryDirectory

if __package__:
    from .scan_core import MODES, EXAM_MODES
    from .scan_batch import _normalized, _unique_fields
else:
    from scan_core import MODES, EXAM_MODES
    from scan_batch import _normalized, _unique_fields

FORMAT = "NEUVision/scan-1"
ARCHIVE_FORMAT = "NEUVision/archive-1"
ARCHIVE_DRAFT = "教学扫描.neuscan"
INVENTORY = "原件校验.json"
MAX_BYTES = 16 * 1024 * 1024
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
BOXES = ("masks", "restores", "question_boxes", "_extra_boxes")
EDITS = ("masks", "restores", "text_edits")
FIELDS = ("mode", "rotation", "crop", "corners", "fingers", "edge", "edge_note",
          "pdf_page", "text_edits", "_edit_order", "question_lines", *BOXES)


def stamp(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def _check(condition):
    if not condition:
        raise ValueError("草稿中的页面或编辑设置无效。原件未改变。")


def _box(value):
    x, y, r, b = _normalized(value, (4,))
    _check(x < r and y < b)
    return [float(x), float(y), float(r), float(b)]


def validate_question_lines(page):
    """Only bind overrides to an explicit, ordered list of selected rectangles."""
    if "question_lines" not in page:
        return
    lines = page["question_lines"]
    boxes = page.get("question_boxes")
    if not isinstance(lines, list) or not isinstance(boxes, (list, tuple)) or len(lines) != len(boxes):
        raise ValueError("逐题答题行数应与本页已选题目一一对应。")
    if any(n is not None and (type(n) is not int or not 0 <= n <= 8) for n in lines):
        raise ValueError("每题答题行数应为 0 至 8 的整数，跟随整卷默认值时填 null。")


def _page(raw, stamps, *, loading):
    _check(isinstance(raw, dict))
    source = raw["path"]
    _check(isinstance(source, (str, Path)) and source and not str(source).startswith(("//", "\\\\")))
    path = Path(source)
    _check(not loading or path.is_absolute())
    path = path.absolute()
    _check(path.suffix.lower() in (*IMAGE_SUFFIXES, ".pdf") and ":" not in str(path)[len(path.drive):])
    page = {k: raw[k] for k in FIELDS if k in raw}
    page["path"] = str(path)
    pdf = path.suffix.lower() == ".pdf"
    _check(pdf == ("pdf_page" in page))
    if pdf:
        _check(type(page["pdf_page"]) is int and page["pdf_page"] > 0)
    if path not in stamps:
        try:
            stamps[path] = stamp(path)
        except OSError as error:
            raise ValueError(f"找不到原件“{path.name}”。请先恢复到原位置。") from error
    actual = stamps[path]
    reference = raw["source_stamp"] if loading else raw.get("_pdf_stamp", raw.get("_source_stamp", actual))
    if tuple(reference) != actual:
        raise ValueError(f"原件“{path.name}”已更改。为防止裁切和留白错位，请恢复原件或重新导入。")
    if loading:
        page["_pdf_stamp" if pdf else "_source_stamp"] = actual
    else:
        page["source_stamp"] = actual
    _check(page["mode"] in MODES and page["crop"] in ("auto", "none"))
    if "aid" in raw:
        if not __package__:
            raise ValueError("含参考文件的草稿请通过桌面版或 Skill 扫描。")
        from .scan_aid import validate_reference
        page["aid"] = validate_reference(raw)
    _check(type(page["rotation"]) is int and page["rotation"] in (0, 90, 180, 270))
    _check("fingers" not in page or isinstance(page["fingers"], bool))
    _check(isinstance(page.get("edge", ""), str) and isinstance(page.get("edge_note", []), list))
    _check(all(isinstance(s, str) for s in page.get("edge_note", [])))
    if page["corners"] is not None:
        page["corners"] = _normalized(page["corners"], (4, 2)).tolist()
    for key in BOXES:
        if key in page:
            _check(isinstance(page[key], list))
            page[key] = [_box(b) for b in page[key]]
    validate_question_lines(page)
    _check("masks" in page and "restores" in page)
    _check(not page["restores"] or page["mode"] in EXAM_MODES)
    if "text_edits" in page:
        _check(isinstance(page["text_edits"], list))
        items = []
        for edit in page["text_edits"]:
            text = edit["text"]
            _check(isinstance(text, str) and text.strip() and len(text) <= 200 and "\n" not in text)
            items.append(dict(box=_box(edit["box"]), text=text))
        page["text_edits"] = items
    edits = {k: len(page[k]) for k in EDITS if page.get(k)}
    if edits:
        _check(page["mode"] != "book" and page["crop"] == "none")
    if "_edit_order" in page:
        _check(isinstance(page["_edit_order"], list) and Counter(page["_edit_order"]) == edits)
    return page


def _validated(data, *, loading):
    _check(isinstance(data, dict) and data["format"] == FORMAT)
    pages = data["pages"]
    _check(isinstance(pages, list) and 0 < len(pages) <= 10000)
    _check(type(data["row"]) is int and 0 <= data["row"] < len(pages))
    _check(type(data["answer_lines"]) is int and 0 <= data["answer_lines"] <= 8)
    _check(data["edge"] in (1600, 2400, 3600))
    limit = data["submission_mb"]
    _check(limit is None or (type(limit) in (float, int) and 0.1 <= limit <= 100))
    stamps = {}
    return dict(format=FORMAT, pages=[_page(p, stamps, loading=loading) for p in pages],
                row=data["row"], edge=data["edge"], answer_lines=data["answer_lines"], submission_mb=limit)


def _read(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    _check(len(raw) <= MAX_BYTES)
    return raw


def _encoded(data):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")
    _check(len(encoded) <= MAX_BYTES)
    return encoded


def _snapshot_name(path):
    return path.name.casefold() == ARCHIVE_DRAFT.casefold()


def load_project(path):
    path = Path(path)
    _check(not str(path).startswith(("//", "\\\\")))
    try:
        raw = _read(path)
        data = json.loads(raw.decode("utf8"), object_pairs_hook=_unique_fields)
        if isinstance(data, dict) and data.get("format") == ARCHIVE_FORMAT:
            try:
                return _open_archive(path, data, raw)
            except FileNotFoundError as error:
                raise ValueError("备份缺少原件或校验清单，请复制整个备份目录。") from error
        if _snapshot_name(path) and (path.parent / INVENTORY).exists():
            raise ValueError("备份中的草稿格式已改变，请检查备份。")
        return _validated(data, loading=True)
    except (KeyError, TypeError, IndexError, OverflowError, RecursionError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("无法读取草稿。请使用 NEUVision 保存的 .neuscan 文件。") from error


def save_project(path, pages, *, row=0, edge=2400, answer_lines=3, submission_mb=None, previous=None):
    path = Path(path)
    _check(path.suffix.lower() == ".neuscan")
    if _snapshot_name(path) and (path.parent / INVENTORY).exists():
        raise ValueError("请另存草稿，保留带原件的备份。")
    data = _validated(dict(format=FORMAT, pages=pages, row=row, edge=edge,
                           answer_lines=answer_lines, submission_mb=submission_mb), loading=False)
    encoded = _encoded(data)
    if previous is not None and path.is_file() and stamp(path) == previous and previous[0] == len(encoded):
        if path.read_bytes() == encoded:
            return previous
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(encoded)
            file.flush()
            os.fsync(file.fileno())
        if previous is not None and (not path.is_file() or stamp(path) != previous):
            raise ValueError("草稿在其他位置发生变化，请另存一份以免覆盖。")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return stamp(path)


def _local(name, *, directory=False):
    """Only ordinary local files and directories, including every parent."""
    _check(isinstance(name, (str, Path)) and not str(name).startswith(("//", "\\\\")))
    path = Path(name).absolute()
    _check(not path.drive.startswith("\\\\") and ":" not in str(path)[len(path.drive):]
           and ".." not in path.parts)
    for entry in (*reversed(path.parents), path):
        info = entry.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("备份路径不能经过链接或重定向目录。")
    if not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode):
        raise ValueError("请选择本机普通文件和文件夹。")
    return path


def _assets(pages):
    _check(isinstance(pages, list) and 0 < len(pages) <= 10000)
    for page in pages:
        _check(isinstance(page, dict))
        yield page, "source_stamp"
        if "aid" in page:
            aid = page["aid"]
            _check(isinstance(aid, dict) and isinstance(aid.get("files"), list) and 1 <= len(aid["files"]) <= 3)
            for item in aid["files"]:
                _check(isinstance(item, dict))
                yield item, "stamp"


def _digest(source, *, output=None, advance=None):
    digest = sha256()
    with source.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            if output is not None:
                output.write(block)
            if advance:
                advance(len(block))
    return digest.hexdigest()


def _open_archive(path, data, raw):
    root = _local(path).parent
    checks = json.loads(_read(_local(root / INVENTORY)).decode("utf8"), object_pairs_hook=_unique_fields)
    _check(isinstance(checks, dict))
    if not _snapshot_name(path) or checks.get(ARCHIVE_DRAFT) != sha256(raw).hexdigest():
        raise ValueError("备份草稿校验失败，请检查是否复制完整。")
    verified = {}
    for item, field in _assets(data["pages"]):
        key = item["path"]
        _check(isinstance(key, str) and re.fullmatch(r"sources/[0-9]{5}\.[a-z]+", key)
               and Path(key).suffix in (*IMAGE_SUFFIXES, ".pdf"))
        if key not in verified:
            source = _local(root / key)
            current = stamp(source)
            if checks.get(key) != _digest(source) or current != stamp(source):
                raise ValueError(f"备份原件“{source.name}”校验失败，请重新复制完整备份。")
            verified[key] = current
        # Filesystems can round mtimes during transfer. Rebind only after a
        # full content check, so normal draft checks still apply while editing.
        item["path"], item[field] = str(root / key), list(verified[key])
    _check(set(checks) == {ARCHIVE_DRAFT, *verified})
    data["format"] = FORMAT
    return dict(_validated(data, loading=True), archived=True)


def archive_project(folder, pages, *, row=0, edge=2400, answer_lines=3, submission_mb=None, progress=None):
    """Return a movable snapshot's draft path. A progress callback may raise to cancel."""
    folder = Path(folder).absolute()
    _check(folder.name not in ("", "..") and ":" not in folder.name)
    _local(folder.parent, directory=True)
    if os.path.lexists(folder):
        raise FileExistsError("同名备份已存在，请选择新的目录。")
    for name in {item["path"] for item, _ in _assets(pages)}:
        _local(name)
    data = _validated(dict(format=FORMAT, pages=pages, row=row, edge=edge,
                           answer_lines=answer_lines, submission_mb=submission_mb), loading=False)
    data["format"] = ARCHIVE_FORMAT
    sources = {}
    for item, field in _assets(data["pages"]):
        source = Path(item["path"])
        if source not in sources:
            sources[source] = (f"sources/{len(sources)+1:05d}{source.suffix.lower()}", tuple(item[field]))
        item["path"] = sources[source][0]
    raw = _encoded(data)
    checks = {ARCHIVE_DRAFT: sha256(raw).hexdigest()}
    total = max(1, 2 * sum(token[0] for _, token in sources.values()))
    done = 0

    def advance(amount):
        nonlocal done
        done += amount
        if progress:
            progress(min(.99, done / total), message)

    with TemporaryDirectory(prefix=".neuscan-", dir=folder.parent) as temp:
        stage = Path(temp) / "archive"
        (stage / "sources").mkdir(parents=True)
        for index, (source, (key, token)) in enumerate(sources.items(), 1):
            message = f"备份原件  {index} / {len(sources)}"
            advance(0)
            dest = stage / key
            with dest.open("xb") as stream:
                checks[key] = _digest(_local(source), output=stream, advance=advance)
                stream.flush()
                os.fsync(stream.fileno())
            message = f"校验原件  {index} / {len(sources)}"
            if checks[key] != _digest(dest, advance=advance) or token != stamp(source):
                raise ValueError(f"原件“{source.name}”已更改或复制失败，请重新备份。")
        for name, content in ((INVENTORY, _encoded(checks)), (ARCHIVE_DRAFT, raw)):
            with (stage / name).open("xb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            if _read(stage / name) != content:
                raise ValueError("备份草稿或清单未能完整写入，请重新备份。")
        if progress:
            progress(1, "原件已校验，正在保存备份")
        if os.path.lexists(folder):
            raise FileExistsError("同名备份已存在，请选择新的目录。")
        stage.rename(folder)
    return folder / ARCHIVE_DRAFT
