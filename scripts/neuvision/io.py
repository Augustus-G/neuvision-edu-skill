from contextlib import contextmanager
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
from PIL import Image, ImageOps


OUTPUT_RESOLUTIONS = {"qhd": (2560, 1440), "uhd": (3840, 2160)}


def read_image(path):
    """Honor phone orientation and support Unicode paths. Output is RGB uint8."""
    with Image.open(path) as source:
        oriented = ImageOps.exif_transpose(source)
        if oriented.mode in ("RGBA", "LA") or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            oriented = Image.alpha_composite(background, rgba)
        return np.array(oriented.convert("RGB"))


def write_image(path, rgb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def require_new_output(output):
    if output.exists() or output.is_symlink():
        raise ValueError("结果目录已存在，请使用新的目录名")


@contextmanager
def staged_export(output, prefix):
    """Publish a complete new directory only after all writers have succeeded."""
    require_new_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=prefix) as directory:
        staged = Path(directory) / "result"
        staged.mkdir()
        yield staged
        require_new_output(output)
        staged.rename(output)


def export_result(output_dir, repaired, repair_report, export_format):
    """Save the completed repair in the chosen format."""
    if export_format not in ("png", "vector"):
        raise ValueError("未知导出格式")
    output_dir = Path(output_dir)
    started = time.perf_counter()
    report = dict(repair_report, export_format=export_format)
    with staged_export(output_dir, ".export-") as staged:
        if export_format == "vector":
            from .vector_trace import write_vector_files

            report["vector_export"] = write_vector_files(repaired, staged)
        else:
            write_image(staged / "result.png", repaired)
        report["export_seconds"] = round(time.perf_counter() - started, 4)
        write_json(staged / "report.json", report)
    return output_dir


def resize_limit(rgb, max_edge):
    h, w = rgb.shape[:2]
    if max_edge <= 0 or max(h, w) <= max_edge:
        return rgb.copy()
    scale = max_edge / max(h, w)
    return cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def fit_size(size, bounds):
    width, height = size
    scale = min(bounds[0] / width, bounds[1] / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def format_repair_size(rgb, size):
    """Fit a completed repair to an exact canvas size with centered white margins."""
    stage_size = rgb.shape[:2][::-1]
    width, height = fit_size(stage_size, size)
    resize = None
    if (width, height) != stage_size:
        enlarge = width > stage_size[0] or height > stage_size[1]
        resize = "bicubic" if enlarge else "area"
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC if enlarge else cv2.INTER_AREA)
    x, y = (size[0] - width) // 2, (size[1] - height) // 2
    if (width, height) != size:
        rgb = cv2.copyMakeBorder(rgb, y, size[1] - height - y, x, size[0] - width - x,
                                 cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return rgb, {
        "stage_size_wh": list(stage_size),
        "resize": resize,
        "output_size_wh": list(size),
        "output_content_rect_xywh": [x, y, width, height],
    }
