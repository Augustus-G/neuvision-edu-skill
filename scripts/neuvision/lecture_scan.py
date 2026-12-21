"""Stream a lecture, keep stable slide intervals and flag likely revisits."""
from dataclasses import dataclass, field
from pathlib import Path
import time

import cv2
import numpy as np

from .io import resize_limit
from .processing_progress import ProcessingProgress
from .video import _open_video


@dataclass
class SlidePage:
    """Frame numbers are zero-based. Transitions can leave gaps between pages."""
    start_frame: int
    end_frame: int  # exclusive
    best_frame: int
    thumbnail: np.ndarray = field(repr=False)
    duplicate_of: int | None = None  # earlier index into LectureScan.pages


@dataclass
class LectureScan:
    fps: float
    frame_count: int
    pages: list[SlidePage]
    source_stamp: tuple[int, ...] | None = field(default=None, repr=False)


def _source_stamp(path):
    # Two recordings often have identical frame counts and frame rates.
    # Bind a scan to the same local file, without reading a whole lecture twice.
    info = Path(path).stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


# (image change threshold, minimum stable duration in seconds)
SCAN_PRESETS = {"low": (1.7, .6), "normal": (1., .6), "high": (.55, .6), "stable": (1., 2.)}


class _View:
    def __init__(self, thumbnail, *, ignore_footer=False):
        self.ignore_footer = ignore_footer
        if ignore_footer:
            thumbnail = thumbnail[:max(1, round(len(thumbnail) * .92))]
        self.rgb = cv2.GaussianBlur(resize_limit(thumbnail, 320), (3, 3), 0.65)
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self.sharpness = cv2.Laplacian(self.gray, cv2.CV_32F).var()
        self.detail = cv2.morphologyEx(self.gray, cv2.MORPH_GRADIENT, None)


def _motion(source, target):
    """Compensate small camera shake without fitting unconstrained page warps."""
    points = cv2.goodFeaturesToTrack(source, 96, 0.02, 6)
    if points is None or len(points) < 5:
        return None
    tracked, status, error = cv2.calcOpticalFlowPyrLK(
        source, target, points, None, winSize=(15, 15), maxLevel=2,
    )
    keep = (status.ravel() == 1) & (error.ravel() < 32)
    if keep.sum() < 5:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(points[keep], tracked[keep], ransacReprojThreshold=1.5)
    if matrix is None or inliers.sum() < max(5, len(points) * 0.3):
        return None
    if abs(matrix[0, 0] - 1) > .08 or abs(matrix[0, 1]) > .08 or np.max(np.abs(matrix[:, 2])) > 24:
        return None
    return matrix


def _difference(a, b):
    """Score persistent ink/color changes relative to the amount of page detail."""
    if a.rgb.shape != b.rgb.shape:
        return float("inf")
    if cv2.norm(a.rgb, b.rgb, cv2.NORM_INF) < 24:
        return 0.0
    matrix = _motion(b.gray, a.gray)
    rgb = b.rgb
    if matrix is not None:
        rgb = a.rgb.copy()
        # Only count the common field of view, not the moving image border.
        cv2.warpAffine(b.rgb, matrix, a.gray.shape[::-1], dst=rgb, borderMode=cv2.BORDER_TRANSPARENT)

    # A small auto-exposure change should not split a static slide. Use the
    # same offset for all channels so real chromatic changes remain visible.
    delta = a.gray[::6, ::6].astype(np.int16) - cv2.cvtColor(rgb[::6, ::6], cv2.COLOR_RGB2GRAY)
    shift = float(np.clip(np.median(delta), -30, 30))
    adjusted = cv2.add(rgb, (shift, shift, shift, 0))
    # Count changes that survive a second, coarser scale. A slight loss of
    # focus can otherwise shift every thin stroke across the fine threshold.
    fine = cv2.absdiff(a.rgb, adjusted)
    coarse = cv2.absdiff(cv2.blur(a.rgb, (5, 5)), cv2.blur(adjusted, (5, 5)))
    # Use all three channels. A blue annotation can have a large RGB change
    # yet almost no effect on a luminance-only comparison.
    fine_match = cv2.inRange(fine, (0, 0, 0), (32, 32, 32))
    coarse_match = cv2.inRange(coarse, (0, 0, 0), (25, 25, 25))
    changed = a.gray.size - cv2.countNonZero(fine_match | coarse_match)
    texture = max(np.count_nonzero(v.detail > 28) for v in (a, b))
    # A fixed fraction of the whole image misses text-only slides with a
    # common template. The area floor ignores a small cursor on a sparse page.
    return changed / (0.001 * a.gray.size + 0.024 * texture)


class _Run:
    def __init__(self, index, thumbnail, view):
        self.page = SlidePage(index, index + 1, index, thumbnail)
        self.best = view

    def extend(self, index, thumbnail, view, threshold):
        if _difference(self.best, view) >= threshold:
            return False
        self.page.end_frame = index + 1
        if view.sharpness > self.best.sharpness:
            self.best = view
            self.page.best_frame = index
            self.page.thumbnail = thumbnail
        return True

    def stable(self, fps, seconds):
        return self.page.end_frame - self.page.start_frame >= seconds * fps


def _append_page(pages, signatures, run):
    # Shortlist similar layouts before doing more expensive motion estimation.
    # Use the same region as the final comparison. Otherwise a moving player
    # bar can push the true duplicate out of the shortlist on a long recording.
    signature = cv2.resize(run.best.rgb, (24, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    signature -= signature.mean()
    nearest = sorted(range(len(signatures)), key=lambda i: cv2.norm(signatures[i], signature))[:4]
    for i in nearest:
        if _difference(_View(pages[i].thumbnail, ignore_footer=run.best.ignore_footer), run.best) < 0.1:
            run.page.duplicate_of = pages[i].duplicate_of if pages[i].duplicate_of is not None else i
            break
    pages.append(run.page)
    signatures.append(signature)


def scan_lecture(path, *, progress=None, sensitivity="normal", ignore_footer=False):
    """Sample near 3 Hz, confirming changes over time and retaining one thumbnail per page."""
    if sensitivity not in SCAN_PRESETS:
        raise ValueError("翻页模式应为 low、normal、high 或 stable")
    threshold, seconds = SCAN_PRESETS[sensitivity]
    progress = progress or ProcessingProgress()
    pages, signatures = [], []
    current = pending = None
    with _open_video(path, auto_rotate=True) as capture:
        if capture is None:
            raise ValueError("无法打开课堂视频，请检查路径和视频格式")
        stamp = _source_stamp(path)
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not np.isfinite([fps, count]).all() or fps <= 0 or count < 1:
            raise ValueError("课堂视频需要有效的帧率和帧数")
        count = int(count)
        step = max(1, round(fps / 3))
        next_update = 0
        for index in range(count):
            if time.monotonic() >= next_update:
                progress.update(index / count, "扫描课堂视频", completed=index, total=count, unit="帧")
                next_update = time.monotonic() + 0.15
            if not capture.grab():
                raise ValueError(f"无法解码课堂视频第 {index + 1} 帧，请检查视频是否完整")
            if index % step and index != count - 1:
                continue
            ok, bgr = capture.retrieve()
            if not ok:
                continue
            thumb = cv2.cvtColor(resize_limit(bgr, 480), cv2.COLOR_BGR2RGB)
            # Recording controls can cover the bottom of the player temporarily.
            # Exclude them only from detection, retaining the full slide for export.
            view = _View(thumb, ignore_footer=ignore_footer)
            if current is not None and current.extend(index, thumb, view, threshold):
                pending = None
                continue
            # A brief occlusion or transition does not become a new page.
            if pending is None or not pending.extend(index, thumb, view, threshold):
                pending = _Run(index, thumb, view)
            if pending.stable(fps, seconds):
                if current is not None:
                    _append_page(pages, signatures, current)
                current, pending = pending, None
    if current is None:
        current = pending  # a very short clip may have just one sample
    if current is None:
        raise ValueError("课堂视频没有可用画面")
    _append_page(pages, signatures, current)
    progress.update(1, "扫描完成", completed=count, total=count, unit="帧")
    return LectureScan(fps, count, pages, stamp)
