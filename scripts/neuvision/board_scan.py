"""Save real frames of a stationary chalkboard or whiteboard before substantial erasures."""
import time

import cv2
import numpy as np

from .io import resize_limit
from .lecture_scan import LectureScan, SlidePage, _source_stamp
from .processing_progress import ProcessingProgress
from .video import _open_video


class BoardScan(LectureScan):
    is_board = True


class _Board:
    def __init__(self, index, rgb, ignore_footer):
        self.index, self.rgb = index, rgb
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if ignore_footer:
            gray = gray[:max(1, round(len(gray) * .92))]
        self.tone = float(np.median(gray[::5, ::5]))
        # Width-limited contrast isolates dark marker or light chalk strokes.
        positive = gray if self.tone < 128 else 255 - gray
        feature = cv2.morphologyEx(positive, cv2.MORPH_TOPHAT, np.ones((13, 13), np.uint8))
        self.ink = cv2.compare(feature, 32, cv2.CMP_GT)
        self.amount = cv2.countNonZero(self.ink)
        self.visible = self.amount >= max(32, gray.size * .0008)
        self.sharpness = cv2.mean(cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S)), self.ink)[0]
        # Skip broad high-contrast foregrounds (typically a person). Do not
        # manufacture missing text or fill an occlusion from another time.
        foreground = cv2.compare(cv2.absdiff(gray, self.tone), 56, cv2.CMP_GT)
        core = cv2.erode(foreground, np.ones((13, 13), np.uint8))
        self.obstructed = cv2.countNonZero(core) > .045 * gray.size

    def missing_from(self, other):
        """Fraction of my strokes that have disappeared, allowing slight jitter."""
        nearby = cv2.dilate(other.ink, None, iterations=1)
        return cv2.countNonZero(self.ink & ~nearby) / max(1, self.amount)


class _Archive:
    def __init__(self, fps):
        self.pages = []
        self.fps = fps
        self.start = self.best = self.loss_start = self.last_saved = None
        self.previous = None

    def _save(self, end):
        best = self.best
        self.pages.append(SlidePage(self.start, end, best.index, best.rgb))
        self.last_saved = best
        self.best = self.loss_start = None

    def observe(self, view):
        # A cut between blackboard and whiteboard can change the median by
        # 200 levels. Let new, visible ink pass through the normal durability
        # check. Blank flashes and large same-polarity exposure jumps stay out.
        if view.obstructed or (self.best and abs(view.tone - self.best.tone) > 65
                               and (not view.visible or (view.tone < 128) == (self.best.tone < 128))):
            self.loss_start = self.previous = None
            return
        if self.best is not None:
            if self.best.missing_from(view) >= .30:
                # A single dropped, blurred or obstructed frame cannot end a page.
                if self.loss_start is None:
                    self.loss_start = view.index
                if view.index - self.loss_start < self.fps * .65:
                    self.previous = view
                    return
                self._save(self.loss_start)
            else:
                self.loss_start = None
        if not view.visible:
            self.previous = None
            self.last_saved = None
            return
        previous, self.previous = self.previous, view
        if self.best is None:
            if self.last_saved is not None and view.missing_from(self.last_saved) < .14:
                return  # Residual strokes from a partial wipe are not a new derivation.
            if (previous is None or not previous.visible or previous.missing_from(view) > .28
                    or view.missing_from(previous) > .28):
                return
            self.start = previous.index
            self.best = previous
            self.peak = previous.amount
        # Prefer the latest similarly sharp, complete observation. A sequence
        # of small wipes must not gradually replace the most complete board.
        if view.amount >= .965 * self.peak and view.sharpness >= .78 * self.best.sharpness:
            self.peak = max(self.peak, view.amount)
            self.best = view


def scan_board(path, *, progress=None, ignore_footer=False):
    """Find durable stroke loss at ~4 Hz. Keep a single original frame per interval."""
    progress = progress or ProcessingProgress()
    with _open_video(path, auto_rotate=True) as capture:
        if capture is None:
            raise ValueError("无法打开板书录像，请检查文件和视频格式。")
        stamp = _source_stamp(path)
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not np.isfinite([fps, count]).all() or fps <= 0 or count < 1:
            raise ValueError("板书录像需要有效的帧率和帧数。")
        count, step = int(count), max(1, round(fps / 4))
        archive = _Archive(fps)
        next_update = 0
        for index in range(count):
            if time.monotonic() >= next_update:
                progress.update(index / count, "查找擦板前的画面", completed=index, total=count, unit="帧")
                next_update = time.monotonic() + .15
            if not capture.grab():
                raise ValueError(f"无法读取板书录像第 {index + 1} 帧。")
            if index % step and index != count - 1:
                continue
            ok, bgr = capture.retrieve()
            if ok:
                thumb = cv2.cvtColor(resize_limit(bgr, 480), cv2.COLOR_BGR2RGB)
                archive.observe(_Board(index, thumb, ignore_footer))
    if archive.best is not None:
        archive._save(archive.loss_start or count)
    if not archive.pages:
        raise ValueError("没有找到稳定的板书。请固定机位，让黑板或白板占满画面，写完后停留一秒。")
    progress.update(1, "板书提取完成", completed=count, total=count, unit="帧")
    return BoardScan(fps, count, archive.pages, stamp)
