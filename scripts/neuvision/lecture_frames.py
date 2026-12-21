"""Read a bounded burst from one slide, shared by the desktop and headless Skill."""
import cv2
import numpy as np

from .algorithms import unsharp
from .frame_selection import select_reference
from .paper import _lift_seams, restore_projection
from .slide_detection import projection_bounds
from .video import VideoOptions, _frame_rgb, _video_samples, fuse_frames


def _page_samples(capture, page, fps, max_edge, fusion):
    # Seek once and decode a short, bounded burst, strictly inside the page.
    anchor = page.best_frame
    radius = max(1, round(fps * .85)) if fusion else 0
    first = max(page.start_frame, anchor - radius)
    last = min(page.end_frame - 1, anchor + radius)
    wanted = sorted(set(np.linspace(first, last, 5).round().astype(int).tolist()) | {anchor})
    frames, indices = [], []
    for idx, bgr in _video_samples(capture, wanted):
        if bgr is not None:
            frames.append(_frame_rgb(bgr, max_edge))
            indices.append(idx)
    if not frames:
        raise ValueError(f"无法读取 {round(anchor / fps, 2)} 秒附近的画面")
    return frames, indices


def _restore_page(capture, page, fps, max_edge, fusion, crop, progress):
    frames, indices = _page_samples(capture, page, fps, max_edge, fusion)
    reference = select_reference(frames)
    rgb = frames[reference]
    corners, inset = projection_bounds(rgb) if crop else (None, False)
    # A slide can itself contain a bright chart. Avoid cutting out small panels.
    if corners and cv2.contourArea(np.float32(corners)) < .20 * rgb.shape[0] * rgb.shape[1]:
        corners = None
    options = VideoOptions(scale=1, reference_index=reference, max_edge=max_edge,
                           fusion="robust" if fusion else "reference")
    _, _, result, report = fuse_frames(frames, options, corners, progress=progress)
    # Apply the same white-field model as the single-slide task only on
    # a verified lit screen. Preserve some original colour in diagrams.
    projection = {"applied": False}
    if corners and inset:
        _lift_seams(result)
        corrected, projection = restore_projection(result, inset=True)
        if projection["applied"]:
            result = cv2.addWeighted(corrected, .8, result, .2, 0)
            projection["blend"] = .8
    if not projection["applied"]:
        result = unsharp(result, amount=.3)
    return result, {
        "sample_frames": indices, "reference_frame": indices[reference],
        "accepted_frames": report["accepted_frames"], "alignment": report["alignment"],
        "corners": corners, "size_wh": list(result.shape[:2][::-1]), "projection": projection,
    }
