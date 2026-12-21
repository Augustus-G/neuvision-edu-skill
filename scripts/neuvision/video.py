"""RGB video registration, robust fusion and optional learned upscaling."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .io import require_new_output, staged_export, OUTPUT_RESOLUTIONS, format_repair_size, resize_limit, write_image, write_json
from .algorithms import edge_frequency_ratio, order_corners, rectification_matrix
from .frame_reconstruction import DOUBLE_GRID, FrameReconstruction
from .frame_selection import select_reference
from .model_assets import MODELS, SLIDE_SR_BACKEND
from .processing_progress import ProcessingProgress
from .video_noise import denoise_video, noise_mode


NARROW_EDGE_RATIO = 1.20
MIN_RECONSTRUCTION_FRAMES = 5


@dataclass
class VideoOptions:
    start: float = 0.0
    duration: float = 8.0
    sample_fps: float = 3.0
    max_frames: int = 12
    max_edge: int = 1280
    scale: int = 2
    reference_index: int | None = None
    fusion: str = "robust"
    sr: str = "bicubic"
    sr_checkpoint: str | None = None
    denoise: bool | str = "auto"

    def validate(self):
        if not all(np.isfinite(v) for v in (self.start, self.duration, self.sample_fps)):
            raise ValueError("时间与采样率必须为有限值")
        if self.start < 0 or not 0 < self.duration <= 10 or not 0 < self.sample_fps <= 6:
            raise ValueError("start>=0，duration 为 (0,10] 秒，sample_fps 为 (0,6]")
        if not 1 <= self.max_frames <= 24 or not 128 <= self.max_edge <= 3840 or self.scale not in (1, 2, 4):
            raise ValueError("max_frames 为 1–24；max_edge 为 128–3840；scale 为 1/2/4")
        if self.fusion not in ("robust", "mean", "reference"):
            raise ValueError("fusion 应为 robust/mean/reference")
        if self.sr not in ("bicubic", "text", *MODELS):
            raise ValueError(f"未知的超分方式：{self.sr}")
        if self.sr != "bicubic" and self.scale != 2:
            raise ValueError("文字保真和深度超分均使用 2× 输出")
        if self.sr_checkpoint is not None and self.sr not in MODELS:
            raise ValueError("自定义权重需要选择 SwinIR 或 Real-ESRGAN")
        noise_mode(self.denoise)


@contextmanager
def _open_video(path, auto_rotate):
    """Release the capture even if the caller returns before reading all frames."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            yield None
            return
        if not auto_rotate:
            capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        yield capture
    finally:
        capture.release()


def _video_samples(capture, indices):
    """Walk nearby frames once instead of restarting the GOP at every sample."""
    cursor = round(capture.get(cv2.CAP_PROP_POS_FRAMES))
    for index in indices:
        if cursor is None or not 0 <= index - cursor <= 32:
            if (not capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    and round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != index):
                raise ValueError("视频不支持定位到指定帧")
            cursor = index
        # A failed skip invalidates our running position. Try an explicit
        # seek before decoding, so a missing frame cannot shift the labels.
        if not all(capture.grab() for _ in range(index - cursor)):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                cursor = None
                yield index, None
                continue
        ok, frame = capture.read()
        cursor = index + 1 if ok else None
        yield index, frame if ok else None


def _frame_rgb(bgr, max_edge):
    if max(bgr.shape[:2]) > max_edge:
        bgr = resize_limit(bgr, max_edge)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def sample_video(path, options, *, auto_rotate=True):
    options.validate()
    frames, metadata = [], []
    with _open_video(path, auto_rotate) as capture:
        if capture is None:
            raise ValueError("视频无法打开；请检查路径及本机 OpenCV 是否支持该编码")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError("视频缺少可用帧率/帧数元数据；首版仅支持本地定帧率视频文件")
        start = round(options.start * fps)
        stop = min(count, int(np.ceil((options.start + options.duration) * fps)))
        indices = sorted(set(int(round(t * fps)) for t in np.arange(options.start, options.start + options.duration, 1 / options.sample_fps)))
        indices = [i for i in indices if start <= i < stop]
        for index, bgr in _video_samples(capture, indices):
            if bgr is None:
                continue
            source_size = list(bgr.shape[:2][::-1])
            rgb = _frame_rgb(bgr, options.max_edge)
            if frames and rgb.shape != frames[0].shape:
                raise ValueError("视频帧尺寸不一致")
            frames.append(rgb)
            metadata.append({"sample_index": len(frames) - 1, "frame_index": index, "timestamp_s": round(index / fps, 4)})
        if not frames:
            raise ValueError("所选时间段没有可解码帧")
        return frames, {
            "fps": fps,
            "total_frames": count,
            "source_size_wh": source_size,
            "sampled_size_wh": list(frames[0].shape[:2][::-1]),
            "samples": metadata,
        }


def reread_slide_region(path, frames, metadata, options, corners, *, auto_rotate=True):
    """Crop the original samples before applying the selected resolution limit."""
    source_size = tuple(metadata["source_size_wh"])
    preview_size = tuple(metadata["sampled_size_wh"])
    if corners is None or source_size == preview_size:
        return frames, metadata, corners

    reference_index = options.reference_index if options.reference_index is not None else 0
    preview_points = order_corners(corners, frames[reference_index].shape)
    raw_per_preview = np.divide(source_size, preview_size)
    raw_points = (preview_points + 0.5) * raw_per_preview - 0.5
    lower, upper = raw_points.min(axis=0), raw_points.max(axis=0)
    # Leave enough of the surrounding frame for handheld movement and ORB.
    padding = np.maximum(0.15 * (upper - lower), 0.025 * np.array(source_size))
    left, top = np.maximum(0, np.floor(lower - padding)).astype(int)
    right, bottom = np.minimum(source_size, np.ceil(upper + padding + 1)).astype(int)
    width, height = right - left, bottom - top
    scale = min(1, options.max_edge / max(width, height))
    processing_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    crop_scale = np.divide(processing_size, (width, height))
    if min(raw_per_preview * crop_scale) < 1.05:
        return frames, metadata, corners

    cropped = []
    with _open_video(path, auto_rotate) as capture:
        if capture is None:
            return frames, metadata, corners
        indices = (sample["frame_index"] for sample in metadata["samples"])
        for i, (_, bgr) in enumerate(_video_samples(capture, indices)):
            if bgr is None or bgr.shape[:2][::-1] != source_size:
                return frames, metadata, corners
            if i == reference_index:
                preview = cv2.resize(bgr, preview_size, interpolation=cv2.INTER_AREA)
                if not np.array_equal(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), frames[i]):
                    return frames, metadata, corners
            cropped.append(_frame_rgb(bgr[top:bottom, left:right], options.max_edge))

    points = (raw_points - (left, top) + 0.5) * crop_scale - 0.5
    points = np.clip(points, 0, np.array(processing_size) - 1)
    detail = {
        "source_roi_xyxy": [int(left), int(top), int(right), int(bottom)],
        "processing_size_wh": list(processing_size),
        "preview_corners": preview_points.tolist(),
        "pixels_per_preview_pixel": (crop_scale * raw_per_preview).tolist(),
    }
    return cropped, dict(metadata, source_crop=detail), points.tolist()


def region_mask(shape, corners=None):
    mask = np.ones(shape[:2], dtype=np.uint8) * 255
    if corners is not None:
        points = order_corners(corners, shape)
        mask[:] = 0
        cv2.fillConvexPoly(mask, np.rint(points).astype(np.int32), 255)
    return mask


def sharpness(rgb, mask):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Slight smoothing reduces noise-only ranking gains. Still a heuristic.
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    return float(cv2.Laplacian(gray, cv2.CV_32F)[mask > 0].var())


# The threshold on mean absolute channel error is 30. A saturated byte
# sum is exact up to 255, well past the 90 at which all support disappears.
_RGB_SUM = np.ones((1, 3), np.float32)
_ROBUST_WEIGHT = np.maximum(0, 1 - (np.arange(256, dtype=np.float32) / 3 / 30) ** 2) ** 2


def _channel_error(frame, reference):
    return cv2.transform(cv2.absdiff(frame, reference), _RGB_SUM)


class _ReferenceRegistration:
    """Register candidates against features computed once on the reference frame."""

    def __init__(self, reference, mask):
        self.reference = reference
        self.region = mask > 0
        self.region_pixels = max(1, cv2.countNonZero(mask))
        self.detector = cv2.ORB_create(nfeatures=4000, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
        self.keypoints, self.descriptors = self.detector.detectAndCompute(gray, mask)
        # Expanded source ROI tolerates modest hand movement around the reference ROI.
        self.source_mask = cv2.dilate(mask, np.ones((31, 31), np.uint8))

    def align(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        key_src, desc_src = self.detector.detectAndCompute(gray, self.source_mask)
        if desc_src is None or self.descriptors is None or len(self.descriptors) < 2:
            return None, None, {"accepted": False, "reason": "insufficient_features"}
        matches = self.matcher.knnMatch(desc_src, self.descriptors, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        if len(good) < 12:
            return None, None, {"accepted": False, "reason": "insufficient_matches", "matches": len(good)}
        src = np.float32([key_src[m.queryIdx].pt for m in good])
        dst = np.float32([self.keypoints[m.trainIdx].pt for m in good])
        matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if matrix is None or not np.isfinite(matrix).all() or inliers is None:
            return None, None, {"accepted": False, "reason": "homography_failed"}
        keep = inliers.ravel().astype(bool)
        ratio = float(keep.mean())
        projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        error = float(np.median(np.linalg.norm(projected[keep] - dst[keep], axis=1)))
        detail = {"inliers": int(keep.sum()), "inlier_ratio": round(ratio, 4), "reprojection_error_px": round(error, 4)}
        if keep.sum() < 10 or ratio < 0.45 or error > 1.5:
            return None, None, {**detail, "accepted": False, "reason": "poor_registration"}
        h, w = self.reference.shape[:2]
        # Reject implausible homographies for a short handheld clip.
        box = np.float32([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])
        projected_box = cv2.perspectiveTransform(box, matrix)[0]
        area_ratio = cv2.contourArea(projected_box) / (w * h)
        if not cv2.isContourConvex(projected_box) or not 0.5 < area_ratio < 2.0:
            return None, None, {**detail, "accepted": False, "reason": "implausible_warp"}
        aligned = cv2.warpPerspective(frame, matrix, (w, h), flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(np.ones((h, w), np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST) > 0
        roi = self.region & valid
        overlap = np.count_nonzero(roi)
        coverage = overlap / self.region_pixels
        changed = np.count_nonzero((_channel_error(aligned, self.reference) > 90) & roi) / overlap if overlap else 1.0
        if coverage < 0.85 or changed > 0.20:
            return None, None, {**detail, "accepted": False, "reason": "content_change_or_low_overlap", "changed_fraction": changed}
        # 5x5 sums fit in int16. Compare the channel range before division
        # to avoid large floating-point RGB intermediates and round-off.
        delta = cv2.subtract(aligned, self.reference, dtype=cv2.CV_16S)
        cv2.boxFilter(delta, -1, (5, 5), dst=delta, normalize=False)
        r, g, b = cv2.split(delta)
        spread = cv2.max(cv2.max(r, g), b) - cv2.min(cv2.min(r, g), b)
        color_change = np.count_nonzero((spread > 18 * 25) & roi) / overlap
        detail.update(coverage=round(coverage, 4), changed_fraction=round(changed, 4), color_changed_fraction=round(color_change, 4))
        if color_change > 0.30:
            return None, None, {**detail, "accepted": False, "reason": "color_shift"}
        return aligned, valid, {**detail, "accepted": True, "homography": matrix.tolist()}


def align_to_reference(frame, reference, mask):
    """Register a single frame without starting a video fusion session."""
    return _ReferenceRegistration(reference, mask).align(frame)


def _accumulate_frame(total, weights, frame, reference, valid, robust):
    if not robust:
        cv2.accumulate(frame, total, mask=valid.view(np.uint8))
        weights += valid
        return
    # Keep colour-weight temporaries bounded, including on 4K captures.
    for top in range(0, len(frame), 192):
        rows = slice(top, top + 192)
        weight = cv2.LUT(_channel_error(frame[rows], reference[rows]), _ROBUST_WEIGHT)
        weight[valid[rows] == 0] = 0
        total[rows] += cv2.multiply(frame[rows], cv2.merge((weight,) * 3), dtype=cv2.CV_32F)
        weights[rows] += weight


def _project_text_frames(frames, reference, alignment, rectifier, size, fusion):
    # Map the original camera pixels directly into the final grid. The half
    # pixel offset puts the vertices on the same grid as a 2× resize.
    plane = DOUBLE_GRID @ rectifier
    transforms = [(entry["sample_index"], plane @ np.asarray(entry["homography"]))
                  for entry in alignment if entry["accepted"] and "homography" in entry]
    width, height = (side * 2 for side in size)
    result = np.empty((height, width, 3), dtype=np.uint8)
    validity = np.ones(reference.shape[:2], dtype=np.uint8)
    shift = np.eye(3)
    for top in range(0, height, 256):
        bottom = min(top + 256, height)
        strip_size = (width, bottom - top)
        shift[1, 2] = -top
        anchor = cv2.warpPerspective(reference, shift @ plane, strip_size, flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        total = anchor.astype(np.float32)
        weights = np.ones(anchor.shape[:2], dtype=np.float32)
        for index, transform in transforms:
            mapping = shift @ transform
            warped = cv2.warpPerspective(frames[index], mapping, strip_size, flags=cv2.INTER_CUBIC,
                                         borderMode=cv2.BORDER_REPLICATE)
            valid = cv2.warpPerspective(validity, mapping, strip_size, flags=cv2.INTER_NEAREST)
            _accumulate_frame(total, weights, warped, anchor, valid, fusion == "robust")
        result[top:bottom] = np.clip(np.rint(total / weights[:, :, None]), 0, 255).astype(np.uint8)
    return result


def fuse_frames(frames, options=None, corners=None, *, protect_strokes=False, progress=None):
    progress = progress or ProcessingProgress()
    progress.update(0, "分析参考帧")
    options = options or VideoOptions()
    options.validate()
    if not frames or any(f.ndim != 3 or f.shape[2] != 3 or min(f.shape[:2]) < 8 or f.shape != frames[0].shape or f.dtype != np.uint8 for f in frames):
        raise ValueError("需要非空、同尺寸 RGB uint8 帧序列")
    if corners is not None:
        corners = order_corners(corners, frames[0].shape).tolist()
    mask = region_mask(frames[0].shape, corners)
    scores = [sharpness(frame, mask) for frame in frames]
    reference_index = options.reference_index
    if reference_index is None:
        reference_index = select_reference(frames, mask)
    if not 0 <= reference_index < len(frames):
        raise ValueError("reference_index 超出采样帧索引范围")
    source_reference = frames[reference_index]
    reference_only = options.fusion == "reference"
    text_mode = options.sr == "text"
    rectifier, size = (rectification_matrix(source_reference.shape, corners) if corners is not None
                       else (np.eye(3), source_reference.shape[:2][::-1]))
    reconstruction = None
    quality = None
    if protect_strokes and options.sr in MODELS and options.fusion == "robust":
        capture = FrameReconstruction(source_reference, rectifier, size)
        ratio = edge_frequency_ratio(capture.gray_reference)
        quality = {"reference_edge_ratio": round(ratio, 4), "strategy": "native_fusion", "reason": "resolved_edges"}
        if ratio < NARROW_EDGE_RATIO:
            reconstruction = capture
            quality["reason"] = "insufficient_subpixel_support"
    native_fusion = not text_mode and not reference_only
    if native_fusion:
        total = source_reference.astype(np.float32)
        weights = np.ones(source_reference.shape[:2], np.float32)
    logs = [{"sample_index": reference_index, "accepted": True, "reason": "reference", "sharpness": scores[reference_index]}]
    candidates = sorted((i for i in range(len(frames)) if i != reference_index), key=lambda i: scores[i], reverse=True)
    accepted = 1
    if not reference_only:
        registration = None
        for position, index in enumerate(candidates):
            if accepted >= options.max_frames:
                break
            progress.update(0.02 + 0.12 * position / max(1, len(candidates)), "视频配准",
                            completed=position, total=len(candidates), unit="帧")
            if scores[index] < 0.45 * scores[reference_index]:
                logs.append({"sample_index": index, "accepted": False, "reason": "low_sharpness"})
                continue
            if registration is None:
                registration = _ReferenceRegistration(source_reference, mask)
            aligned, valid, detail = registration.align(frames[index])
            if aligned is not None and reconstruction is not None:
                detail["subpixel"] = reconstruction.add(frames[index], np.asarray(detail["homography"]))
            logs.append({"sample_index": index, "sharpness": scores[index], **detail})
            if not detail["accepted"]:
                continue
            if native_fusion:
                _accumulate_frame(total, weights, aligned, source_reference, valid, options.fusion == "robust")
            accepted += 1
    model_details = None
    text_details = None
    burst_grid = None
    reference_denoise = None
    progress.update(0.14, "多帧融合与细节重建")
    reference = (cv2.warpPerspective(source_reference, rectifier, size, flags=cv2.INTER_LINEAR)
                 if corners is not None else source_reference)
    if text_mode:
        from .text_restore import restore_text

        grid = _project_text_frames(frames, source_reference, logs, rectifier, size, options.fusion)
        grid, spatial_denoise = denoise_video(grid, options.denoise)
        fused = cv2.resize(grid, size, interpolation=cv2.INTER_AREA)
        progress.update(0.70, "恢复文字细节")
        upsampled, text_details = restore_text(grid)
        model_details = text_details["model"]
    else:
        if reconstruction is not None:
            refined = len(reconstruction.projections)
            quality["subpixel_frames"] = refined
            # A 2× grid has four subpixel positions per native pixel. Keep
            # native fusion when fewer than four supporting frames survive.
            if refined >= MIN_RECONSTRUCTION_FRAMES:
                burst_grid = reconstruction.render()
                quality.update(strategy="native_sample_reconstruction", reason="supported")
                for entry in logs:
                    if "subpixel" in entry:
                        entry.update(entry.pop("subpixel"))
                accepted = refined
        if burst_grid is not None:
            fused = burst_grid
        elif native_fusion and accepted > 1:
            fused = np.clip(np.rint(total / weights[:, :, None]), 0, 255).astype(np.uint8)
            if corners is not None:
                fused = cv2.warpPerspective(fused, rectifier, size, flags=cv2.INTER_LINEAR)
        else:
            fused = reference.copy()
        progress.update(0.20, "自动降噪")
        fused, spatial_denoise = denoise_video(fused, options.denoise)
        if burst_grid is not None:
            burst_grid = fused
            fused = cv2.resize(burst_grid, size, interpolation=cv2.INTER_AREA)
        if options.sr in MODELS:
            from .sr import ImageRestorer
            from .tiger import stage1_available

            progress.update(0.24, "加载图像修复模型")
            restorer = ImageRestorer(options.sr, options.sr_checkpoint)
            if protect_strokes:
                detail_reference = reference
                prior_noise = spatial_denoise
                if burst_grid is None:
                    if accepted == 1:
                        detail_reference = fused
                    else:
                        detail_reference, reference_denoise = denoise_video(
                            reference, options.denoise, fused_background=fused,
                        )
                        prior_noise = reference_denoise
                noise_floor = prior_noise["noise_y_cr_cb_8bit"][0] if prior_noise is not None else 0.0
                flat_denoise = 0.74 if prior_noise is not None and prior_noise["applied"] else 0.0
                text_reference = None
                if stage1_available():
                    text_reference = []
                    usable = [entry for entry in logs if entry["accepted"] and "homography" in entry]
                    for entry in usable[:2]:
                        warp = rectifier @ np.asarray(entry["homography"])
                        text_reference.append(cv2.warpPerspective(frames[entry["sample_index"]], warp, size,
                                                                  borderMode=cv2.BORDER_REPLICATE))
                upsampled, model_details = restorer.restore_slide(
                    fused, reference=detail_reference, burst_grid=burst_grid,
                    noise_floor=noise_floor, flat_denoise=flat_denoise, text_reference=text_reference,
                    progress=progress.span(0.26, 0.99),
                )
            else:
                upsampled = restorer.restore(fused, progress=progress.span(0.26, 0.99))
                model_details = restorer.details
        else:
            h, w = fused.shape[:2]
            upsampled = cv2.resize(fused, (w * options.scale, h * options.scale), interpolation=cv2.INTER_CUBIC)
    report = {
        "backend": (f"orb_ecc_native_sample_fusion_{options.sr}" if burst_grid is not None
                    else f"orb_homography_{options.fusion}_fusion_{options.sr}"),
        "learned_super_resolution": model_details is not None,
        "sr_model": model_details,
        "text_restoration": text_details,
        "reconstruction": quality,
        "spatial_denoise": spatial_denoise,
        "reference_denoise": reference_denoise,
        "reference_index": reference_index,
        "accepted_frames": accepted,
        "sampled_frames": len(frames),
        "reference_size_wh": list(reference.shape[:2][::-1]),
        "output_size_wh": list(upsampled.shape[:2][::-1]),
        "corners_sampled_reference": corners,
        "frame_scores": scores,
        "alignment": logs,
        "options": asdict(options),
        "warnings": ["翻页/动画检测仅为残差规则。请使用同一静态页面的时间片段并检查文字重影。"],
    }
    if options.sr == "bicubic" and options.scale > 1:
        report["warnings"].insert(0, "当前输出使用双三次插值。输出像素数量表示文件尺寸。")
    if not reference_only and accepted < 2:
        report["warnings"].append("未获得有效多帧融合，已回退到参考帧处理。")
    progress.update(1, "整图修复完成")
    return reference, fused, upsampled, report


def contact_sheet(frames, metadata):
    thumb_w, thumb_h = 240, 160
    columns = 4
    canvas = Image.new("RGB", (columns * thumb_w, int(np.ceil(len(frames) / columns)) * (thumb_h + 24)), "#edf1f5")
    draw = ImageDraw.Draw(canvas)
    for i, frame in enumerate(frames):
        thumb = Image.fromarray(frame)
        thumb.thumbnail((thumb_w, thumb_h))
        x, y = (i % columns) * thumb_w, (i // columns) * (thumb_h + 24)
        canvas.paste(thumb, (x, y))
        draw.text((x + 5, y + thumb_h), f"#{i}  {metadata['samples'][i]['timestamp_s']:.2f}s", fill="#17283c")
    return np.array(canvas)


def run_video(path, output_dir, options=None, corners=None, *, sampled=None, output_preset=None):
    options = options or VideoOptions()
    output_dir = Path(output_dir)
    require_new_output(output_dir)
    if output_preset is not None and output_preset not in OUTPUT_RESOLUTIONS:
        raise ValueError("未知的成图分辨率")
    start = time.perf_counter()
    frames, metadata = sample_video(path, options) if sampled is None else sampled
    if corners is not None:
        frames, metadata, corners = reread_slide_region(path, frames, metadata, options, corners)
    reference, fused, result, report = fuse_frames(frames, options, corners, protect_strokes=options.sr == SLIDE_SR_BACKEND)
    if output_preset is not None:
        result, sizes = format_repair_size(result, OUTPUT_RESOLUTIONS[output_preset])
        report.update(sizes, output_preset=output_preset)
    report.update({"video": metadata, "input_path": str(Path(path).resolve()), "elapsed_seconds": round(time.perf_counter() - start, 4)})
    with open(path, "rb") as stream:
        report["input_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    with staged_export(output_dir, ".video-") as staged:
        write_image(staged / "reference.png", reference)
        write_image(staged / "fused_native.png", fused)
        write_image(staged / "result.png", result)
        write_image(staged / "contact_sheet.jpg", contact_sheet(frames, metadata))
        # Expose accepted aligned frames as a concrete input boundary for later RGB SR models.
        write_image(staged / "sampled_reference.png", frames[report["reference_index"]])
        for item in report["alignment"]:
            if not item["accepted"]:
                continue
            index = item["sample_index"]
            aligned = frames[index]
            if "homography" in item:
                height, width = aligned.shape[:2]
                aligned = cv2.warpPerspective(aligned, np.array(item["homography"]), (width, height))
            write_image(staged / "aligned" / f"frame_{index:03d}.png", aligned)
        write_json(staged / "report.json", report)
    return reference, result, report
