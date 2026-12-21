"""Recover luminance detail while retaining edges supported by the capture."""
from functools import lru_cache

import cv2
import numpy as np

from .algorithms import apply_luminance_delta


HIGH_NOISE_FLOOR = 1.5


def _blur(values, sigma):
    return cv2.GaussianBlur(values, (0, 0), sigma)


def _strips(height, margin=32):
    """Overlapping input, destination and valid inner rows for each filter pass."""
    for top in range(0, height, 256):
        bottom = min(top + 256, height)
        start = max(0, top - margin)
        yield slice(start, min(height, bottom + margin)), slice(top, bottom), slice(top - start, bottom - start)


def _gradients(luminance, sigma=0.75):
    smooth = _blur(luminance, sigma)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.125)
    return dx, dy


@lru_cache(maxsize=1)
def _wiener_kernel():
    # A regularized inverse of a mild Gaussian blur. Trim its spatial tail so
    # filtering can use overlapping strips of a large image.
    frequency = np.fft.fftfreq(64)
    power = frequency[:, None] ** 2 + frequency[None, :] ** 2
    psf = np.exp(-2 * np.pi ** 2 * 2.2 ** 2 * power)
    regularization = 0.024
    inverse = np.fft.fftshift(np.fft.ifft2(psf / (psf ** 2 + regularization)).real)
    kernel = inverse[18:47, 18:47]
    return (kernel / kernel.sum()).astype(np.float32)


def deblur_supported_strokes(rgb):
    """Narrow captured edges using a regularized inverse on the fused grid."""
    color = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    luminance = color[..., 0].copy()
    footprint = np.ones((7, 7), dtype=np.uint8)
    for band, rows, inner in _strips(len(luminance)):
        observed = luminance[band].astype(np.float32)
        inverse = cv2.filter2D(observed, cv2.CV_32F, _wiener_kernel())
        inverse = np.clip(inverse, cv2.erode(observed, footprint) - 2, cv2.dilate(observed, footprint) + 2)
        fine_x, fine_y = _gradients(observed, 0.8)
        wide_x, wide_y = _gradients(observed, 2.6)
        fine_power = _blur(fine_x ** 2 + fine_y ** 2, 2.5)
        wide_power = _blur(wide_x ** 2 + wide_y ** 2, 2.5)
        slope_ratio = np.sqrt(wide_power / (fine_power + 0.2))
        # Let isolated transitions narrow more than dense, adjacent strokes.
        gain = 0.25 + 0.24 * np.clip((slope_ratio - 0.6) / 0.25, 0, 1)
        gain *= np.clip((np.sqrt(fine_power) - 0.8) / 2.8, 0, 1)
        sharpened = observed + gain * np.clip(inverse - observed, -37, 37)
        color[rows, :, 0] = np.clip(np.rint(sharpened[inner]), 0, 255)
    return cv2.cvtColor(color, cv2.COLOR_YCrCb2RGB)


def _sharpen_band(reference, prediction, confidence=None):
    ref_x, ref_y = _gradients(reference)
    pred_x, pred_y = _gradients(prediction)
    ref_energy = _blur(ref_x * ref_x + ref_y * ref_y, 2)
    pred_energy = _blur(pred_x * pred_x + pred_y * pred_y, 2)
    agreement = _blur(ref_x * pred_x + ref_y * pred_y, 2) / np.sqrt(ref_energy * pred_energy + 0.25)

    reference_detail = reference - _blur(reference, 3.2)
    model_detail = prediction - _blur(prediction, 3.2)
    reference_strength = _blur(reference_detail * reference_detail, 3)
    model_strength = _blur(model_detail * model_detail, 3)
    gain = np.clip(np.sqrt((model_strength + 2) / (reference_strength + 2)) - 1, 0, 1.5)
    gain *= np.clip((agreement - 0.56) / 0.36, 0, 1)
    if confidence is not None:
        gain *= confidence

    # Apply the model's gain to the observed luminance profile.
    adjustment = np.clip((0.45 + gain) * reference_detail, -28, 28)
    return np.clip(np.rint(reference + adjustment), 0, 255).astype(np.uint8)


def _stroke_center_adjustment(luminance):
    smooth = _blur(luminance, 0.68)
    height, width = smooth.shape
    margin = 3
    padded = cv2.copyMakeBorder(smooth, margin, margin, margin, margin, cv2.BORDER_REFLECT_101)
    brighter = np.zeros_like(smooth)
    darker = np.zeros_like(smooth)
    for radius in (2, 3):
        diagonal = radius - 1
        for dy, dx in ((radius, 0), (0, radius), (diagonal, diagonal), (diagonal, -diagonal)):
            left = padded[margin + dy:margin + dy + height, margin + dx:margin + dx + width]
            right = padded[margin - dy:margin - dy + height, margin - dx:margin - dx + width]
            # Both sides must support the peak or trough before boosting it.
            np.maximum(brighter, smooth - np.maximum(left, right), out=brighter)
            np.maximum(darker, np.minimum(left, right) - smooth, out=darker)
    gap = np.maximum(brighter - 1.6, 0)
    stroke = np.maximum(darker - 1.6, 0)
    return np.clip(0.58 * (gap - 0.65 * stroke), -17, 17)


def stroke_confidence(luminance, noise_floor=0.0, radius=2):
    """Confidence in recorded contours, including the gaps between close strokes."""
    dx, dy = _gradients(luminance, 1.0)
    slope = np.sqrt(_blur(dx * dx + dy * dy, 1.6))
    gradient = np.clip((slope - 0.9 - 0.28 * noise_floor) / (2.0 + 0.12 * noise_floor), 0, 1)
    ridge = np.clip((np.abs(_stroke_center_adjustment(luminance)) - 0.24 * noise_floor)
                    / (2.2 + 0.5 * noise_floor), 0, 1)
    footprint = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(np.maximum(gradient, ridge), footprint)


def recover_glyph_prior(capture, *, deblur, noise_floor=0.0):
    """Stage 1: build a restored canvas and a stroke confidence map in its coordinates."""
    base = deblur_supported_strokes(capture) if deblur else capture
    observed = cv2.cvtColor(capture, cv2.COLOR_RGB2GRAY)
    confidence = np.empty_like(observed)
    # Low-noise text needs its line context, including the spaces between
    # glyphs. A narrower margin limits the influence of residual noise spikes.
    radius = 17 if noise_floor < HIGH_NOISE_FLOOR else 6
    confidence_gain = 0.65 / 0.42 if radius == 17 else 1.0
    for band, rows, inner in _strips(len(observed)):
        region = observed[band].astype(np.float32)
        support = stroke_confidence(region, noise_floor, radius=radius)
        core = np.rint(support[inner] * 255)
        confidence[rows] = np.minimum(255, core * confidence_gain).astype(np.uint8)
    return base, confidence


def _suppress_edge_halos(sharpened, reference):
    neighborhood = np.ones((9, 9), dtype=np.uint8)
    lower = cv2.erode(reference, neighborhood)
    upper = cv2.dilate(reference, neighborhood)
    # The stronger the observed transition, the more tightly we can trust
    # its local brightness range and limit overshoot.
    strength = np.clip((upper - lower - 60) / 40, 0, 1)
    bounded = np.clip(sharpened, lower - 4.5, upper + 4.5)
    return sharpened + strength * (bounded - sharpened)


def sharpen_supported_strokes(reference, prediction, *, observed=None, confidence=None, flat_denoise=0.0):
    """Stage 2: transfer model sharpness to supported contours and suppress flat-area noise."""
    if reference.shape != prediction.shape:
        raise ValueError("参考图与超分结果尺寸必须一致")
    if observed is not None and reference.shape != observed.shape:
        raise ValueError("融合帧与超分结果尺寸必须一致")
    if confidence is not None and reference.shape[:2] != confidence.shape:
        raise ValueError("字形置信图与超分结果尺寸必须一致")
    color = cv2.cvtColor(reference, cv2.COLOR_RGB2YCrCb)
    luminance = color[..., 0].copy()
    for band, rows, inner in _strips(len(luminance)):
        model = cv2.cvtColor(prediction[band], cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
        reference_band = luminance[band].astype(np.float32)
        support = None if confidence is None else confidence[band].astype(np.float32) / 255
        sharpened = _sharpen_band(reference_band, model, support)
        if observed is not None:
            capture = cv2.cvtColor(observed[band], cv2.COLOR_RGB2GRAY).astype(np.float32)
            sharpened = np.rint(sharpened + _stroke_center_adjustment(capture))
            sharpened = np.clip(np.rint(_suppress_edge_halos(sharpened, reference_band)), 0, 255)
        if flat_denoise and support is not None:
            sharpened = sharpened.astype(np.float32)
            quiet = np.clip(1 - support / 0.65, 0, 1) ** 2
            sharpened += flat_denoise * quiet * (_blur(sharpened, 1.45) - sharpened)
            sharpened = np.clip(np.rint(sharpened), 0, 255)
        color[rows, :, 0] = sharpened[inner]
    return cv2.cvtColor(color, cv2.COLOR_YCrCb2RGB)


def retain_capture_colors(capture, enhanced):
    """Keep observed RGB and local exposure; transfer only luminance edge detail."""
    if capture.shape != enhanced.shape:
        raise ValueError("保色处理需要同尺寸的观测图与增强图")
    result = np.empty_like(capture)
    neighborhood = np.ones((9, 9), np.uint8)
    for band, rows, inner in _strips(len(capture), margin=36):
        observed, proposal = capture[band], enhanced[band]
        original = cv2.cvtColor(observed, cv2.COLOR_RGB2GRAY).astype(np.float32)
        repaired = cv2.cvtColor(proposal, cv2.COLOR_RGB2GRAY).astype(np.float32)
        delta = repaired - original
        # A global median misses local darkening inside colored panels.
        detail = np.clip(delta - _blur(delta, 10), -32, 32)
        dx, dy = _gradients(original, 1.2)
        support = np.clip((np.sqrt(_blur(dx * dx + dy * dy, 1.2)) - .7) / 1.8, 0, 1)
        detail *= support
        saturation = observed.max(axis=2).astype(np.float32) - observed.min(axis=2)
        detail *= 1 - 0.70 * np.clip((saturation - 24) / 72, 0, 1)
        # Limit transferred detail to the capture's local range. Removing a
        # contrast/exposure difference with a high pass alone creates dark and
        # white rings around broad, low-contrast panel boundaries.
        detail = np.clip(detail, cv2.erode(original, neighborhood) - original - 2,
                         cv2.dilate(original, neighborhood) - original + 2)
        corrected = apply_luminance_delta(observed, detail)
        result[rows] = corrected[inner]
    return result
