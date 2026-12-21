"""Recover the tone of a predominantly light slide or printed page from camera pixels."""
import cv2
import numpy as np

from .video_noise import denoise_video


def _projection_model(rgb, valid, inset=False):
    """Fit the white of the screen from a sparse grid, ignoring pictures and ink."""
    h, w = rgb.shape[:2]
    if min(h, w) < 96 or max(h, w) > 4 * min(h, w):
        return None
    nx, ny = (max(10, round(24 * d / max(h, w))) for d in (w, h))
    size = nx * 16, ny * 16
    sample = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    mask = np.ones_like(gray, bool)
    if valid is not None:
        mask = cv2.resize(valid.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) == 255
        if mask.mean() < .6:
            return None
    low, mid, white, high = np.percentile(gray[mask], (1, 55, 95, 99))
    if low < 20 or mid < 95 or white > 226 or high - low < 20:
        return None

    # Estimate RGB together at the same bright (but not specular) sample positions.
    cells = sample.reshape(ny, 16, nx, 16, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 256, 3)
    values = gray.reshape(ny, 16, nx, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    idx = np.argpartition(values, (202, 228), axis=1)[:, 202:228]
    whites = cells[np.arange(len(cells))[:, None], idx].mean(axis=1)
    ok = mask.reshape(ny, 16, nx, 16).all((1, 3)).ravel() & (np.ptp(whites, axis=1) < 55)
    if ok.mean() < .60:
        return None

    # A smooth quadratic per channel captures a projector's hot spot. Robust
    # reweighting prevents photos or colored panels pulling the surface down.
    y, x = np.mgrid[:ny, :nx].reshape(2, -1)
    x, y = (x + .5) / nx - .5, (y + .5) / ny - .5
    basis = np.column_stack([np.ones_like(x), x, y, x * y, x * x, y * y])
    weights = ok[:, None]
    for tolerance in (18, 11, 7, 5, 4, 4):
        coef = np.linalg.lstsq(basis * weights, whites * weights, rcond=None)[0]
        fitted = basis @ coef
        error = np.max(np.abs(whites - fitted), axis=1)
        weights = (ok / (1 + (error / tolerance) ** 2))[:, None]
    # A verified light boundary supplies evidence that the scene is a screen.
    # Allow more coloured artwork but still require a coherent white field.
    tolerance, fit_fraction, white_fraction = (8, .35, .22) if inset else (5, .60, .37)
    if np.mean(error[ok] < tolerance) < fit_fraction:
        return None
    surface = fitted.reshape(ny, nx, 3).astype(np.float32)
    deficit = cv2.resize(surface, size, interpolation=cv2.INTER_CUBIC) - sample
    # Require a large matching white field AND repeated dark-on-light detail.
    # Skip smooth gradients, dark slides and pages filled by a photograph.
    if np.mean(np.abs(deficit).max(axis=2)[mask] < tolerance) < white_fraction:
        return None
    gap = cv2.cvtColor(deficit, cv2.COLOR_RGB2GRAY)
    fine = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.4) - gray
    ink = (fine > 4) & (gap > 10) & mask
    if ink.mean() < .005 or np.mean(ink.reshape(ny, 16, nx, 16).sum((1, 3)) >= 4) < .10:
        return None
    # Bound both veil removal and channel imbalance, including when dark
    # graphics are colored. The original slide is not available at runtime.
    # The fabric seam can occupy the extreme dark tail of the distribution.
    quantile = 99.25 if inset else 99.85
    span = float(np.percentile(gap[mask], quantile))
    if span < 1:
        return None
    gain = float(np.clip(225 / span, 1.25, 3.35 if inset else 5.5))
    dark_rgb = np.percentile(deficit[mask & (gap > 0)], quantile, axis=0)
    balance = np.clip((225 / gain) / np.maximum(dark_rgb, 1), .88, 1.30)
    return surface, gain, tuple(float(v) for v in balance)


def restore_projection(rgb, valid=None, *, sharpen=True, inset=False):
    """Restore a rectified light slide. Return the input unchanged if uncertain."""
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
    model = _projection_model(rgb, valid, inset)
    if model is None:
        return rgb, {"applied": False}
    surface, gain, balance = model
    h, w = rgb.shape[:2]
    field = cv2.resize(surface, (w, h), interpolation=cv2.INTER_CUBIC)
    cv2.subtract(field, rgb, dst=field, dtype=cv2.CV_32F)
    cv2.multiply(field, balance, dst=field)
    luma = cv2.cvtColor(field, cv2.COLOR_RGB2GRAY)
    strength = float(np.clip((gain - 2) / 2, 0, 1)) if sharpen else 0.
    if strength:
        sigma = min(4., max(1., 2.2 * max(w, h) / 1280))
        low = cv2.GaussianBlur(luma, (0, 0), sigma)
        cv2.addWeighted(luma, 1 + 1.25 * strength, low, -1.25 * strength, 0, dst=luma)
    # Chroma only is smoothed at half resolution. Subtracting its own luma
    # before adding it back keeps fine monochrome strokes at full resolution.
    small = cv2.resize(field, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), .6)
    color = cv2.resize(small, (w, h), dst=field, interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(luma, 1, cv2.cvtColor(color, cv2.COLOR_RGB2GRAY), -.85, -1.85, dst=luma)
    result = cv2.addWeighted(color, -.85 * gain, cv2.cvtColor(luma, cv2.COLOR_GRAY2RGB),
                             -gain, 255, dtype=cv2.CV_8U)
    if valid is not None:
        result[~valid] = 255
    return result, {
        "applied": True,
        "method": "quadratic_screen_white",
        "contrast_gain": gain,
        "channel_balance": list(balance),
        "sharpen": strength,
    }


def _screen_size(corners, shape):
    """Estimate the aspect of a rectangular screen under a pinhole camera."""
    h, w = shape[:2]
    # The homography columns for the two in-plane axes are orthogonal
    # after camera calibration. Assume square pixels and a centred lens.
    pts = np.float32(corners) - np.float32([w / 2, h / 2])
    hom = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), pts)
    edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    width, height = max(edges[::2]), max(edges[1::2])
    denom = hom[2, 0] * hom[2, 1]
    if abs(denom) > 0.002:
        focal_sq = -np.dot(hom[:2, 0], hom[:2, 1]) / denom
        if (0.45 * max(h, w)) ** 2 < focal_sq < (1.6 * max(h, w)) ** 2:
            hom[2] *= np.sqrt(focal_sq)
            aspect = np.linalg.norm(hom[:, 0]) / np.linalg.norm(hom[:, 1])
            if 0.6 < aspect * height / width < 1.65:
                # Retain optical samples on the short side, never upsample
                # one dimension just because the estimate is uncertain.
                width, height = min(width, height * aspect), min(height, width / aspect)
    return max(2, round(float(width))), max(2, round(float(height)))


def _lift_seams(rgb):
    """Compensate only the narrow dark binding at either side of the screen."""
    h, w = rgb.shape[:2]
    margin = max(3, w // 36)
    for side in (rgb, rgb[:, ::-1]):
        strip = side[:, :2 * margin]
        gray = cv2.cvtColor(strip[::max(1, h // 220)], cv2.COLOR_RGB2GRAY)
        profile = np.percentile(gray, 85, axis=0)
        white = np.median(profile[margin:])
        if white < 135 or not (20 < np.median(profile[:3]) < white * .65):
            continue
        end = np.argmax(profile > white * .78)
        if 1 <= end < margin:
            gain = np.clip(white / np.maximum(profile[:end], 1), 1, 3.5)
            strip[:, :end] = np.clip(strip[:, :end] * gain[None, :, None], 0, 255)


def restore_screen(rgb, reference):
    """Rectify confident inset slides even when colour restoration is uncertain."""
    from .slide_detection import projection_bounds

    if rgb.shape != reference.shape:
        return restore_projection(rgb)
    corners, inset = projection_bounds(reference)
    if not inset:
        whole, info = restore_projection(rgb)
        min_area = .18 * rgb.shape[0] * rgb.shape[1]
        if info["applied"] or corners is None or cv2.contourArea(np.float32(corners)) < min_area:
            return whole, info
    w, h = _screen_size(corners, reference.shape)
    matrix = cv2.getPerspectiveTransform(
        np.float32(corners), np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    )
    rectified = cv2.warpPerspective(rgb, matrix, (w, h), flags=cv2.INTER_LINEAR)
    if inset:
        _lift_seams(rectified)
    result, detail = restore_projection(rectified, inset=inset)
    if not detail["applied"]:
        if not inset:
            return whole, info
        detail = {"applied": True, "method": "projection_rectified"}
    detail.update(screen_corners=corners, screen_size_wh=[w, h], inset=inset)
    return result, detail


def restore_paper(rgb, valid=None, *, denoise="auto"):
    """Estimate white and shadow levels without using any digital reference image."""
    clean, noise = denoise_video(rgb, denoise)
    if valid is None:
        valid = np.ones(rgb.shape[:2], dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        raise ValueError("画面内没有有效的文档区域")
    corrected, details = restore_projection(clean, valid)
    if details["applied"]:
        return corrected, {"noise": noise, **details}
    # A single bounded gain per channel keeps flat graphics and text edges intact.
    # Avoid mapping a tiny specular highlight to the paper's typical white level.
    pixels = clean[valid]
    white = np.percentile(pixels, 92, axis=0).astype(np.float32)
    gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)[valid]
    dark, middle = np.percentile(gray, [.5, 55])
    shadow = float(np.clip(dark - 10, 0, min(150, .85 * float(white.min()))))
    gain = np.clip(241 / np.maximum(white - shadow, 1), 1, 3.5)
    reliable = middle > 65 and float(white.min()) - dark > 18
    if reliable:
        levels = np.arange(256, dtype=np.float32)[:, None]
        curve = np.clip((levels - shadow) * gain + 8, 0, 255)
        lut = np.rint(curve).astype(np.uint8).reshape((256, 1, 3))
        result = cv2.LUT(clean, lut)
    else:
        result = clean.copy()
    result[~valid] = 255
    return result, {"noise": noise, "applied": bool(reliable), "white_rgb": white.tolist(),
                    "shadow": shadow, "gain_rgb": gain.tolist()}
