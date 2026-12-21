"""Suppress residual video noise without smoothing supported stroke edges."""
import cv2
import numpy as np

from .stroke_protection import HIGH_NOISE_FLOOR, _blur, stroke_confidence


def noise_mode(value):
    if isinstance(value, bool):
        return "on" if value else "off"
    if value not in ("auto", "on", "off"):
        raise ValueError("视频降噪应为 auto/on/off")
    return value


def _noise_level(channel):
    """Estimate a high-pass noise floor on low-gradient patches, in 8-bit levels."""
    height = len(channel)
    rows = min(96, height)
    step = 3 if min(channel.shape) >= 32 else 1
    neighborhood = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    residuals, spreads = [], []
    for top in np.linspace(0, height - rows, min(5, height // rows), dtype=int):
        patch = channel[top:top + rows].astype(np.float32)
        smooth = _blur(patch, 2.0)
        spread = cv2.dilate(smooth, neighborhood) - cv2.erode(smooth, neighborhood)
        spreads.append(spread[::step, ::step].ravel())
        residuals.append((patch - smooth)[::step, ::step].ravel())
    spread = np.concatenate(spreads)
    residual = np.concatenate(residuals)[spread <= max(2.5, np.quantile(spread, 0.30))]
    magnitude = np.abs(residual - np.median(residual))
    # Keep low-amplitude compression noise visible to the estimate when the
    # quantized background also contains large, perfectly flat areas.
    cap = np.quantile(magnitude, 0.95)
    return float(np.sqrt(np.mean(np.minimum(magnitude, cap) ** 2)))


def _strength(noise, mode, chroma=False):
    threshold = 0.15 if chroma else 0.22
    if mode == "off" or (mode == "auto" and noise < threshold):
        return 0.0
    base = 0.66 if chroma else 0.50
    return min(0.96, base + 0.08 * noise)


def _smooth(data, confidence, noise, strength, chroma=False):
    sigma = (2.2 if chroma else 1.45) + min(0.7, 0.10 * noise)
    return data + strength * (1 - confidence) ** 2 * (_blur(data, sigma) - data)


def denoise_video(rgb, mode="auto", *, fused_background=None):
    """Denoise the fused capture before computing the glyph prior or the SR input."""
    mode = noise_mode(mode)
    if mode == "off":
        return rgb, None

    color = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    levels = [_noise_level(color[..., index]) for index in range(3)]
    strengths = [_strength(level, mode, chroma=index != 0) for index, level in enumerate(levels)]
    applied = any(strengths)
    info = {"mode": mode, "method": "edge_protected_luma_chroma", "applied": applied,
            "noise_y_cr_cb_8bit": [round(level, 4) for level in levels], "uses_temporal_background": False}
    if not applied:
        return rgb, info

    result = rgb.copy()
    height = len(color)
    temporal = cv2.cvtColor(fused_background, cv2.COLOR_RGB2YCrCb) if fused_background is not None else None
    info["uses_temporal_background"] = temporal is not None
    # Keep a wider margin around text in low-noise captures. In noisy
    # captures a wide margin can protect isolated noise spikes as if they were strokes.
    radius = 6 if max(levels) < HIGH_NOISE_FLOOR else 2
    for top in range(0, height, 256):
        bottom = min(top + 256, height)
        start, stop = max(0, top - 24), min(height, bottom + 24)
        raw = color[start:stop]
        adjusted = raw.copy()
        luma = raw[..., 0].astype(np.float32)
        luma_support = stroke_confidence(luma, levels[0], radius=radius)
        if temporal is not None:
            # Keep the sharp reference at edges and accept temporal samples
            # in the background where the blurred observations agree.
            residual = np.abs(_blur(luma - temporal[start:stop, :, 0], 2.0))
            temporal_weight = 0.86 * np.clip((13 - residual) / 9, 0, 1)
        for index, strength in enumerate(strengths):
            if not strength:
                continue
            channel = raw[..., index].astype(np.float32)
            support = luma_support
            if index:
                support = np.maximum(support, stroke_confidence(channel, levels[index], radius=radius))
            clean = _smooth(channel, support, levels[index], strength, chroma=index != 0)
            if temporal is not None:
                clean += temporal_weight * (1 - support) ** 2 * (temporal[start:stop, :, index] - clean)
            adjusted[..., index] = np.clip(np.rint(clean), 0, 255).astype(np.uint8)
        # Avoid a color conversion round-trip on pixels whose channels did not change.
        strip = slice(top - start, bottom - start)
        changed = np.any(raw[strip] != adjusted[strip], axis=2)
        clean = cv2.cvtColor(adjusted[strip], cv2.COLOR_YCrCb2RGB)
        result[top:bottom][changed] = clean[changed]
    return result, info


def denoise_guide_luma(gray, mode="auto"):
    """Clean an aligned video guide before measuring detail to transfer to a photo."""
    mode = noise_mode(mode)
    if mode == "off":
        return gray, None
    noise = _noise_level(gray)
    strength = _strength(noise, mode)
    if not strength:
        return gray, round(noise, 4)
    data = gray.astype(np.float32)
    clean = _smooth(data, stroke_confidence(data, noise), noise, strength)
    return np.clip(np.rint(clean), 0, 255).astype(np.uint8), round(noise, 4)
