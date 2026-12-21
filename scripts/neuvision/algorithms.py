"""All public functions consume and return RGB uint8 images."""
import cv2
import numpy as np


def gamma_correct(rgb, gamma=0.75):
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma 必须为正数；本项目采用 y=x**gamma，gamma<1 提亮")
    table = np.rint(255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return cv2.LUT(rgb, table)


def clahe_luminance(rgb, clip_limit=2.0, grid=8):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def denoise_nlm(rgb, h=5.0):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    clean = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)
    return cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)


def apply_luminance_delta(rgb, delta):
    """Apply an equal RGB shift, bounded by the gamut of each observed color."""
    lower = -rgb.min(axis=2).astype(np.int16)
    upper = 255 - rgb.max(axis=2).astype(np.int16)
    adjustment = np.clip(np.rint(delta), lower, upper).astype(np.int16)
    return (rgb.astype(np.int16) + adjustment[:, :, None]).astype(np.uint8)


def gray_world(rgb):
    """Bounded gray-world correction. Explicit opt-in for colored teaching material."""
    x = rgb.astype(np.float32)
    means = x.mean(axis=(0, 1))
    gains = np.clip(means.mean() / np.maximum(means, 1), 0.8, 1.25)
    return np.clip(x * gains, 0, 255).astype(np.uint8)


def document_illumination(rgb):
    """Light-background, flat paper only; closing estimates the background."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0]
    size = max(15, min(101, (min(luminance.shape) // 20) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    background = cv2.morphologyEx(luminance, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background.astype(np.float32), (0, 0), size / 3)
    corrected = luminance.astype(np.float32) * 235.0 / np.maximum(background, 20.0)
    lab[:, :, 0] = np.clip(corrected, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def multiscale_retinex(rgb):
    """Luminance MSR baseline, not the complete MSRCR implementation."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0].astype(np.float32) + 1.0
    response = np.zeros_like(luminance)
    for sigma in (15.0, 80.0, 250.0):
        illumination = cv2.GaussianBlur(luminance, (0, 0), sigma)
        response += (np.log(luminance) - np.log(illumination)) / 3.0
    lo, hi = np.percentile(response, (1, 99))
    if hi - lo < 1e-6:
        return rgb.copy()
    enhanced = np.clip((response - lo) * 255.0 / (hi - lo), 0, 255)
    lab[:, :, 0] = np.clip(0.65 * enhanced + 0.35 * (luminance - 1), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def unsharp(rgb, amount=0.3):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    blur = cv2.GaussianBlur(luminance, (0, 0), 1.0)
    lab[:, :, 0] = np.clip(luminance + amount * (luminance - blur), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def edge_frequency_ratio(gray):
    """Compare second and first derivatives after suppressing single-pixel noise."""
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.55)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.125)
    curvature = cv2.Laplacian(smooth, cv2.CV_32F)
    return float(np.sqrt(np.mean(curvature ** 2) / max(1e-5, np.mean(dx ** 2 + dy ** 2))))


def order_corners(corners, image_shape):
    """Return TL, TR, BR, BL based on the axes of the displayed image."""
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("四角坐标必须为 4×2 有限数值数组")
    h, w = image_shape[:2]
    if np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h):
        raise ValueError("角点需要落在画面内")
    # A fixed input order makes ties deterministic, even for a diamond.
    points = points[np.lexsort((points[:, 1], points[:, 0]))]
    hull = cv2.convexHull(points).reshape(-1, 2)
    if len(hull) != 4 or cv2.contourArea(hull) < 16:
        raise ValueError("请选取四个不同的外角，围出有效的四边形")

    # The hull has clockwise winding in image coordinates. For each possible
    # start, prefer averaged opposite edges that point right and down.
    edges = np.roll(hull, -1, axis=0) - hull
    axes = edges - np.roll(edges, -2, axis=0)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    start = int(np.argmax(axes[:, 0] + np.roll(axes[:, 1], -1)))
    return np.roll(hull, -start, axis=0)


def rectification_matrix(image_shape, corners):
    points = order_corners(corners, image_shape)
    tl, tr, br, bl = points
    width = max(2, round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = max(2, round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    return cv2.getPerspectiveTransform(points, target), (width, height)


def rectify(rgb, corners):
    """Warp four corners from EXIF-oriented source coordinates in any order."""
    matrix, size = rectification_matrix(rgb.shape, corners)
    return cv2.warpPerspective(rgb, matrix, size, flags=cv2.INTER_LINEAR)
