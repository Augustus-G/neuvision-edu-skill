"""Recommend a representative, focused frame from a short RGB burst."""
import cv2
import numpy as np


_HIGH_PASS = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])


def _focus(gray, region, area):
    """Reward coherent edges and discount high-frequency sensor noise."""
    dx = cv2.Sobel(gray, cv2.CV_16S, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_16S, 0, 1)
    high = cv2.filter2D(gray, cv2.CV_16S, _HIGH_PASS)
    gradient = (cv2.norm(dx, cv2.NORM_L2SQR, region) + cv2.norm(dy, cv2.NORM_L2SQR, region)) / (64 * area)
    # For independent noise the squared kernel norms are 12 per Sobel
    # direction and 36 for the high-pass filter. Subtract slightly more
    # than 24/64 of the noise proxy to avoid rewarding grain on flat areas.
    noise = cv2.norm(high, cv2.NORM_L2SQR, region) / (36 * area)
    return max(0.0, gradient - 0.42 * noise) + 1 / (1 + noise)


def _stability(thumbnails, region):
    """Downweight transient overlays and obstructions relative to the burst."""
    typical = np.median(thumbnails, axis=0).astype(np.uint8)
    # Allow one thumbnail pixel of camera jitter and 22 levels of exposure
    # variation before counting a difference against the candidate.
    low = cv2.subtract(cv2.erode(typical, None), 22)
    high = cv2.add(cv2.dilate(typical, None), 22)
    changes = []
    for view in thumbnails:
        residual = cv2.add(cv2.subtract(low, view), cv2.subtract(view, high))
        changes.append(cv2.mean(residual, region)[0])
    # Only penalize excess change. A residual of 50 over an extra 0.1%
    # of the slide halves the score. Keep changes common to the whole clip.
    excess = np.maximum(0, np.asarray(changes) - np.median(changes))
    return 1 / (1 + (excess / 0.05) ** 2)


def select_reference(frames, mask=None) -> int:
    """Return the best sample index, preferring earlier frames on exact ties."""
    if len(frames) == 0:
        raise ValueError("需要至少一帧才能推荐参考帧")
    height, width = frames[0].shape[:2]
    if min(height, width) == 0 or any(
        frame.shape != (height, width, 3) or frame.dtype != np.uint8 for frame in frames
    ):
        raise ValueError("参考帧需要同尺寸 RGB uint8 图像")
    left, top = 0, 0
    if mask is not None:
        if mask.shape != (height, width):
            raise ValueError("参考帧选区尺寸与画面不一致")
        mask = np.asarray(mask, dtype=np.uint8)
        left, top, width, height = cv2.boundingRect(mask)
        if not width or not height:
            raise ValueError("参考帧选区不能为空")
        mask = mask[top:top + height, left:left + width]
        if cv2.countNonZero(mask) == width * height:
            mask = None
    if len(frames) == 1:
        return 0

    # Evaluate focus one frame at a time at <= 640 px and keep only
    # thumbnails across samples. Crop first so a distant slide stays useful.
    scale = min(1.0, 640 / max(width, height))
    size = tuple(max(1, round(n * scale)) for n in (width, height))
    thumb_size = tuple(max(1, n // 4) for n in size)
    area = size[0] * size[1]
    region = thumb_region = None
    if mask is not None:
        region = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        inner = cv2.erode(region, None)
        if cv2.countNonZero(inner):
            region = inner
        area = max(1, cv2.countNonZero(region))
        thumb_region = cv2.resize(region, thumb_size, interpolation=cv2.INTER_NEAREST)

    scores = np.empty(len(frames))
    thumbnails = np.empty((len(frames), *thumb_size[::-1]), np.uint8)
    for index, frame in enumerate(frames):
        gray = cv2.cvtColor(frame[top:top + height, left:left + width], cv2.COLOR_RGB2GRAY)
        if mask is not None:
            gray = cv2.copyTo(gray, mask)
        if scale < 1:
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        scores[index] = _focus(gray, region, area)
        if len(frames) >= 3:
            view = cv2.resize(gray, thumb_size, interpolation=cv2.INTER_AREA)
            thumbnails[index] = cv2.GaussianBlur(view, (3, 3), 0.9)
    if len(frames) >= 3:
        scores *= _stability(thumbnails, thumb_region)
    return int(np.argmax(scores))
