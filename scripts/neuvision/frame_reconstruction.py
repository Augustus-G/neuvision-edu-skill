"""Project registered camera samples directly onto the doubled slide grid."""
import cv2
import numpy as np


DOUBLE_GRID = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]])


def resize_transform(source_size, target_size):
    """Map pixel centers from one width-height pair to another."""
    sx, sy = np.divide(target_size, source_size)
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


def _blur(values, sigma):
    return cv2.GaussianBlur(values, (0, 0), sigma)


def chromatic_residual(rgb_delta):
    """Measure color changes independently of an approximately uniform exposure shift."""
    smoothed = cv2.blur(rgb_delta, (5, 5))
    return smoothed.max(axis=2) - smoothed.min(axis=2)


class FrameReconstruction:
    """Refine planar registration and fuse frames with local agreement weights."""

    def __init__(self, reference, rectifier, size):
        self.size = size
        self.rectifier = rectifier
        self.projections = [(reference, DOUBLE_GRID @ rectifier)]
        # Bound the registration work even when the user imports a 4K clip.
        ratio = min(1, 1280 / max(size))
        self.registration_size = tuple(max(2, round(extent * ratio)) for extent in size)
        self.registration_grid = resize_transform(size, self.registration_size)
        self.gray_reference = self._registration_view(reference, rectifier)
        width, height = self.registration_size
        self.outline = np.float32([[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]])

    def _registration_view(self, frame, rectifier):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.warpPerspective(gray, self.registration_grid @ rectifier, self.registration_size,
                                   borderMode=cv2.BORDER_REPLICATE)

    def add(self, frame, camera_transform):
        coarse = self.rectifier @ camera_transform
        aligned = self._registration_view(frame, coarse)
        stop = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 26, 3e-5)
        try:
            # ECC returns a map from the template grid to the aligned input.
            correlation, inverse = cv2.findTransformECC(
                self.gray_reference, aligned, np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY, stop, None, 5,
            )
        except cv2.error:
            return {"accepted": False, "reason": "subpixel_alignment_failed"}
        vertices = cv2.perspectiveTransform(self.outline, inverse)
        displacement = float(np.linalg.norm(vertices - self.outline, axis=2).max())
        if not np.isfinite(correlation) or not np.isfinite(displacement):
            return {"accepted": False, "reason": "subpixel_alignment_failed"}
        details = {"ecc_correlation": round(correlation, 5), "ecc_max_displacement_px": round(displacement, 3)}
        if correlation < 0.95 or displacement > 6 or not cv2.isContourConvex(vertices[0]):
            return {**details, "accepted": False, "reason": "subpixel_alignment_uncertain"}
        try:
            refined = np.linalg.solve(inverse @ self.registration_grid, self.registration_grid @ coarse)
        except np.linalg.LinAlgError:
            return {**details, "accepted": False, "reason": "subpixel_alignment_failed"}
        self.projections.append((frame, DOUBLE_GRID @ refined))
        # Express the refined transform in the same camera coordinates as ORB.
        return {**details, "accepted": True, "homography": np.linalg.solve(self.rectifier, refined).tolist()}

    def render(self):
        """Combine cubic estimates with nearby recorded pixels at usable subpixel phases."""
        if len(self.projections) < 2:
            return None
        width, height = (extent * 2 for extent in self.size)
        result = np.empty((height, width, 3), dtype=np.uint8)
        reference, reference_map = self.projections[0]
        inverses = [(frame, np.linalg.inv(mapping)) for frame, mapping in self.projections]
        columns = np.arange(width, dtype=np.float32)
        # The exposure estimate uses Gaussian sigma 15 plus a smaller blur.
        margin = 76
        for top in range(0, height, 256):
            bottom = min(top + 256, height)
            start, end = max(0, top - margin), min(height, bottom + margin)
            strip_size = width, end - start
            offset = np.eye(3)
            offset[1, 2] = -start
            anchor = cv2.warpPerspective(reference, offset @ reference_map, strip_size, flags=cv2.INTER_CUBIC,
                                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            grid = np.empty((*anchor.shape[:2], 2), dtype=np.float32)
            grid[..., 0] = columns
            grid[..., 1] = np.arange(start, end, dtype=np.float32)[:, None]
            result[top:bottom] = _fuse_strip(anchor, grid, inverses)[top - start:bottom - start]
        return result


def _fuse_strip(anchor, grid, inverses):
    luminance = cv2.cvtColor(anchor, cv2.COLOR_RGB2GRAY)
    low_reference = _blur(luminance, 2.5)
    detail = luminance - _blur(luminance, 3.25)
    energy = _blur(detail ** 2, 4)
    textured = np.clip(energy / 12, 0, 1)
    total = anchor * 0.5
    weights = np.full(luminance.shape, 0.5, dtype=np.float32)
    for frame, transform in inverses:
        coordinates = cv2.perspectiveTransform(grid, transform)
        x, y = coordinates[..., 0], coordinates[..., 1]
        interpolated = cv2.remap(frame, coordinates, None, cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        measured = cv2.remap(frame, coordinates, None, cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        gray = cv2.cvtColor(interpolated, cv2.COLOR_RGB2GRAY)
        difference = low_reference - _blur(gray, 2.5)
        exposure = _blur(np.clip(difference, -20, 20), 15)
        residual = difference - exposure
        other_detail = gray - _blur(gray, 3.25)
        other_energy = _blur(other_detail ** 2, 4)
        similarity = _blur(detail * other_detail, 4) / np.sqrt(energy * other_energy + 1)
        compatible = np.clip((similarity - 0.4) / 0.48, 0, 1)
        weight = 1 - textured * (1 - compatible)
        weight *= np.clip((other_energy + 1) / (energy + 1), 0.55, 2)
        weight *= np.maximum(0, 1 - (residual / 12) ** 2) ** 2
        color_error = chromatic_residual(interpolated - anchor)
        color_error = np.maximum(color_error - 10, 0) / 12
        weight *= np.maximum(0, 1 - color_error ** 2) ** 2
        # Near a real sensor sample, use some measured intensity in place of
        # interpolation. The cubic estimate keeps sparse phases continuous.
        distance_sq = (x - np.rint(x)) ** 2 + (y - np.rint(y)) ** 2
        weight *= np.exp(-0.5 * distance_sq / 0.38 ** 2)
        weight *= (x > 1) & (x < frame.shape[1] - 2) & (y > 1) & (y < frame.shape[0] - 2)
        total += (0.7 * interpolated + 0.3 * measured + exposure[..., None]) * weight[..., None]
        weights += weight
    return np.clip(np.rint(total / weights[..., None]), 0, 255).astype(np.uint8)
