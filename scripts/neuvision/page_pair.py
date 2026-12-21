"""Register planar pages and recover clipped glare only from a second observation."""
import cv2
import numpy as np

from .frame_reconstruction import resize_transform
from .io import resize_limit


def _view(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 96 or max(rgb.shape[:2]) >= 32767):
        raise ValueError("请使用清晰完整的 RGB 页面，每边至少 96 像素。")
    gray = resize_limit(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 960)
    return gray, resize_transform(rgb.shape[1::-1], gray.shape[::-1])


def _strokes(gray):
    # Local dark contrast tolerates slow changes in illumination.
    return cv2.compare(cv2.subtract(cv2.blur(gray, (11, 11)), gray), 20, cv2.CMP_GT)


def _agreement(a, b, valid):
    a = cv2.bitwise_and(a, valid)
    nearby = cv2.dilate(b, np.ones((5, 5), np.uint8))
    return cv2.countNonZero(a & nearby) / max(1, cv2.countNonZero(a))


class _Page:
    def __init__(self, base):
        self.gray, self.grid = _view(base)
        self.size = base.shape[1::-1]
        self.ink = _strokes(self.gray)
        self.detector = cv2.SIFT_create(nfeatures=1350)
        self.keys, self.desc = self.detector.detectAndCompute(self.gray, None)
        if len(self.keys) < 16:
            raise ValueError("原图可对齐的细节太少，请拍清整页文字和四角。")

    def align(self, other):
        gray, grid = _view(other)
        keys, desc = self.detector.detectAndCompute(gray, None)
        if len(keys) < 16:
            raise ValueError("对照页可对齐的细节太少，请补拍清晰的同一页。")
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc, self.desc, k=2)
        # Repeated printed glyphs must not vote for the same target point.
        unique = {}
        for a, b in sorted(pairs, key=lambda pair: pair[0].distance):
            if a.distance < .76*b.distance:
                unique.setdefault(a.trainIdx, a)
        failed = "两张图片未能可靠对齐，请确认是同一页，并拍全纸面。"
        if len(unique) < 16:
            raise ValueError(failed)
        src = np.float32([keys[m.queryIdx].pt for m in unique.values()])
        dst = np.float32([self.keys[m.trainIdx].pt for m in unique.values()])
        matrix, support = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 2.5)
        if matrix is None or support is None or not np.isfinite(matrix).all():
            raise ValueError(failed)
        keep = support.ravel().astype(bool)
        if (keep.sum() < 16 or keep.mean() < .32 or
                cv2.contourArea(cv2.convexHull(dst[keep])) < .07*self.gray.size or
                cv2.contourArea(cv2.convexHull(src[keep])) < .07*gray.size):
            raise ValueError(failed)
        h, w = gray.shape
        corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        quad = cv2.perspectiveTransform(corners[None], matrix)[0]
        area = cv2.contourArea(quad, oriented=True) / self.gray.size
        if not cv2.isContourConvex(quad) or not .32 < area < 3.0:
            raise ValueError(failed)
        projected = cv2.perspectiveTransform(src[keep][None], matrix)[0]
        error = float(np.median(np.linalg.norm(projected - dst[keep], axis=1)))
        if error > 1.5:
            raise ValueError(failed)
        full = np.linalg.solve(self.grid, matrix @ grid)
        valid = cv2.warpPerspective(np.full(other.shape[:2], 255, np.uint8), full, self.size)
        valid = cv2.compare(valid, 255, cv2.CMP_EQ)
        coverage = cv2.countNonZero(valid) / valid.size
        if coverage < .55:
            raise ValueError("两张图片重叠区域太少，请拍全同一页。")
        aligned = cv2.warpPerspective(other, full, self.size, borderMode=cv2.BORDER_REPLICATE)
        size = self.gray.shape[::-1]
        region = cv2.erode(cv2.resize(valid, size, interpolation=cv2.INTER_NEAREST), None)
        ink = _strokes(cv2.warpPerspective(gray, matrix, size, borderMode=cv2.BORDER_REPLICATE))
        # A shared header or desk is not enough. A blank template may lack
        # handwritten answers, so allow substantially more ink in the base.
        a = _agreement(self.ink, ink, region)
        b = _agreement(ink, self.ink, region)
        if a < .35 or b < .65:
            raise ValueError("两页笔画位置差异较大，请核对版面和页码。")
        return aligned, valid, dict(homography=full.tolist(), inliers=int(keep.sum()),
                                    coverage=round(coverage, 4), error_px=round(float(error/self.grid[0, 0]), 3),
                                    base_agreement=round(a, 4), source_agreement=round(b, 4))


def register_page(base, other):
    """Map other onto base. Return RGB, a 0/255 overlap mask and source-to-base transform."""
    return _Page(base).align(other)


def _hotspots(gray):
    # A clipped highlight should be an island brighter than the surrounding
    # paper. Never use a difference of the two photos alone to infer glare.
    h, w = gray.shape
    hot = cv2.morphologyEx(cv2.compare(gray, 248, cv2.CMP_GE), cv2.MORPH_OPEN,
                           np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hot)
    for i in range(1, count):
        x, y, bw, bh, area = map(int, stats[i])
        if not (.001*gray.size <= area <= .20*gray.size and area > .33*bw*bh):
            continue
        if min(x, y, w-x-bw, h-y-bh) <= 1:
            continue
        pad = max(12, min(w, h)//13)
        roi = np.s_[max(0,y-pad):min(h,y+bh+pad), max(0,x-pad):min(w,x+bw+pad)]
        core = labels[roi] == i
        shell = labels[roi] == 0
        if shell.sum() < 128 or np.percentile(gray[roi][shell], 75) > 240:
            continue
        yield roi, core, shell


def _repair_patch(base, donor, valid, core, scale):
    # Undo the grid rounding/opening at native resolution. A faint pencil line
    # through the highlight must still split the transfer mask.
    kernel = np.ones((4*scale+1,)*2, np.uint8)
    coarse = cv2.resize(core.astype(np.uint8), base.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    white = gray >= 245
    mask = coarse & white
    for _ in range(2*scale):
        mask = cv2.dilate(mask, None) & white
    if cv2.countNonZero(mask & ~valid):
        return None
    rim = (cv2.dilate(mask, kernel) != 0) & (gray < 245) & (valid != 0)
    if np.count_nonzero(rim) < 64:
        return None

    # Estimate the paper colour immediately outside this particular highlight.
    # A whole-page or broad-window offset leaves a dark, tinted rectangle.
    paper = np.percentile(base[rim], 80, axis=0)
    offset = np.clip(paper - np.percentile(donor[rim], 80, axis=0), -48, 48)
    patch = cv2.add(donor, tuple(offset))
    if np.percentile(gray[rim], 80) >= 232:
        # A roll-off halo can cut across characters. Match paper right up to
        # the boundary, but ease in the much stronger stroke contrast. A hard
        # clip on normal paper needs the unattenuated observation throughout.
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        alpha = np.minimum(distance / (4*scale), 1)
        alpha = alpha*alpha*(3-2*alpha)
        diff = cv2.absdiff(base, patch)
        delta = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        floor = np.minimum(15.0 / np.maximum(delta, 1).astype(np.float32), 1)
        alpha += (1-alpha)*floor
        patch = cv2.blendLinear(base, patch, 1-alpha, alpha)
    return patch, mask


def reduce_glare(base, others):
    """Repair only white clipped pixels. Box coordinates refer to the original base page."""
    if not isinstance(others, (tuple, list)) or not 1 <= len(others) <= 3:
        raise ValueError("请补充同一页的 1 至 3 张不同角度照片。")
    page = _Page(base)
    spots = list(_hotspots(page.gray))
    sources = []
    result = base.copy()
    picked = {}
    best = {}
    for index, other in enumerate(others, 1):
        aligned, valid, stats = page.align(other)
        sources.append(stats)
        if not spots:
            continue
        small = cv2.resize(aligned, page.gray.shape[::-1], interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        overlap = cv2.resize(valid, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        ink = _strokes(gray)
        for n, (roi, core, shell) in enumerate(spots):
            if not overlap[roi][core].all():
                continue
            ring = shell & (overlap[roi] > 0)
            if ring.sum() < 128:
                continue
            # Reject a second hotspot, a finger or broad shadow. A useful
            # observation must reveal sharp dark detail on similarly lit paper.
            observed = gray[roi][core]
            paper = np.percentile(observed, 80)
            surround = np.percentile(gray[roi][ring], 80)
            density = np.count_nonzero(ink[roi][core]) / observed.size
            if (paper < 150 or paper >= 248 or abs(paper-surround) > 22
                    or not .006 < density < .42 or (observed >= 248).mean() > .08
                    or (np.ptp(small[roi][core], axis=1) > 45).mean() > .15):
                continue
            strength = np.mean(cv2.subtract(cv2.blur(gray[roi], (7, 7)), gray[roi])[core])
            if strength <= best.get(n, 1.0):
                continue
            # Bound blending to this island and explicitly exclude any dark
            # observed pixel, including strokes narrower than the working grid.
            w, h = page.size
            y, x = roi
            ys = slice(round(y.start*h/gray.shape[0]), round(y.stop*h/gray.shape[0]))
            xs = slice(round(x.start*w/gray.shape[1]), round(x.stop*w/gray.shape[1]))
            orig = base[ys, xs]
            patch = _repair_patch(orig, aligned[ys, xs], valid[ys, xs], core,
                                  max(1, round(w / gray.shape[1])))
            if patch is None:
                continue
            donor, region = patch
            # Report the finished native-resolution footprint for review.
            changed = region & np.any(orig != donor, axis=2)
            left, top, width, height = cv2.boundingRect(changed)
            if not width:
                continue
            cv2.copyTo(donor, region, result[ys, xs])
            best[n] = strength
            left += xs.start
            top += ys.start
            box = [left/w, top/h, (left+width)/w, (top+height)/h]
            picked[n] = dict(box=box, source=index, pixels=cv2.countNonZero(changed))
    warnings = []
    if not spots:
        warnings.append("未发现可确认的局部反光，已保留原图。")
    elif len(picked) < len(spots):
        warnings.append("部分亮斑缺少清晰的补拍内容，已保留原处。请换角度重拍。")
    if picked:
        warnings.append("请对照补拍原片，核对反光区域的文字和公式。")
    return result, dict(applied=bool(picked), warnings=warnings, sources=sources,
                        regions=[picked[i] for i in sorted(picked)], candidates=len(spots))
