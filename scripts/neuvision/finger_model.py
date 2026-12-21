"""Offline 192px page-margin segmentation. Only OpenCV CPU is used."""

from functools import lru_cache
import hashlib
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

WEIGHT = Path(__file__).resolve().parents[1] / "weights/finger-seg.onnx"
SHA256 = "fc0f3a1f295a2675e6b7310b55d7cf33c9f1d4ab5e8d3920d35712e5f2c6500a"
REFINE_WEIGHT = WEIGHT.with_name("finger-refine.onnx")
REFINE_SHA256 = "11699f0b3d164eae1f4818bf30d790c7d3c0ad4e35d7050a684dbdbe7b302aa8"
_lock = Lock()


@lru_cache(maxsize=2)
def _model(weight, digest):
    if not weight.is_file() or weight.stat().st_size > 300_000:
        return None
    data = weight.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        return None
    net = cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def _predict(rgb, weight, digest, prior=None):
    """Share each mutable OpenCV Net between preview and export threads."""
    try:
        with _lock:
            net = _model(weight, digest)
            if net is None:
                return None
            blob = cv2.dnn.blobFromImage(rgb, 1 / 255, (192, 192))
            if prior is not None:
                blob = np.concatenate((blob, cv2.resize(prior, (192, 192))[None, None]), axis=1)
            net.setInput(blob)
            return cv2.resize(net.forward()[0, 0], rgb.shape[1::-1])
    except (cv2.error, OSError):
        return None


def predict(rgb):
    return _predict(rgb, WEIGHT, SHA256)


def paper_overlap(rgb, prior):
    """Estimate the part of a real hand that overlaps the paper surface."""
    return _predict(rgb, REFINE_WEIGHT, REFINE_SHA256, prior)
