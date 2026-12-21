"""Page text detection and PP-OCRv5 recognition with local CPU/CUDA providers."""
from functools import lru_cache
from collections import OrderedDict
import hashlib
import math
import os
from pathlib import Path
import sys
from unicodedata import east_asian_width

import cv2
import numpy as np

from .io import staged_export, write_image, write_json
from .model_assets import OCR_MODELS, OCR_ROOT, OCR_RUNTIME, OCR_GPU_RUNTIME, OCR_SERVER_REC
from .vector import render_svg


LOW_CONFIDENCE = 0.8
_DLL_DIRECTORIES = []


@lru_cache(maxsize=1)
def page_reader():
    return PageReader(recognition=os.environ.get("NEUVISION_OCR_RECOGNITION", "auto"))


def _use_server(recognition, *, cuda, server_available, mobile_available):
    # The server recognizer can take tens of seconds per line on a CPU.
    # Multiple views of every line amplify that cost on a full slide.
    return recognition == "server" or (
        recognition == "auto" and server_available and (cuda or not mobile_available)
    )


class PageReader:
    def __init__(self, *, recognition="auto"):
        paths = {task: OCR_ROOT / spec[0] for task, spec in OCR_MODELS.items()}
        if recognition not in ("auto", "mobile", "server"):
            raise ValueError("recognition 应为 auto/mobile/server")
        server = OCR_ROOT / OCR_SERVER_REC[0]
        device = os.environ.get("NEUVISION_OCR_DEVICE", "auto")
        for runtime in (OCR_RUNTIME, OCR_GPU_RUNTIME):
            if runtime.is_dir() and str(runtime) not in sys.path:
                sys.path.insert(0, str(runtime))
        cuda = False
        if device != "cpu" and OCR_GPU_RUNTIME.is_dir():
            try:
                import torch
                cuda = torch.cuda.is_available()
                library = Path(torch.__file__).parent / "lib"
                if cuda and os.name == "nt":
                    _DLL_DIRECTORIES.append(os.add_dll_directory(str(library)))
            except (ImportError, OSError):
                cuda = False
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("无法载入 OCR 推理库，请检查 python scripts/fetch_ocr_assets.py 的安装结果") from error
        cuda = cuda and "CUDAExecutionProvider" in ort.get_available_providers()
        if _use_server(recognition, cuda=cuda, server_available=server.is_file(),
                       mobile_available=paths["rec"].is_file()):
            paths["rec"] = server
        self.model_name = "PP-OCRv5 server" if paths["rec"] == server else "PP-OCRv5 mobile"
        if not all(path.is_file() for path in paths.values()):
            raise RuntimeError("缺少 OCR 模型，请先运行 python scripts/fetch_ocr_assets.py")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.detector = ort.InferenceSession(str(paths["det"]), options, providers=["CPUExecutionProvider"])
        providers = ["CPUExecutionProvider"]
        if cuda:
            providers.insert(0, ("CUDAExecutionProvider", {
                "gpu_mem_limit": 384 * 1024**2, "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_use_max_workspace": "0", "do_copy_in_default_stream": "1",
            }))
        self.recognizer = ort.InferenceSession(str(paths["rec"]), options, providers=providers)
        self.runtime_device = self.recognizer.get_providers()[0]
        if device == "cuda" and self.runtime_device != "CUDAExecutionProvider":
            raise RuntimeError("OCR CUDA 推理未能启用，请检查 GPU runtime 与 CUDA/cuDNN")
        self.det_input = self.detector.get_inputs()[0].name
        self.rec_input = self.recognizer.get_inputs()[0].name
        self.characters = [""] + self.recognizer.get_modelmeta().custom_metadata_map["character"].split("\n") + [" "]
        self._line_cache = OrderedDict()

    def detect(self, rgb):
        height, width = rgb.shape[:2]
        scale = min(1, 1600 / max(height, width))
        det_w, det_h = (max(32, round(side * scale / 32) * 32) for side in (width, height))
        resized = cv2.resize(rgb[:, :, ::-1], (det_w, det_h), interpolation=cv2.INTER_LINEAR)
        mean = np.float32([0.485, 0.456, 0.406])
        std = np.float32([0.229, 0.224, 0.225])
        tensor = ((resized.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)[None]
        scores = self.detector.run(None, {self.det_input: tensor})[0][0, 0]
        contours, _ = cv2.findContours((scores >= 0.3).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:1000]:
            center, (w, h), angle = cv2.minAreaRect(contour)
            if min(w, h) < 3 or _contour_score(scores, contour) < 0.5:
                continue
            padding = 1.5 * w * h / (2 * (w + h))
            points = cv2.boxPoints((center, (w + 2 * padding, h + 2 * padding), angle))
            points *= np.float32([width / scores.shape[1], height / scores.shape[0]])
            boxes.append(_order_box(points))
        return _reading_order(boxes)

    def recognize_line(self, rgb):
        text, confidence, _ = self.recognize_line_scores(rgb)
        return text, confidence

    def recognize_line_scores(self, rgb):
        text, characters = self.recognize_line_details(rgb)
        scores = [item["confidence"] for item in characters]
        if not scores:
            return text, 0.0, 0.0
        return text, round(float(np.mean(scores)), 4), round(float(min(scores)), 4)

    def recognize_line_details(self, rgb):
        """Return CTC character scores and horizontal positions in the input crop."""
        key = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).digest()
        if key in self._line_cache:
            text, characters = self._line_cache[key]
            self._line_cache.move_to_end(key)
            return text, [dict(char) for char in characters]
        height, width = rgb.shape[:2]
        line_width = min(4096, max(1, math.ceil(48 * width / height)))
        resized = cv2.resize(rgb[:, :, ::-1], (line_width, 48), interpolation=cv2.INTER_LINEAR)
        tensor = np.zeros((1, 3, 48, max(320, line_width)), dtype=np.float32)
        tensor[0, :, :, :line_width] = resized.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1
        prediction = self.recognizer.run(None, {self.rec_input: tensor})[0][0]
        characters = self._decode_line(prediction, width, line_width, tensor.shape[-1])
        text = "".join(item["text"] for item in characters)
        self._line_cache[key] = text, [dict(char) for char in characters]
        if len(self._line_cache) > 96:
            self._line_cache.popitem(last=False)
        return text, characters

    def _decode_line(self, prediction, width, line_width, padded_width):
        """Collapse CTC blanks and repetitions and map back to the input width."""
        indices = prediction.argmax(axis=1)
        keep = (indices != 0) & (indices != np.r_[0, indices[:-1]])
        frames = np.flatnonzero(keep)
        positions = (frames + 0.5) * padded_width / len(prediction) * width / line_width
        characters = []
        for frame, position in zip(frames, positions, strict=True):
            index = indices[frame]
            distribution = prediction[frame]
            character = {"text": self.characters[index], "confidence": float(distribution[index]),
                         "center": float(np.clip(position, 0, width - 1))}
            # Context can use a plausible alternative when the strokes support it.
            if character["confidence"] < .97:
                choices = np.argpartition(distribution, -5)[-5:]
                choices = choices[np.argsort(distribution[choices])[::-1]]
                character["ocr_candidates"] = [
                    {"text": self.characters[index], "probability": float(distribution[index])}
                    for index in choices if index and distribution[index] >= .02
                    and len(self.characters[index]) == 1]
            characters.append(character)
        while characters and characters[0]["text"].isspace():
            characters.pop(0)
        while characters and characters[-1]["text"].isspace():
            characters.pop()
        return characters

    def read(self, rgb):
        lines = []
        for box in self.detect(rgb):
            text, confidence = self.recognize_line(crop_line(rgb, box))
            lines.append({"text": text, "confidence": confidence, "box": box.round(2).tolist()})
        return lines


def _contour_score(scores, contour):
    x, y, w, h = cv2.boundingRect(contour)
    inside = cv2.drawContours(np.zeros((h, w), np.uint8), [contour - (x, y)], 0, 1, cv2.FILLED)
    return cv2.mean(scores[y:y + h, x:x + w], mask=inside)[0]


def _order_box(points):
    points = points[np.argsort(points[:, 0], kind="stable")]
    left = points[:2][np.argsort(points[:2, 1])]
    right = points[2:][np.argsort(points[2:, 1])]
    return np.float32([left[0], right[0], right[1], left[1]])


def _reading_order(boxes):
    rows = []
    for box in sorted(boxes, key=lambda box: float(box[:, 1].mean())):
        center, height = box[:, 1].mean(), np.ptp(box[:, 1])
        if rows and abs(center - rows[-1][0]) < 0.45 * min(height, rows[-1][1]):
            rows[-1][2].append(box)
        else:
            rows.append((center, height, [box]))
    return [box for _, _, row in rows for box in sorted(row, key=lambda box: float(box[:, 0].min()))]


def line_projection(box):
    """Map the OCR quadrilateral into the recognizer's horizontal line coordinates."""
    points = np.float32(box)
    tl, tr, br, bl = points
    width = max(2, round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = max(2, round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(points, target)
    if height > 1.5 * width:
        rotation = np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]])
        return rotation @ transform, (height, width)
    return transform, (width, height)


def crop_line(rgb, box):
    transform, size = line_projection(box)
    return cv2.warpPerspective(rgb, transform, size, borderMode=cv2.BORDER_REPLICATE)


def text_layout(size, lines, texts):
    width, height = size
    elements = []
    for line, text in zip(lines, texts, strict=True):
        if not text:
            continue
        points = np.float32(line["box"])
        left, top = np.maximum(points.min(axis=0), 0)
        right, bottom = np.minimum(points.max(axis=0), [width, height])
        units = sum(1 if east_asian_width(ch) in ("W", "F") else 0.56 for ch in text)
        font_size = max(1, min(0.85 * (bottom - top), (right - left) / units))
        baseline = min(height, (top + bottom) / 2 + 0.35 * font_size)
        elements.append({"type": "text", "text": text, "x": float(left), "y": float(baseline), "font_size": float(font_size)})
    return {"width": width, "height": height, "title": "NEUVision 课件文字", "elements": elements}


def save_text_result(output, page, lines, report, reviewed=None):
    output = Path(output)
    texts = [line["text"] for line in lines] if reviewed is None else reviewed
    mode = "ocr" if reviewed is None else "svg"
    report = dict(report, output_mode=mode, exported_lines=sum(bool(text) for text in texts))
    if reviewed is not None:
        report["vector_scope"] = "editable_text"
    with staged_export(output, ".ocr-") as staged:
        write_image(staged / "reference.png", page)
        write_json(staged / "ocr.json", {"size_wh": list(page.shape[:2][::-1]), "lines": lines})
        (staged / "text.txt").write_text("\n".join(filter(None, texts)), encoding="utf-8")
        if reviewed is not None:
            layout = text_layout(page.shape[:2][::-1], lines, texts)
            write_json(staged / "layout.json", layout)
            render_svg(layout, staged / "result.svg")
        write_json(staged / "report.json", report)
    return page, report, output
