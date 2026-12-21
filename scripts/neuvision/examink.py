"""Inference-only ExamInk-Seg, using the published safetensors and torch operators.

The frozen ResNet-50 + U-Net++ graph reads the checkpoint's named tensors
directly. No Python checkpoint, hub code, training framework or downloads.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import os

import numpy as np

SHA256 = "f23fa08ab21b5acce191c29c3f96dced710ad36cd20a319ca4bdb79f9432c42f"
COMPACT_SHA256 = "4cb2a76156c543f4ad2df561924a6ec39ec0f827426e31854dc2dc63f572de5c"
URL = ("https://huggingface.co/ynyg/ExamInk-Seg/resolve/"
       "72bcd67da4c0e19cf5e64a3d316bf1a81b723126/model.safetensors")


def weights_path():
    if os.environ.get("NEUVISION_EXAM_MODEL"):
        return Path(os.environ["NEUVISION_EXAM_MODEL"])
    root = Path(__file__).resolve().parents[1] / "weights"
    small = root / "examink-fp16.safetensors"
    return small if small.is_file() else root / "examink.safetensors"


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() not in (SHA256, COMPACT_SHA256):
        raise ValueError("试卷模型校验失败，请重新获取 ExamInk-Seg 权重。")
    return digest.hexdigest()


class InkNet:
    def __init__(self, path, device, *, compact=False):
        import torch
        from safetensors.torch import load_file
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.mean = torch.tensor([.485, .456, .406], device=device)
        self.std = torch.tensor([.229, .224, .225], device=device)
        self.compact = compact
        if compact:
            self.params = {}
            for key, tensor in load_file(str(path)).items():
                if tensor.ndim == 4:
                    tensor = tensor.permute(0, 3, 1, 2)
                self.params[key] = tensor.to(device=device, dtype=self.dtype)
            return
        self.params = {k.removeprefix("_orig_mod."): v.to(device)
                       for k, v in load_file(str(path)).items() if k.startswith("_orig_mod.")}
        # Fuse running statistics once, in FP32. All convolutions use NHWC storage.
        for key in list(self.params):
            if not key.endswith(".running_mean"):
                continue
            bn = key[:-len(".running_mean")]
            if bn.endswith("downsample.1") or bn.startswith("decoder."):
                conv = bn[:-1] + "0"
            else:
                conv = bn[:-3] + "conv" + bn[-1]
            gain = self.params[bn+".weight"] * torch.rsqrt(self.params[bn+".running_var"] + 1e-5)
            self.params[conv+".weight"] = self.params[conv+".weight"] * gain[:, None, None, None]
            self.params[conv+".bias"] = self.params[bn+".bias"] - self.params[key] * gain
        for key, value in self.params.items():
            if value.ndim == 4:
                self.params[key] = value.to(dtype=self.dtype, memory_format=torch.channels_last)
            elif value.ndim == 1:
                self.params[key] = value.to(dtype=self.dtype)

    def _conv(self, x, key, step=1):
        w = self.params[key+".weight"]
        return self.torch.nn.functional.conv2d(x, w, self.params[key+".bias"], step, w.size(-1)//2)

    def _encode(self, x):
        x = self._conv(x, "encoder.conv1", 2).relu_()
        levels = [x]
        x = self.torch.nn.functional.max_pool2d(x, 3, 2, 1)
        for layer, count in enumerate((3, 4, 6, 3), 1):
            for i in range(count):
                key = f"encoder.layer{layer}.{i}."
                stride = 2 if layer > 1 and i == 0 else 1
                skip = self._conv(x, key+"downsample.0", stride) if i == 0 else x
                x = self._conv(x, key+"conv1").relu_()
                x = self._conv(x, key+"conv2", stride).relu_()
                x = (self._conv(x, key+"conv3") + skip).relu_()
            levels.append(x)
        return levels[::-1]

    def _attention(self, x, key):
        channels = self._conv(x.mean((2, 3), keepdim=True), key+".attention.cSE.1").relu_()
        channels = self._conv(channels, key+".attention.cSE.3").sigmoid_()
        spatial = self._conv(x, key+".attention.sSE.0").sigmoid_()
        # Both call sites pass a freshly allocated tensor, never a skip view.
        # Keep the original order of FP16 operations with a single temporary.
        scaled = x * channels
        return x.mul_(spatial).add_(scaled)

    def _decode(self, layers):
        # One resolution at a time. Within a column, finer skip features
        # are produced before the deeper blocks which concatenate them.
        for col in range(5):
            skips = [] if col == 4 else [layers[col+1]]
            for row in range(col if col < 4 else 0, -1, -1):
                key = f"decoder.blocks.x_{row}_{col}."
                x = self.torch.nn.functional.interpolate(layers[row], scale_factor=2, mode="nearest")
                layers[row] = None
                if skips:
                    x = self._attention(self.torch.cat([x, *skips], dim=1), key+"attention1")
                x = self._conv(x, key+"conv1.0").relu_()
                x = self._conv(x, key+"conv2.0").relu_()
                layers[row] = self._attention(x, key+"attention2")
                skips.insert(0, layers[row])
        return self._conv(layers[0], "segmentation_head.0")

    def __call__(self, rgb):
        with self.torch.inference_mode():
            raw = self.torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device)
            x = ((raw / 255 - self.mean) / self.std).to(self.dtype).permute(2, 0, 1)[None]
            logits = self._decode(self._encode(x))
            return logits[0, 0].sigmoid().float().cpu().numpy()


@lru_cache(maxsize=1)
def load_net(path, device="auto"):
    if not path.is_file():
        raise FileNotFoundError("去手写需要本地模型，请先运行 scripts/fetch_examink.py。")
    compact = verify(path) == COMPACT_SHA256
    try:
        import torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return InkNet(path, device, compact=compact)
    except ImportError as exc:
        raise RuntimeError("去手写需要安装 torch 和 safetensors。") from exc
