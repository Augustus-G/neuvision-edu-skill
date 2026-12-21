"""Convert verified ExamInk-Seg into inference-only FP16 weights, without torch."""
from pathlib import Path
import numpy as np

if __package__:
    from .examink import SHA256, verify
else:
    from examink import SHA256, verify


def compact(source: Path, dest: Path):
    """Fuse BN in FP32. Save only conv weights (OHWI) and biases."""
    from safetensors import safe_open
    from safetensors.numpy import save_file
    if verify(source) != SHA256:
        raise ValueError("转换需要原始 FP32 权重。")
    if dest.exists():
        raise FileExistsError(dest)
    bank = {}
    prefix = "_orig_mod."
    with safe_open(str(source), framework="np") as tensors:
        names = set(tensors.keys())
        for key in sorted(names):
            if not key.startswith(prefix) or not key.endswith(".weight"):
                continue
            if len(tensors.get_slice(key).get_shape()) != 4:
                continue
            conv = key[:-len(".weight")]
            w = tensors.get_tensor(key)
            if conv + ".bias" in names:
                b = tensors.get_tensor(conv + ".bias")
            else:
                if conv.endswith(".0"):
                    bn = conv[:-1]+"1"
                else:
                    bn = conv[:-5]+"bn"+conv[-1]
                gain = tensors.get_tensor(bn+".weight") / np.sqrt(
                    tensors.get_tensor(bn+".running_var") + np.float32(1e-5))
                b = tensors.get_tensor(bn+".bias") - tensors.get_tensor(bn+".running_mean") * gain
                w = w * gain[:, None, None, None]
            name = conv[len(prefix):]
            bank[name+".bias"] = b.astype(np.float16)
            bank[name+".weight"] = np.ascontiguousarray(w.transpose(0,2,3,1), dtype=np.float16)
    save_file(bank, str(dest))
