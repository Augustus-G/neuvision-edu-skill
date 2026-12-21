"""Install verified inference weights. Only the 102 MB file is kept on a fresh install."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuvision.examink import URL, COMPACT_SHA256, verify, weights_path
from neuvision.compact_ink import compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", action="store_true", help="仅安装原始 FP32 权重")
    args = parser.parse_args()
    path = weights_path()
    custom = bool(os.environ.get("NEUVISION_EXAM_MODEL"))
    if args.original and not custom:
        path = path.with_name("examink.safetensors")
    if path.is_file():
        if verify(path) == COMPACT_SHA256 or args.original or custom:
            print("模型校验通过", path)
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        source = path
        if not source.exists():
            source = Path(temp) / "model.safetensors"
            with urllib.request.urlopen(URL, timeout=90) as response, source.open("wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            verify(source)
        target = source
        if not args.original and not custom:
            target = Path(temp) / "examink-fp16.safetensors"
            try:
                compact(source, target)
                if verify(target) != COMPACT_SHA256:
                    raise ValueError("半精度校验失败")
            except (ImportError, ValueError) as error:
                print("无法生成已验证的轻量权重，保留原始版本。", error)
                target = source
            else:
                path = path.with_name(target.name)
        if target != path:
            target.replace(path)
    print("已安装并校验 ExamInk-Seg", path)


if __name__ == "__main__":
    main()
