from dataclasses import dataclass
from pathlib import Path


WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"
SLIDE_SR_BACKEND = "realesrgan"
SWINIR_PRETRAINED = WEIGHTS_DIR / "swinir-light-x2.pth"
SWINIR_FINETUNED = WEIGHTS_DIR / "swinir-slide-x2.pth"
SWINIR_URL = (
    "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
    "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
)
SWINIR_SHA256 = "193b229909ca89cd8b55de9c9e7fce146ae759d59dfcd78d8feb9dd1d6fa0fd7"
SWINIR_BYTES = 17_147_989
REALESRGAN_PRETRAINED = WEIGHTS_DIR / "real-esrgan-x2plus.pth"
REALESRGAN_FINETUNED = WEIGHTS_DIR / "real-esrgan-slide-x2.pth"
REALESRGAN_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/"
    "RealESRGAN_x2plus.pth"
)
REALESRGAN_SHA256 = "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"
REALESRGAN_BYTES = 67_061_725


@dataclass(frozen=True)
class ModelAsset:
    name: str
    pretrained: Path
    finetuned: Path
    url: str
    sha256: str
    size_bytes: int


MODELS = {
    "swinir": ModelAsset("SwinIR-S", SWINIR_PRETRAINED, SWINIR_FINETUNED, SWINIR_URL, SWINIR_SHA256, SWINIR_BYTES),
    "swinir-mid": ModelAsset(
        "SwinIR-M",
        WEIGHTS_DIR / "swinir-mid-x2.pth",
        WEIGHTS_DIR / "swinir-mid-slide-x2.pth",
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x2.pth",
        "ac6d4895f73aa1b3d563937e29dcedcfdff4d401280e248f23db3c6f68e8343b",
        59_019_939,
    ),
    "realesrgan": ModelAsset("Real-ESRGAN", REALESRGAN_PRETRAINED, REALESRGAN_FINETUNED, REALESRGAN_URL, REALESRGAN_SHA256, REALESRGAN_BYTES),
}

OCR_ROOT = WEIGHTS_DIR / "ocr"
OCR_RUNTIME = OCR_ROOT / "runtime"
OCR_GPU_RUNTIME = OCR_ROOT / "gpu_runtime"
OCR_RELEASE = "v3.10.0"
OCR_ONNX_BASE = f"https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/{OCR_RELEASE}/onnx/PP-OCRv5"
OCR_MODELS = {
    "det": ("ch_PP-OCRv5_det_mobile.onnx", "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"),
    "rec": ("ch_PP-OCRv5_rec_mobile.onnx", "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5"),
}
OCR_SERVER_REC = (
    "ch_PP-OCRv5_rec_server.onnx",
    "e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a",
)

CONTEXT_ROOT = WEIGHTS_DIR / "text-context"
CONTEXT_REVISION = "615e6e09ef9a69ec487bc7c641ec3a311e2c11b9"
CONTEXT_WEIGHTS_SHA256 = "73df11fd36fb7595aa29fb04182bebe108793357cb577c0bbe35f9ab0a8635e4"
