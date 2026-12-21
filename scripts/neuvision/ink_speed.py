"""Optional OpenVINO CPU execution for verified preview graphs."""
from functools import lru_cache
from importlib.util import find_spec
import os
import cv2
import numpy as np

if __package__:
    from . import ink_cpu
else:
    import ink_cpu


def enabled(path):
    mode=os.getenv("NEUVISION_CPU_ENGINE","auto").strip().lower()
    if mode not in ("auto","ort","openvino"):
        raise ValueError("NEUVISION_CPU_ENGINE 应为 auto、ort 或 openvino。")
    if mode=="ort" or path.parent!=ink_cpu.WEIGHTS or path.name not in (
            "ink-cpu-fast.onnx","ink-cpu-color.onnx","ink-formula.onnx","ink-micro.onnx","ink-overlap.onnx"):
        return False
    if os.getenv("NEUVISION_CPU_MODEL") or os.getenv("NEUVISION_CPU_PREVIEW_MODEL"):
        return False
    return mode=="openvino" or find_spec("openvino") is not None


@lru_cache(maxsize=1)
def core():
    import openvino as ov
    engine=ov.Core()
    # Compiled CPU graphs only, no images. A read-only distribution must
    # still work with in-memory compilation.
    if os.getenv("NEUVISION_CPU_CACHE","1")!="0":
        cache=ink_cpu.WEIGHTS/".cpu-cache"
        try:
            cache.mkdir(exist_ok=True)
            if os.access(cache,os.W_OK):
                engine.set_property({"CACHE_DIR":str(cache)})
        except (OSError,RuntimeError):
            pass
    return engine


@lru_cache(maxsize=4)
def request(path,n):
    data,sha=ink_cpu.checked_model(path)
    import openvino as ov
    engine=core()
    model=engine.read_model(data)
    prepare=ov.preprocess.PrePostProcessor(model)
    spec=prepare.input()
    spec.tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC"))
    spec.model().set_layout(ov.Layout("NCHW"))
    # Fuse float conversion, channel order and normalization into the graph.
    spec.preprocess().convert_element_type(ov.Type.f32).mean(
        [.485*255,.456*255,.406*255]).scale([.229*255,.224*255,.225*255])
    options={"INFERENCE_NUM_THREADS":n,"NUM_STREAMS":1,"PERFORMANCE_HINT":"LATENCY",
             "ENABLE_CPU_PINNING":False}
    compiled=engine.compile_model(prepare.build(),"CPU",options)
    devices=compiled.get_property("EXECUTION_DEVICES")
    if list(devices)!=["CPU"]:
        raise RuntimeError(f"预览未使用纯 CPU 设备 {devices}")
    return compiled.create_infer_request(),sha


def release():
    request.cache_clear()
    core.cache_clear()


def forward(net,src,edge,during=None):
    h,w=src.shape[:2]
    scale=min(1.,edge/max(h,w))
    if scale<1:
        src=cv2.resize(src,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_LINEAR)
    ih,iw=src.shape[:2]
    if ih%16 or iw%16:
        src=cv2.copyMakeBorder(src,0,-ih%16,0,-iw%16,cv2.BORDER_REPLICATE)
    # The caller owns the scanner lock until the mask has been consumed.
    x=np.ascontiguousarray(src[None])
    if during is None:
        result=net.infer([x],share_inputs=True,share_outputs=True)
        logits=result[0][0,0,:ih,:iw]
    else:
        # Hold an owning reference to x until the CPU request is complete,
        # including when the independent image processing raises an exception.
        net.start_async([x],share_inputs=True)
        try:
            during()
        finally:
            net.wait()
        logits=net.get_output_tensor(0).data[0,0,:ih,:iw]
    if not cv2.checkRange(logits)[0]:
        raise RuntimeError("CPU 笔迹概率无效，已停止处理。")
    if scale<1:
        logits=cv2.resize(logits,(w,h))
    return logits,[iw,ih]
