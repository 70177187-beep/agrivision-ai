import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import psutil
import torch
from torchvision.models import mobilenet_v3_small

from backend.app.model import MODEL_DIR, Runtime, decode, preprocess

def timed(function):
    started = perf_counter()
    result = function()
    return result, (perf_counter() - started) * 1000

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("leaf", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive.")
    torch.set_num_threads(max(1, min(12, int(os.getenv("AGRIVISION_THREADS", "4")))))
    runtime, onnx_load = timed(lambda: Runtime(args.model))
    raw = args.leaf.read_bytes()
    image, decode_ms = timed(lambda: decode(raw))
    tensor, preprocess_ms = timed(lambda: preprocess(image, runtime.meta))
    logits, onnx_first = timed(lambda: runtime.logits(tensor))

    def load_torch():
        network = mobilenet_v3_small(num_classes=len(runtime.meta["labels"]))
        network.load_state_dict(torch.load(args.model / "model.pt", map_location="cpu", weights_only=True))
        return network.eval()
    model, torch_load = timed(load_torch)
    with torch.inference_mode():
        _, torch_first = timed(lambda: model(torch.from_numpy(tensor)))
        torch_median = median(timed(lambda: model(torch.from_numpy(tensor)))[1] for _ in range(args.count))
    onnx_median = median(timed(lambda: runtime.logits(tensor))[1] for _ in range(args.count))
    label = int(logits.argmax())
    changes = {}
    try:
        _, changes["grad_cam_first_ms"] = timed(lambda: runtime.explain(image, label))
        _, changes["grad_cam_warm_ms"] = timed(lambda: runtime.explain(image, label))
    except Exception as exc:
        changes["grad_cam_error"] = str(exc)
    process = psutil.Process()
    mem = process.memory_info()
    print(json.dumps(dict(changes, iterations=args.count, onnx_load_ms=onnx_load,
                          onnx_first_ms=onnx_first, onnx_median_ms=onnx_median,
                          pytorch_load_ms=torch_load, pytorch_first_ms=torch_first,
                          pytorch_median_ms=torch_median, decode_ms=decode_ms, preprocessing_ms=preprocess_ms,
                          onnx_size_bytes=(args.model/"model.onnx").stat().st_size,
                          working_set_mb=mem.rss/1024**2,
                          peak_working_set_mb=getattr(mem, "peak_wset", mem.rss)/1024**2), indent=2))

if __name__ == "__main__":
    main()

