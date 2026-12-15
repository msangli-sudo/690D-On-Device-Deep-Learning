"""Find an 8-bit setting for MobileCLIP2-S0's image model that keeps its output. Measured on 50 COCO val
frames (not used for calibration): mean cosine to fp32, and how often the top object answer stays the same.

    .venv-clip/bin/python clip/quant_sweep.py
"""
import json, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (quantize_static, CalibrationDataReader, QuantType, QuantFormat,
                                      CalibrationMethod)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models/clip"
paths = (ROOT / "distill/cache/teacher/val/paths.txt").read_text().split("\n")
load = lambda p: np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR))[None]
calib, test = paths[:200], [load(p) for p in paths[500:550]]
text = ort.InferenceSession(str(M / "text_fp32.onnx"), providers=["CPUExecutionProvider"])
import open_clip
tok = open_clip.get_tokenizer("MobileCLIP2-S0")
objs = [l.strip() for l in (ROOT / "tables/objects.txt").read_text().splitlines() if l.strip()]
E = np.concatenate([text.run(None, {"ids": tok([f"a photo of a {o}"]).numpy()})[0] for o in objs])


def run(f):
    s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"rgb": x})[0] for x in test])


ref = run(M / "image_fp32.onnx")


class Calib(CalibrationDataReader):
    def __init__(self, n):
        self.it = iter(load(p) for p in calib[:n])
    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"rgb": x}


if __name__ == "__main__":
  quant_pre_process(str(M / "image_fp32.onnx"), str(M / "image_pre.onnx"))
  configs = {
      "all ops, MinMax": dict(),
      "Conv+MatMul+Gemm only, MinMax": dict(op_types_to_quantize=["Conv", "MatMul", "Gemm"]),
      "Conv only, MinMax": dict(op_types_to_quantize=["Conv"]),
      "Conv only, Percentile 99.99": dict(op_types_to_quantize=["Conv"], calibrate_method=CalibrationMethod.Percentile,
                                           extra_options={"CalibPercentile": 99.99}),
      "Conv+MatMul+Gemm, Percentile 99.99": dict(op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                                                  calibrate_method=CalibrationMethod.Percentile,
                                                  extra_options={"CalibPercentile": 99.99}),
  }
  rows = []
  for name, kw in configs.items():
      f = M / f"image_int8_{len(rows)}.onnx"
      t = time.time()
      quantize_static(str(M / "image_pre.onnx"), str(f), Calib(100), quant_format=QuantFormat.QDQ, per_channel=True,
                      activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, **kw)
      out = run(f)
      cos = float((out * ref).sum(1).mean())
      same = float(((out @ E.T).argmax(1) == (ref @ E.T).argmax(1)).mean())
      rows.append({"config": name, "file": f.name, "MB": round(f.stat().st_size / 1e6, 1), "cos": round(cos, 4), "same_object": same})
      print(json.dumps(rows[-1]), f"({time.time()-t:.0f}s)", flush=True)
  (ROOT / "results/clip_quant_sweep.json").write_text(json.dumps(rows, indent=1))
