"""Per-layer error of int8 vs fp32 (onnxruntime qdq_loss_debug): which tensors break under 8-bit?"""
from pathlib import Path
import numpy as np
from onnxruntime.quantization.qdq_loss_debug import (modify_model_output_intermediate_tensors, collect_activations,
                                                     create_activation_matching, compute_activation_error)
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models/clip"
paths = (ROOT / "distill/cache/teacher/val/paths.txt").read_text().split("\n")[500:510]
load = lambda p: np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR))[None]
class R(CalibrationDataReader):
    def __init__(self): self.it = iter(load(p) for p in paths)
    def get_next(self):
        x = next(self.it, None); return None if x is None else {"rgb": x}
modify_model_output_intermediate_tensors(str(M / "image_pre.onnx"), str(M / "dbg_fp32.onnx"))
modify_model_output_intermediate_tensors(str(M / "image_int8_1.onnx"), str(M / "dbg_int8.onnx"))
a = collect_activations(str(M / "dbg_fp32.onnx"), R())
b = collect_activations(str(M / "dbg_int8.onnx"), R())
err = compute_activation_error(create_activation_matching(b, a))
rows = []
for name, e in err.items():
    if "xmodel_err" in e:
        f = np.concatenate([x.ravel() for x in a[name]]) if name in a else None
        rows.append((float(e["xmodel_err"]), float(e.get("qdq_err", np.nan)), name, float(np.abs(f).max()) if f is not None else 0))
# SQNR in dB: lower = worse. Print in graph order the first places where error collapses.
print("first 15 tensors in graph order with SQNR (dB) [xmodel = error accumulated so far, qdq = this layer alone]")
for x, q, n, mx in rows[:15]:
    print(f"  {x:7.1f} {q:7.1f}  max|act| {mx:9.1f}  {n}")
print("worst 12 by this-layer-alone error:")
for x, q, n, mx in sorted(rows, key=lambda r: r[1])[:12]:
    print(f"  {x:7.1f} {q:7.1f}  max|act| {mx:9.1f}  {n}")
for f in ["dbg_fp32.onnx", "dbg_int8.onnx"]:
    (M / f).unlink()
