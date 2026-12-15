"""Export MobileCLIP2-S0 (re-parameterised) to ONNX for the Pi: image model (uint8 256x256x3 in, unit 512-d
out) and text model (token ids in, unit 512-d out). Then 8-bit versions:
  * image: static int8 (QDQ) calibrated on COCO val frames
  * text : dynamic int8 weights
Untrained, straight from Apple's weights: this is for checking size and Pi speed.

    .venv-clip/bin/python clip/export_onnx.py
"""
import time
from pathlib import Path
import numpy as np
import torch, open_clip
from timm.utils.model import reparameterize_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models/clip"
OUT.mkdir(parents=True, exist_ok=True)
model, _, _ = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b")
model = reparameterize_model(model.eval())
tok = open_clip.get_tokenizer("MobileCLIP2-S0")


class Image(torch.nn.Module):
    """uint8 HWC frame (already squashed to 256x256 RGB) -> unit vector. Pre-processing lives in the graph."""
    def __init__(self, v):
        super().__init__(); self.v = v
    def forward(self, x):  # (1, 256, 256, 3) uint8
        x = x.permute(0, 3, 1, 2).float() / 255.0  # MobileCLIP2-S0: mean 0, std 1
        e = self.v(x)
        return e / e.norm(dim=-1, keepdim=True)


class Text(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, ids):
        e = self.m.encode_text(ids)
        return e / e.norm(dim=-1, keepdim=True)


img = Image(model.visual).eval()
txt = Text(model).eval()
x = torch.zeros(1, 256, 256, 3, dtype=torch.uint8)
ids = tok(["a photo of a mug"])
torch.onnx.export(img, (x,), OUT / "image_fp32.onnx", input_names=["rgb"], output_names=["vec"], opset_version=17, dynamo=False)
torch.onnx.export(txt, (ids,), OUT / "text_fp32.onnx", input_names=["ids"], output_names=["vec"], opset_version=17, dynamo=False)

from onnxruntime.quantization import quantize_dynamic, quantize_static, CalibrationDataReader, QuantType, QuantFormat
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image as PIL

val = (ROOT / "distill/cache/teacher/val/paths.txt").read_text().split("\n")[:200]


class Calib(CalibrationDataReader):
    def __init__(self):
        self.it = iter(np.asarray(PIL.open(p).convert("RGB").resize((256, 256), PIL.BILINEAR))[None] for p in val)
    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"rgb": x}


quant_pre_process(str(OUT / "image_fp32.onnx"), str(OUT / "image_pre.onnx"))
quantize_static(str(OUT / "image_pre.onnx"), str(OUT / "image_int8.onnx"), Calib(), quant_format=QuantFormat.QDQ,
                per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
quantize_dynamic(str(OUT / "text_fp32.onnx"), str(OUT / "text_int8.onnx"), weight_type=QuantType.QInt8)
(OUT / "image_pre.onnx").unlink()

# correctness + Mac timing
import onnxruntime as ort
with torch.no_grad():
    ref_i = img(x := torch.from_numpy(np.asarray(PIL.open(val[0]).convert("RGB").resize((256, 256), PIL.BILINEAR))[None].copy())).numpy()
    ref_t = txt(ids).numpy()
for name, feed, ref in [("image", {"rgb": x.numpy()}, ref_i), ("text", {"ids": ids.numpy()}, ref_t)]:
    for prec in ["fp32", "int8"]:
        f = OUT / f"{name}_{prec}.onnx"
        for th in [1, 4]:
            so = ort.SessionOptions(); so.intra_op_num_threads = th
            s = ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"])
            out = s.run(None, feed)[0]
            for _ in range(3): s.run(None, feed)
            t = time.time(); n = 20
            for _ in range(n): s.run(None, feed)
            ms = (time.time() - t) / n * 1000
            print(f"{name} {prec}: {f.stat().st_size/1e6:.1f} MB, cos to PyTorch {float((out*ref).sum()):.4f}, "
                  f"Mac {th} thread(s) {ms:.1f} ms")
