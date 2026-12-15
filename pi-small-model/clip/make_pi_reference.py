"""pi/reference.npz: 5 real frames (uint8 256x256x3) + 3 token rows, with the Mac's fp32 outputs."""
from pathlib import Path
import numpy as np, onnxruntime as ort, open_clip
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
paths = (ROOT / "distill/cache/teacher/test/paths.txt").read_text().split("\n")[:5]
frames = np.stack([np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR)) for p in paths])
ids = open_clip.get_tokenizer("MobileCLIP2-S0")(["a photo of a mug", "a photo of a kitchen", "a photo of a red object"]).numpy()
si = ort.InferenceSession(str(ROOT / "models/clip/image_fp32.onnx"), providers=["CPUExecutionProvider"])
st = ort.InferenceSession(str(ROOT / "models/clip/text_fp32.onnx"), providers=["CPUExecutionProvider"])
iv = np.concatenate([si.run(None, {"rgb": f[None]})[0] for f in frames])
tv = np.concatenate([st.run(None, {"ids": i[None]})[0] for i in ids])
np.savez_compressed(ROOT / "pi/reference.npz", frames=frames, ids=ids, image_vecs=iv, text_vecs=tv)
print("saved", (ROOT / "pi/reference.npz").stat().st_size // 1024, "KB")
