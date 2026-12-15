"""Per-patch similarity to a word -> heatmap -> where is it (left/right/top/bottom)?"""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import numpy as np, torch
from PIL import Image
from glance.encoders import EmbeddingGemma2

img_path, queries = sys.argv[1], sys.argv[2:]
e = EmbeddingGemma2(); m = e.model
img = Image.open(img_path).convert("RGB")
feats = m.preprocess([img])
pos = feats["image_position_ids"][0].numpy()                      # [2520, 2] (x, y), padded with -1
ids = feats["input_ids"][0].numpy()
feats = {k: (v.to(e.device) if hasattr(v, "to") else v) for k, v in feats.items()}
with torch.no_grad():
    tok = m[0](dict(feats))["token_embeddings"][0].float().cpu().numpy()
valid = pos[:, 0] >= 0
gx, gy = pos[valid, 0].max() + 1, pos[valid, 1].max() + 1
H, W = int(gy) // 3, int(gx) // 3
is_img = ids == 258880                                             # image_token_id from config.json
print(f"patch grid {gx}x{gy} -> pooled {W}x{H} = {W*H}; image tokens {is_img.sum()} of {len(ids)}")
if is_img.sum() != W * H:
    print("WARNING: token count != grid; layout assumption may be wrong")
t = tok[is_img]; t = t / np.linalg.norm(t, axis=1, keepdims=True)
grid = t.reshape(H, W, -1) if is_img.sum() == W * H else None

qv = e.text([f"a photo of a {q}" for q in queries], None)
out = []
for q, v in zip(queries, qv):
    s = (t @ v).reshape(H, W)
    z = (s - s.mean()) / (s.std() + 1e-8)                          # relative to this image
    w = np.clip(z, 0, None); w = w / (w.sum() + 1e-8)
    cx = float((w.sum(0) * np.arange(W)).sum() / (W - 1)); cy = float((w.sum(1) * np.arange(H)).sum() / (H - 1))
    print(f"{q:16s} raw max {s.max():.3f} min {s.min():.3f} | centre x={cx:.2f} (0=left 1=right) y={cy:.2f} (0=top 1=bottom)")
    hm = Image.fromarray((255 * (s - s.min()) / (s.max() - s.min() + 1e-8)).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    red = Image.merge("RGB", (hm, Image.new("L", img.size, 0), Image.new("L", img.size, 0)))
    out.append(Image.blend(img, red, 0.5))
sheet = Image.new("RGB", (img.width * len(out), img.height))
for i, o in enumerate(out): sheet.paste(o, (i * img.width, 0))
sheet.save("results/heatmap.png"); print("saved results/heatmap.png  (panels left to right:", ", ".join(queries) + ")")
