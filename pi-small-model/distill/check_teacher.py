"""Load EmbeddingGemma 2 exactly as ask.py does, check image input + table vectors match ask.py's."""
import sys, time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from glance.encoders import EmbeddingGemma2

t = time.time()
enc = EmbeddingGemma2(dim=768)
print(f"loaded on {enc.device} in {time.time()-t:.1f}s")
imgs = [Image.open(p) for p in sorted((ROOT / "data/samples").glob("*.jpg"))]
v = enc.images(imgs)
print("image style:", enc._image_style, "shape", v.shape, "norms", np.linalg.norm(v, axis=1))
objs = [l.strip() for l in (ROOT / "tables/objects.txt").read_text().splitlines() if l.strip()]
E = enc.text([f"a photo of a {o}" for o in objs], None)
s = v @ E.T
for p, row in zip(sorted((ROOT / "data/samples").glob("*.jpg")), s):
    top = np.argsort(-row)[:3]
    print(p.name, [(objs[i], round(float(row[i]), 3)) for i in top])
print("sim stats: mean %.3f std %.3f max %.3f" % (s.mean(), s.std(), s.max()))
st = enc.model
print(st)
