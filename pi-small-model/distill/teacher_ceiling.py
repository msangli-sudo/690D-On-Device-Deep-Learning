"""How much does the TEACHER itself change its answers when it only sees a tiny 96/128 px square frame?
That is the best a student at that size can hope for (it gets no more pixels than this).

    HF_HUB_OFFLINE=1 .venv-teacher/bin/python distill/teacher_ceiling.py --n 300
"""
import argparse, json, sys, time
import numpy as np
from PIL import Image
from common import ROOT, coco_split, load_tables
sys.path.insert(0, str(ROOT))
from glance.encoders import EmbeddingGemma2

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

paths = coco_split()["test"][: a.n]
tables = load_tables()
enc = EmbeddingGemma2(dim=768)


def embed(imgs):
    return np.concatenate([enc.images(imgs[i:i + a.batch]) for i in range(0, len(imgs), a.batch)])


orig = [Image.open(p).convert("RGB") for p in paths]
views = {"original": orig,
         "square_224": [i.resize((224, 224), Image.BILINEAR) for i in orig],
         "square_128": [i.resize((128, 128), Image.BILINEAR) for i in orig],
         "square_96": [i.resize((96, 96), Image.BILINEAR) for i in orig]}
vecs = {}
for k, imgs in views.items():
    t = time.time()
    vecs[k] = embed(imgs)
    print(f"{k}: {len(imgs) / (time.time() - t):.1f} img/s", flush=True)

ref = vecs["original"]
rows = []
for k in views:
    v = vecs[k]
    r = {"view": k, "cos_to_original": float((v * ref).sum(1).mean())}
    for name, (E, _) in tables.items():
        s, s0 = v @ E.T, ref @ E.T
        t0 = s0.argmax(1)
        r[f"{name}_top1"] = float((s.argmax(1) == t0).mean())
        r[f"{name}_in_top3"] = float((np.argsort(-s, 1)[:, :3] == t0[:, None]).any(1).mean())
    rows.append(r)
    print(json.dumps({x: round(y, 3) if isinstance(y, float) else y for x, y in r.items()}), flush=True)
# how close are teacher's own top-1 and top-2? (tells us how fragile answers are)
s0 = ref @ tables["objects"][0].T
srt = -np.sort(-s0, 1)
print("objects: median gap top1-top2 = %.4f, share with gap < 0.005 = %.2f" %
      (np.median(srt[:, 0] - srt[:, 1]), ((srt[:, 0] - srt[:, 1]) < 0.005).mean()))
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/teacher_ceiling.json").write_text(json.dumps(rows, indent=1))
