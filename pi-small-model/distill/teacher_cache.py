"""Run the EmbeddingGemma 2 teacher once over the COCO photos and save its full-frame image vectors.

Order: test, val, then train (so evaluation data is ready first). Shards of 256 photos; an existing shard
file is skipped, so the run can be stopped and resumed. Vectors are 768-d float16, exactly what
glance.encoders.EmbeddingGemma2.images() returns (unit length), i.e. what ask.py compares with the tables.

    cd distill && HF_HUB_OFFLINE=1 caffeinate -i ../.venv-teacher/bin/python teacher_cache.py
"""
import argparse, json, sys, threading, queue, time
import numpy as np
from PIL import Image
from common import ROOT, CACHE, coco_split
sys.path.insert(0, str(ROOT))
from glance.encoders import EmbeddingGemma2

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="test,val,train")
ap.add_argument("--shard", type=int, default=256)
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

split = coco_split()
jobs = []
for s in a.splits.split(","):
    out = CACHE / "teacher" / s
    out.mkdir(parents=True, exist_ok=True)
    (out / "paths.txt").write_text("\n".join(split[s]))
    for k in range(0, len(split[s]), a.shard):
        f = out / f"shard_{k // a.shard:04d}.npz"
        if not f.exists():
            jobs.append((f, split[s][k:k + a.shard]))
total = sum(len(p) for _, p in jobs)
print(f"{len(jobs)} shards / {total} photos to do", flush=True)
(CACHE / "teacher/meta.json").write_text(json.dumps({"model": "google/embeddinggemma-2", "dtype": "float32",
    "device": "mps", "seed": 0, "shard": a.shard, "batch": a.batch, "input": "original photo, RGB, no resize"}))

q = queue.Queue(maxsize=2)  # decode the next shard's JPEGs while the GPU works


def loader():
    for f, paths in jobs:
        q.put((f, paths, [Image.open(p).convert("RGB") for p in paths]))
    q.put(None)


threading.Thread(target=loader, daemon=True).start()
enc = EmbeddingGemma2(dim=768)
t0, done = time.time(), 0
while (item := q.get()) is not None:
    f, paths, imgs = item
    v = np.concatenate([enc.images(imgs[i:i + a.batch]) for i in range(0, len(imgs), a.batch)])
    np.savez(f.with_suffix(".tmp.npz"), paths=np.array(paths), full=v.astype(np.float16))
    f.with_suffix(".tmp.npz").rename(f)  # only complete shards get the real name
    done += len(paths)
    el = time.time() - t0
    print(f"{f.parent.name}/{f.name}: {done}/{total}  {done / el:.2f} img/s  "
          f"eta {(total - done) / (done / el) / 3600:.1f} h", flush=True)
print(f"finished {done} photos in {(time.time() - t0) / 3600:.2f} h")
