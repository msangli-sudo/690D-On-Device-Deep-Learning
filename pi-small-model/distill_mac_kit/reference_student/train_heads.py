"""Stage A: distil the teacher into small heads on top of a frozen MobileNetV2 (features from features.py).

  global head : GAP features (C)            -> MLP -> 768-d image embedding (whole frame)
  region head : cell features (C) + GAP (C) -> MLP -> 768-d embedding for each of the 3x3 cells

Losses as in distill.py: cosine to the teacher + KL over the 687-word vocabulary (global), cosine to
the teacher's embedding of the matching crop (regions). Then everything is assembled into one model
(backbone + heads) and exported to int8 TFLite in export.py.

    python train_heads.py --feats feats/a1.0_r224 --cache cache --out models/a1.0_r224
"""
import argparse
import glob
import json
import pathlib
import time

import numpy as np

import keras
from keras import layers, ops

from distill import make_losses, DIM


def teacher_targets(dirs):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/shard_*.npz")):
            z = np.load(f, allow_pickle=False)
            for i, p in enumerate(z["paths"]):
                out[str(p)] = (z["full"][i], z["cells"][i] if "cells" in z.files else None)
    return out


def mlp(c_in, name, hidden=1024):
    inp = layers.Input((c_in,))
    x = layers.Dense(hidden, activation="gelu")(inp)
    x = layers.Dropout(0.2)(x)
    return keras.Model(inp, layers.Dense(DIM)(x), name=name)


def fit(model, loss, x, y, epochs, batch, lr):
    n = len(x)
    order = np.random.default_rng(0).permutation(n)
    va, tr = order[: n // 20], order[n // 20:]
    steps = int(np.ceil(len(tr) / batch)) * epochs
    sched = keras.optimizers.schedules.CosineDecay(lr, steps)
    model.compile(optimizer=keras.optimizers.AdamW(sched, weight_decay=1e-4), loss=loss)
    h = model.fit(x[tr], y[tr], validation_data=(x[va], y[va]), epochs=epochs, batch_size=batch, verbose=0)
    return {k: round(float(v[-1]), 4) for k, v in h.history.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--vocab", default="vocab/objects_emb.npy")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tgt = teacher_targets([f"{a.cache}/train_full", f"{a.cache}/train_crops"])
    gx, gy, rx, ry = [], [], [], []
    for name in ("train_full", "train_crops"):
        f = pathlib.Path(a.feats) / f"{name}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        for i, p in enumerate(z["paths"]):
            t = tgt.get(str(p))
            if t is None:
                continue
            gx.append(z["gap"][i])
            gy.append(t[0])
            if t[1] is not None:
                ctx = np.broadcast_to(z["gap"][i], z["cells"][i].shape)
                rx.append(np.concatenate([z["cells"][i], ctx], -1))
                ry.append(t[1])
    gx, gy = np.array(gx, np.float32), np.array(gy, np.float32)
    print(f"global: {len(gx)} photos; regions: {len(rx)} photos x 9 cells", flush=True)

    gl, _ = make_losses(np.load(a.vocab))
    ghead = mlp(gx.shape[1], "global_head")
    meta = {"photos": len(gx), "global": fit(ghead, gl, gx, gy, a.epochs, 256, 1e-3)}
    ghead.save(out / "global_head.keras")

    if rx:
        rx = np.array(rx, np.float32).reshape(-1, gx.shape[1] * 2)
        ry = np.array(ry, np.float32).reshape(-1, DIM)

        def cos_loss(t, s):
            t = t / (ops.norm(t, axis=-1, keepdims=True) + 1e-6)
            return 1 - ops.sum(t * s / (ops.norm(s, axis=-1, keepdims=True) + 1e-6), -1)

        rhead = mlp(rx.shape[1], "region_head")
        meta["region"] = fit(rhead, cos_loss, rx, ry, max(10, a.epochs // 3), 256, 1e-3)
        meta["region_photos"] = len(rx) // 9
        rhead.save(out / "region_head.keras")
    meta["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "heads_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
