"""Fast experiments with a FROZEN backbone: compute its pooled features once, then train only the head.

Same loss and the same "matches ask.py" metric as train.py, but heads train in seconds, so backbone size /
resolution / head type can be compared quickly. The winner is then trained properly with train.py.

    .venv-student/bin/python distill/probe_features.py --alpha 1.0 --res 224 --limit 5120
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import keras
from keras import layers

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from train import ROOT, TABLE_NAMES, agreement, load_pixels, load_tables, load_teacher, make_loss

FEAT = ROOT / "distill/cache/features"


def backbone(alpha, res):
    inp = layers.Input((res, res, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inp)
    base = keras.applications.MobileNetV2(input_shape=(res, res, 3), alpha=alpha, include_top=False,
                                          weights="imagenet")
    return keras.Model(inp, layers.GlobalAveragePooling2D()(base(x, training=False)))


def saved_features(spec, split, n):
    """spec 'mclip_crop:pre' -> distill/cache/features/mclip_crop_{split}.npz['pre'][:n] (float32)."""
    name, key = spec.split(":")
    return np.load(FEAT / f"{name}_{split}.npz")[key][:n].astype(np.float32)


def features(alpha, res, split, n):
    FEAT.mkdir(parents=True, exist_ok=True)
    f = FEAT / f"mnv2_a{alpha}_r{res}_{split}.npy"
    if f.exists():
        z = np.load(f)
        if len(z) >= n:
            return z[:n]
    t = time.time()
    m = backbone(alpha, res)
    x = load_pixels(split, res, n)
    z = np.concatenate([m.predict(np.asarray(x[i:i + 512], np.float32), verbose=0) for i in range(0, n, 512)])
    np.save(f, z)
    print(f"  features {f.name}: {z.shape} in {time.time() - t:.0f}s", flush=True)
    return z


def colour_features(x):
    """Cheap colour summary of each uint8 frame: 4x4x4 RGB histogram (64) + mean RGB of each 3x3 cell (27)."""
    x = np.asarray(x)
    q = (x // 64).astype(np.int32)
    code = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    n = x.shape[1] * x.shape[2]
    hist = np.stack([np.bincount(c.ravel(), minlength=64) / n for c in code])
    h, w = x.shape[1] // 3, x.shape[2] // 3
    cells = np.stack([x[:, r * h:(r + 1) * h, c * w:(c + 1) * w].mean((1, 2)) / 255.0
                      for r in range(3) for c in range(3)], 1).reshape(len(x), -1)
    return np.concatenate([np.sqrt(hist), cells], 1).astype(np.float32)


def head(in_dim, dim, hidden, dropout):
    inp = layers.Input((in_dim,))
    x = layers.Dropout(dropout)(inp)
    if hidden:
        x = layers.Dense(hidden, activation="gelu")(x)
        x = layers.Dropout(dropout)(x)
    return keras.Model(inp, layers.Dense(dim)(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--limit", type=int, default=5120)
    ap.add_argument("--hidden", type=int, nargs="+", default=[0, 1024])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lam-score", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=50.0)
    ap.add_argument("--feat", default=None, help="use saved features instead of MobileNetV2, e.g. mclip_crop:pre")
    ap.add_argument("--colour", action="store_true", help="append the cheap colour summary to the features")
    a = ap.parse_args()
    keras.utils.set_random_seed(0)

    yt, _ = load_teacher("train", a.dim)
    yt = yt[:a.limit]
    yv, yv768 = load_teacher("val", a.dim)
    if a.feat:
        zt, zv = saved_features(a.feat, "train", len(yt)), saved_features(a.feat, "val", len(yv))
        mu, sd = zt.mean(0), zt.std(0) + 1e-6  # standardise (saved with the head for the Pi)
        zt, zv = (zt - mu) / sd, (zv - mu) / sd
    else:
        zt = features(a.alpha, a.res, "train", len(yt))
        zv = features(a.alpha, a.res, "val", len(yv))
    if a.colour:
        ct = np.concatenate([colour_features(load_pixels("train", a.res, len(yt))[i:i + 2048]) for i in range(0, len(yt), 2048)])
        cv = colour_features(load_pixels("val", a.res, len(yv)))
        sc = zt.std() / ct.std()  # put both on a similar scale
        zt, zv = np.concatenate([zt, ct * sc], 1), np.concatenate([zv, cv * sc], 1)
    tables_d, tables768 = load_tables(a.dim), load_tables(768)
    for h in a.hidden:
        m = head(zt.shape[1], a.dim, h, a.dropout)
        m.compile(keras.optimizers.AdamW(1e-3, weight_decay=1e-4),
                  loss=make_loss(tables_d, a.tau, [1, 1, 1], a.lam_score))
        best, best_ep = None, 0
        for ep in range(a.epochs):
            m.fit(zt, yt, batch_size=128, epochs=1, verbose=0, shuffle=True)
            r = agreement(m.predict(zv, verbose=0), yv768, tables768, tables_d)
            r["mean_top1"] = float(np.mean([r[f"{k}_top1"] for k in TABLE_NAMES]))
            if best is None or r["mean_top1"] > best["mean_top1"]:
                best, best_ep = r, ep + 1
        print(f"{a.feat or ''}{'colour+ ' if a.colour else ''} alpha {a.alpha} res {a.res} D {a.dim} hidden {h or 'none'} ({len(yt)} photos, best epoch {best_ep}): "
              f"objects {best['objects_top1']:.3f} (top3 {best['objects_top3']:.3f}) "
              f"colours {best['colors_top1']:.3f} (top3 {best['colors_top3']:.3f}) "
              f"scenes {best['scenes_top1']:.3f} (top3 {best['scenes_top3']:.3f})", flush=True)
        log = ROOT / "results/probe_runs.jsonl"
        with open(log, "a") as f:
            f.write(json.dumps({**vars(a), "hidden_used": h, "best_epoch": best_ep, **best}) + "\n")


if __name__ == "__main__":
    main()
