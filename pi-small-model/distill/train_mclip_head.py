"""Train the final MobileCLIP -> EmbeddingGemma 2 mapping (KD) and save it as plain numpy for the Pi.

Input: MobileCLIP2-S0's own 512-d unit image embedding (what pi/image_fp32.onnx already outputs, centre crop).
Head: standardise -> Dense 1024 GELU -> Dense 768 (dropout 0.2 in training). Loss as train.py: cos + KL over
ask.py's objects / colours / scenes tables (EmbeddingGemma 2 text vectors). Keeps the best val epoch.

    .venv-student/bin/python distill/train_mclip_head.py
"""
import json, sys, time
from pathlib import Path
import numpy as np, keras
from keras import layers
sys.path.insert(0, str(Path(__file__).parent))
from train import ROOT, TABLE_NAMES, agreement, load_tables, load_teacher, make_loss
from probe_features import saved_features

keras.utils.set_random_seed(0)
SPEC, HID, EPOCHS = "mclip_crop:emb", 1024, 40
yt, _ = load_teacher("train", 768)
yv, yv768 = load_teacher("val", 768)
zt, zv = saved_features(SPEC, "train", len(yt)), saved_features(SPEC, "val", len(yv))
mu, sd = zt.mean(0), zt.std(0) + 1e-6
tables = load_tables(768)
inp = layers.Input((zt.shape[1],))
h = layers.Dense(HID, activation="gelu", name="h1")(layers.Dropout(0.2)(inp))
out = layers.Dense(768, name="out")(layers.Dropout(0.2)(h))
m = keras.Model(inp, out)
m.compile(keras.optimizers.AdamW(1e-3, weight_decay=1e-4), loss=make_loss(tables, 50.0, [1, 1, 1], 0.0))
best, t0 = None, time.time()
for ep in range(EPOCHS):
    m.fit((zt - mu) / sd, yt, batch_size=128, epochs=1, verbose=0, shuffle=True)
    r = agreement(m.predict((zv - mu) / sd, verbose=0), yv768, tables, tables)
    r["mean"] = float(np.mean([r[f"{k}_top1"] for k in TABLE_NAMES]))
    if best is None or r["mean"] > best["mean"]:
        best = {**r, "epoch": ep + 1}
        w = {"mu": mu, "sd": sd, "w1": m.get_layer("h1").kernel.numpy(), "b1": m.get_layer("h1").bias.numpy(),
             "w2": m.get_layer("out").kernel.numpy(), "b2": m.get_layer("out").bias.numpy()}
np.savez(ROOT / "pi/eg_head.npz", **{k: v.astype(np.float32) for k, v in w.items()})
meta = {"features": SPEC, "hidden": HID, "train_photos": len(yt), "val_photos": len(yv), "seed": 0, "tau": 50,
        "best": best, "minutes": round((time.time() - t0) / 60, 1)}
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "models/mclip_eg_head_meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta))
