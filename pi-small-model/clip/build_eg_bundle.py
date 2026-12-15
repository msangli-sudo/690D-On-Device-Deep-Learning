"""Everything the Pi needs to answer in EmbeddingGemma 2's space (like ask.py) with MobileCLIP + the KD head.

pi/bundle_eg.npz: ask.py's table vectors (EmbeddingGemma 2, exact), EmbeddingGemma 2 vectors for a yes/no
vocabulary ("a photo of a {word}"), the student's YESNO margin (fitted to reproduce ask.py's yes/no on val), and
per-type confidence thresholds (gap between the 1st and 2nd answer) from a risk-coverage curve on val.

    HF_HUB_OFFLINE=1 .venv-teacher/bin/python clip/build_eg_bundle.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from glance.encoders import EmbeddingGemma2

TARGET = float(sys.argv[sys.argv.index("--target") + 1]) if "--target" in sys.argv else 0.85  # agreement with ask.py wanted among the answers the Pi speaks itself
EXTRA = """apple banana orange lemon carrot broccoli tomato potato onion bread cake cookie pizza sandwich burger
hot dog donut egg cheese milk juice coffee tea water wine beer bottle cup mug glass plate bowl fork knife spoon
chopsticks pan pot kettle toaster microwave oven fridge refrigerator sink stove dishwasher blender table chair
couch sofa bed pillow blanket lamp clock vase plant flower tree book notebook pen pencil paper scissors stapler
tape glue ruler calculator laptop computer keyboard mouse monitor screen television tv remote control phone
smartphone tablet camera headphones speaker charger cable battery watch glasses sunglasses wallet keys bag
backpack suitcase umbrella hat cap shoe sneaker boot sock shirt t-shirt jacket coat dress skirt jeans trousers
scarf glove ring necklace bracelet toothbrush toothpaste soap towel shampoo mirror comb hairbrush toilet bathtub
shower door window curtain carpet rug shelf cabinet drawer box basket bin trash can bucket broom ladder hammer
screwdriver wrench drill saw nail screw knife candle fan heater radiator air conditioner light bulb switch
socket person man woman child baby boy girl dog cat bird fish horse cow sheep pig chicken duck rabbit mouse
teddy bear toy ball doll kite skateboard bicycle bike car bus truck motorcycle train boat airplane traffic
light stop sign bench fire hydrant parking meter frisbee skis snowboard surfboard tennis racket baseball bat
guitar piano violin drum painting picture poster photo frame map newspaper magazine letter envelope card
ticket money coin credit card medicine pill bandage mask helmet wheelchair cane stairs elevator escalator
road street sidewalk building house wall floor ceiling roof fence gate garden grass sky cloud sun moon snow
rain water river lake sea beach mountain hill rock sand tree leaf""".split()
TWO = ["hot dog", "remote control", "trash can", "credit card", "teddy bear", "traffic light", "stop sign",
       "fire hydrant", "parking meter", "tennis racket", "baseball bat", "light bulb", "air conditioner"]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def teacher(split):
    fs = sorted(f for f in (ROOT / "distill/cache/teacher" / split).glob("shard_*.npz") if ".tmp" not in f.name)
    return unit(np.concatenate([np.load(f)["full"].astype(np.float32) for f in fs]))


def student(split, n):
    h = np.load(ROOT / "pi/eg_head.npz")
    x = np.load(ROOT / f"distill/cache/features/mclip_crop_{split}.npz")["emb"][:n].astype(np.float32)
    z = (x - h["mu"]) / h["sd"]
    a = z @ h["w1"] + h["b1"]
    a = 0.5 * a * (1 + np.tanh(0.7978845608 * (a + 0.044715 * a ** 3)))  # gelu (tanh form, as on the Pi)
    return unit(a @ h["w2"] + h["b2"])


names = {k: (ROOT / f"distill/tables/{k}.txt").read_text().splitlines() for k in ["objects", "colors", "scenes"]}
tabs = {k: np.load(ROOT / f"distill/tables/{k}.npy") for k in names}
words = list(dict.fromkeys(TWO + [w for w in EXTRA if w not in {t.split()[0] for t in TWO} or True]
                           + names["objects"] + (ROOT / "distill/tables/caltech101.txt").read_text().splitlines()))
enc = EmbeddingGemma2()
vocab = enc.text([f"a photo of a {w}" for w in words], None).astype(np.float32)  # exactly ask.py's YESNO prompt
print(f"yes/no vocabulary: {len(words)} words", flush=True)

tv = teacher("val")
sv = student("val", len(tv))
# check the numpy head reproduces Keras' val agreement
print("val agreement:", {k: round(float(((sv @ E.T).argmax(1) == (tv @ E.T).argmax(1)).mean()), 3) for k, E in tabs.items()})

# YESNO margin: reproduce ask.py's decisions (teacher, delta 0.02) on val, asking about its top 5 + 5 random objects
rng = np.random.default_rng(1)
O = tabs["objects"]
top = np.argsort(-(tv @ O.T), 1)[:, :5]
pairs = np.array([(i, j) for i in range(len(tv)) for j in list(top[i]) + list(rng.integers(0, len(O), 5))])


def yes(v, d):
    s = v @ O.T
    return s[pairs[:, 0], pairs[:, 1]] >= s.max(1)[pairs[:, 0]] - d


want = yes(tv, 0.02)


def yes_margin(v, d):
    s = v @ O.T
    return s[pairs[:, 0], pairs[:, 1]] - (s.max(1)[pairs[:, 0]] - d)

grid = np.round(np.arange(0.0, 0.06, 0.0025), 4)
acc = [float((yes(sv, d) == want).mean()) for d in grid]
delta = float(grid[int(np.argmax(acc))])
print(f"student YESNO delta {delta}: agrees with ask.py's yes/no on {max(acc):.3f} of val questions "
      f"(ask.py says yes on {want.mean():.2f})")

# yes/no clarity: |distance from the yes/no line| must be >= tau_yesno, else the big model answers
m = yes_margin(sv, delta)
okyn = (m >= 0) == want
order = np.argsort(-np.abs(m))
cum = np.cumsum(okyn[order]) / np.arange(1, len(m) + 1)
good = np.where(cum >= max(TARGET, 0.9))[0]
i = int(good.max()) if len(good) else 0
tau_yn = float(np.abs(m)[order][i])
print(f"yesno: tau {tau_yn:.4f} -> Pi answers {100*(i+1)/len(m):.0f}% itself with {100*cum[i]:.0f}% same as ask.py")
# confidence thresholds: gap between the student's 1st and 2nd answer; pick the smallest gap whose answered
# set agrees with ask.py >= TARGET. Report coverage.
taus, curves = {}, {}
for k, E in tabs.items():
    s = sv @ E.T
    srt = -np.sort(-s, 1)
    gap = srt[:, 0] - srt[:, 1]
    ok = s.argmax(1) == (tv @ E.T).argmax(1)
    order = np.argsort(-gap)
    cum = np.cumsum(ok[order]) / np.arange(1, len(ok) + 1)
    cov = np.arange(1, len(ok) + 1) / len(ok)
    good = np.where(cum >= TARGET)[0]
    i = int(good.max()) if len(good) else 0
    taus[k] = float(gap[order][i])
    curves[k] = {"coverage": float(cov[i]), "agreement_answered": float(cum[i]), "all": float(ok.mean())}
    print(f"{k}: tau {taus[k]:.4f} -> Pi answers {100*cov[i]:.0f}% itself with {100*cum[i]:.0f}% same as ask.py "
          f"(all photos {100*ok.mean():.0f}%)")
np.savez(ROOT / "pi/bundle_eg.npz", objects=tabs["objects"], colors=tabs["colors"], scenes=tabs["scenes"],
         objects_names=np.array(names["objects"]), colors_names=np.array(names["colors"]),
         scenes_names=np.array(names["scenes"]), vocab=vocab, vocab_words=np.array(words),
         yesno_delta=np.float32(delta), tau_objects=np.float32(taus["objects"]),
         tau_colors=np.float32(taus["colors"]), tau_scenes=np.float32(taus["scenes"]), tau_yesno=np.float32(tau_yn))
(ROOT / "results/eg_bundle_val.json").write_text(json.dumps({"delta": delta, "yesno_agree": max(acc), "taus": taus,
                                                              "curves": curves, "target": TARGET}, indent=1))
print("saved pi/bundle_eg.npz")
