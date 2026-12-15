"""Stage A of the student: a FROZEN ImageNet MobileNetV2 backbone, its features cached once per photo.

Full end-to-end distillation (distill.py) needs a GPU (about 9 s per batch of 32 on this 4-core CPU).
Stage A trains only the small heads that map MobileNetV2 features into the teacher's image-text space,
which takes minutes on a CPU. Per photo it saves:
  gap   (C,)     global-average-pooled feature map      -> global head
  cells (9, C)   feature map averaged into a 3x3 grid   -> region head

    python features.py --list train_full.txt --alpha 1.0 --res 224 --out feats/a1.0_r224/train_full.npz
"""
import argparse
import pathlib
import time

import numpy as np
from PIL import Image

import keras

from distill import region_pool_matrix


def backbone(alpha, res):
    base = keras.applications.MobileNetV2(input_shape=(res, res, 3), alpha=alpha, include_top=False,
                                          weights="imagenet")
    inp = keras.layers.Input((res, res, 3))
    return keras.Model(inp, base(keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    paths = [p for p in pathlib.Path(a.list).read_text().split("\n") if p]
    net = backbone(a.alpha, a.res)
    h, w, c = net.output.shape[1:]
    pool = region_pool_matrix(h, w)  # (9, h*w)
    gap, cells = np.zeros((len(paths), c), np.float16), np.zeros((len(paths), 9, c), np.float16)
    t0 = time.time()
    for s in range(0, len(paths), a.batch):
        x = np.stack([np.asarray(Image.open(p).convert("RGB").resize((a.res, a.res), Image.BILINEAR))
                      for p in paths[s: s + a.batch]]).astype(np.float32)
        f = net.predict(x, verbose=0).reshape(len(x), h * w, c)
        gap[s: s + len(x)] = f.mean(1)
        cells[s: s + len(x)] = np.einsum("kp,bpc->bkc", pool, f)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, paths=np.array(paths), gap=gap, cells=cells)
    print(f"{a.out}: {len(paths)} photos, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
