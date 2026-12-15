"""Text side of the small model: embed a word list ONCE with the teacher's text tower (offline).

The phone never runs a text encoder. It ships this table (687 words x 768, int8 = 0.5 MB) and compares
the student's image embedding against every row. Adding a word = re-running this script, no retraining.

    python vocab.py vocab/objects.txt vocab/objects_emb.npy --ckpt ... --spm ...
"""
import argparse
import pathlib

import numpy as np

from siglip_teacher import SigLIP

TEMPLATES = ["a photo of a {}.", "a photo of the {}."]


def embed_words(teacher, words):
    """Prompt ensemble: average the templates, then renormalise."""
    z = sum(teacher.embed_texts([t.format(w) for w in words]) for t in TEMPLATES)
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("words")
    ap.add_argument("out")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spm", required=True)
    a = ap.parse_args()
    words = [w for w in pathlib.Path(a.words).read_text().split("\n") if w]
    np.save(a.out, embed_words(SigLIP(a.ckpt, a.spm), words).astype(np.float32))
    print(f"{len(words)} words -> {a.out}")


if __name__ == "__main__":
    main()
