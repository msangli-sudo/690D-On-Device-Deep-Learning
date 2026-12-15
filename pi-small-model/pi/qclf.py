"""The Pi's small question classifier: n-gram features -> int8 linear (or 1-hidden-layer) model, plain numpy.

Trained on the Mac by distill/train_qclf.py from VQA v2 weak labels; the weights live in qclf.npz (int8 + one
float scale per output row). ~0.1 ms per question on the Pi, no model runtime needed.
"""
import re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TYPES = ["OBJECT", "YESNO", "COLOR", "SCENE", "COUNT", "READ", "REASON"]
SMALL = {"OBJECT", "YESNO", "COLOR", "SCENE"}


CONTRACTIONS = {"what's": "what is", "it's": "it is", "that's": "that is", "there's": "there is",
                "where's": "where is", "who's": "who is", "how's": "how is", "i'm": "i am", "whats": "what is",
                "thats": "that is", "can't": "can not", "don't": "do not", "isn't": "is not", "aren't": "are not"}


def words(q):
    w = re.sub(r"[^a-z' ]", " ", q.lower().replace("\u2019", "'")).split()
    return " ".join(CONTRACTIONS.get(x, x) for x in w).replace("'s", " 's").split()


def features(q):
    """Unigrams, bigrams, the first word and the first two words. Same function in training and on the Pi."""
    w = words(q)
    f = [f"w:{x}" for x in w] + [f"b:{a}_{b}" for a, b in zip(w, w[1:])]
    if w:
        f.append(f"f1:{w[0]}")
        f.append(f"f2:{'_'.join(w[:2])}")
        f.append(f"len:{min(len(w), 12)}")
    return f


class QuestionClassifier:
    def __init__(self, path=HERE / "qclf.npz"):
        z = np.load(path)
        self.index = {str(k): i for i, k in enumerate(z["vocab"])}
        self.layers = []
        i = 0
        while f"w{i}" in z.files:  # int8 weights, per-output-row float scale, float bias
            self.layers.append((z[f"w{i}"].astype(np.float32) * z[f"s{i}"][:, None], z[f"b{i}"]))
            i += 1
        self.types = [str(t) for t in z["types"]]
        self.threshold = float(z["threshold"])

    def probs(self, q):
        x = np.zeros(len(self.index), np.float32)
        for f in features(q):
            j = self.index.get(f)
            if j is not None:
                x[j] = 1.0
        x /= max(np.sqrt(x.sum()), 1.0)
        for k, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if k < len(self.layers) - 1:
                x = np.maximum(x, 0)
        p = np.exp(x - x.max())
        return p / p.sum()

    def classify(self, q):
        """(type, prob). A small-branch type is only returned if its probability clears the threshold; otherwise the
        most likely big-model type (the safe side: an easy question sent to the phone is only slower)."""
        p = self.probs(q)
        i = int(p.argmax())
        t = self.types[i]
        if t in SMALL and p[i] < self.threshold:
            big = [j for j, n in enumerate(self.types) if n not in SMALL]
            i = max(big, key=lambda j: p[j])
            t = self.types[i]
        return t, float(p[i])
