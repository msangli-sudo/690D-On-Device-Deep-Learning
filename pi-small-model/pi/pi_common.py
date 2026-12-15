"""Shared code for running ask.py's small branch on the Pi with MobileCLIP2-S0 (ONNX Runtime, no PyTorch).

Same logic as ask.py:
  1. question -> text vector; its TYPE is the nearest of ask.py's example-question prototypes.
  2. frame -> image vector.
  3. OBJECT / COLOR / SCENE: the table row closest to the image vector.
     YESNO: "a photo of a {thing}" scored against the best object, with a margin delta.
  4. COUNT / READ / REASON: needs the big model (on the phone), not here.
Only the encoder changed: MobileCLIP2-S0's image and text models instead of EmbeddingGemma 2.
"""
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
TEMPLATES = {"objects": "a photo of a {}", "colors": "a photo of a {} object", "scenes": "a photo of {}"}  # ask.py
COCO6 = ["chair", "couch", "tv", "remote", "book"]  # labelled in the COCO sample AND in ask.py's table (vase is not)
YESNO_Q = {"chair": "chair", "couch": "couch", "tv": "television", "remote": "remote control", "book": "book"}  # COCO name -> objects-table name


def frame_256(img):
    """MobileCLIP2-S0's own pre-processing: shorter side to 256 (bilinear), centre crop 256x256. uint8 HWC."""
    img = img.convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - 256) // 2, (h - 256) // 2
    return np.asarray(img.crop((l, t, l + 256, t + 256)), dtype=np.uint8)


def yesno_answer(v, obj_vecs, ask_vecs, delta):
    """ask.py's rule, vectorised: yes <=> score(asked thing) >= best object score - delta. -> (N, Q) bool."""
    v = np.atleast_2d(v)
    best = (v @ obj_vecs.T).max(1, keepdims=True)
    return (v @ ask_vecs.T) >= best - delta


def asked_thing(q):
    """ask.py's _asked_thing: 'is this a mug?' -> 'mug'."""
    words = q.lower().strip(" ?!.").split()
    drop = {"is", "are", "does", "do", "this", "that", "these", "those", "there", "it", "a", "an",
            "the", "my", "any", "look", "like", "looks", "some",
            "why", "what", "how", "where", "when", "who", "which", "can", "you", "see", "i", "me", "please",
            "here", "now", "right", "over", "front", "of", "in"}
    kept = [w for w in words if w not in drop]
    return " ".join(kept) or "object"


class PiAsker:
    def __init__(self, image_model="image_fp32.onnx", text_model="text_int8.onnx", threads=4, mode="eg"):
        """mode "eg": MobileCLIP image -> KD head -> EmbeddingGemma 2 space, compared with ask.py's own table
        vectors (answers like ask.py). mode "clip": MobileCLIP's own image and text space (no KD)."""
        import onnxruntime as ort
        from clip_tokenizer import Tokenizer

        t = time.time()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.img = ort.InferenceSession(str(HERE / image_model), so, providers=["CPUExecutionProvider"])
        self.txt = ort.InferenceSession(str(HERE / text_model), so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer()
        b = np.load(HERE / "bundle.npz")
        self.tables = {k: (b[k], [str(x) for x in b[f"{k}_names"]]) for k in TEMPLATES}
        self.type_protos, self.types = b["type_protos"], [str(x) for x in b["type_names"]]
        self.small = {str(x) for x in b["small_types"]}
        self.delta = float(b["yesno_delta"])
        self.use_rules = True  # yes/no: the asked thing must be a known object
        # step 1 of the router: "qclf" = our trained question classifier (qclf.npz), "rules" = keyword rules (qrules.py)
        self.typer = "qclf" if (HERE / "qclf.npz").exists() else "rules"
        self.qclf = None
        self.hedge = True  # False: always state the top answer plainly
        self.unsure = "big"  # unclear answer: "big" = hand it to the big model, "hedge" = "I'm not sure, maybe A or B"
        self.mode = mode
        if mode == "eg":
            e = np.load(HERE / "bundle_eg.npz")
            self.eg_tables = {k: (e[k], [str(x) for x in e[f"{k}_names"]]) for k in TEMPLATES}
            self.eg_vocab = dict(zip([str(w) for w in e["vocab_words"]], e["vocab"]))
            self.eg_delta = float(e["yesno_delta"])
            self.tau = {k: float(e[f"tau_{k}"]) for k in TEMPLATES}
            self.tau_yesno = float(e["tau_yesno"]) if "tau_yesno" in e.files else 0.0
            self.head = dict(np.load(HERE / "eg_head.npz"))
        known = [n for _, names in self.tables.values() for n in names]
        if mode == "eg":
            known += list(self.eg_vocab) + [n for _, names in self.eg_tables.values() for n in names]
        self.known_things = set(known)
        self.nouns = frozenset(w for n in known for w in n.lower().split()) | frozenset(
            w + "s" for n in known for w in n.lower().split())
        self.load_s = time.time() - t

    def known(self, thing):
        """The yes/no thing as a known object name (plural 'keys' -> 'key' if needed), or None."""
        for t in (thing, thing[:-1] if thing.endswith("s") else None, thing[:-2] if thing.endswith("es") else None):
            if t and t in self.known_things:
                return t
        return None

    def route(self, q, qtype=None):
        """SMALL or BIG, exactly as answer() decides it (without looking at the image)."""
        t = qtype or self.classify_question(q)[0]
        if t not in self.small:
            return "BIG"
        if t == "YESNO":
            thing = asked_thing(q)
            if len(thing.split()) > 3 or (self.use_rules and self.known(thing) is None):
                return "BIG"
        return "SMALL"

    def to_eg(self, v):
        """MobileCLIP 512-d image vector -> EmbeddingGemma 2 768-d vector (the distilled head, plain numpy)."""
        h = self.head
        a = ((v - h["mu"]) / h["sd"]) @ h["w1"] + h["b1"]
        a = 0.5 * a * (1 + np.tanh(0.7978845608 * (a + 0.044715 * a ** 3)))
        o = a @ h["w2"] + h["b2"]
        return o / np.linalg.norm(o)

    def text(self, s):
        return self.txt.run(None, {"ids": self.tok([s])})[0][0]

    def image(self, frame_uint8):
        return self.img.run(None, {"rgb": frame_uint8[None]})[0][0]

    def classify_question(self, q):
        """typer "qclf": our int8 n-gram classifier (~0.1 ms). typer "rules": keyword rules first, then the text
        model's type prototypes if no rule fires. use_rules=False: text-model prototypes only (the first version)."""
        if self.typer == "qclf" and self.use_rules:
            if self.qclf is None:
                from qclf import QuestionClassifier
                self.qclf = QuestionClassifier(HERE / "qclf.npz")
            return self.qclf.classify(q)
        from qrules import rule_type
        r = rule_type(q, self.nouns) if self.use_rules else None
        if r is not None:
            return r, 1.0
        qv = self.text(q)
        sims = self.type_protos @ qv
        p = np.exp((sims - sims.max()) * 30)
        p /= p.sum()
        i = int(sims.argmax())
        return self.types[i], float(p[i])

    def answer(self, img, question, v=None, qtype=None, tconf=1.0):
        """img: PIL image (or None if v is given). Returns a dict like ask.py's Asker.answer().
        qtype: the question type if already known (skips classify_question)."""
        lat = {}
        if qtype is None:
            t = time.perf_counter()
            qtype, tconf = self.classify_question(question)
            lat["question_ms"] = (time.perf_counter() - t) * 1000
        if v is None:
            t = time.perf_counter()
            f = frame_256(img)
            lat["prep_ms"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            v = self.image(f)
            lat["image_ms"] = (time.perf_counter() - t) * 1000
        if qtype not in self.small:
            return dict(type=qtype, type_conf=tconf, branch="BIG", speech=None,
                        text=f"[{qtype}] needs the big model (on the phone)", lat=lat)
        t = time.perf_counter()
        eg = self.mode == "eg"
        tables = self.eg_tables if eg else self.tables
        va = self.to_eg(v) if eg else v
        E, names = tables["objects"]
        obj = E @ va
        top = np.argsort(-obj)[:3]
        sure = True
        if qtype in ("OBJECT", "COLOR", "SCENE"):
            k = {"OBJECT": "objects", "COLOR": "colors", "SCENE": "scenes"}[qtype]
            Ek, nk = tables[k]
            sc = Ek @ va
            j = np.argsort(-sc)[:3]
            top3 = [(nk[i], float(sc[i])) for i in j]
            sure = (not eg) or (not self.hedge) or (sc[j[0]] - sc[j[1]] >= self.tau[k])
            a1, a2 = nk[j[0]], nk[j[1]]
            if not sure and self.unsure == "big":
                return dict(type=qtype, type_conf=tconf, branch="BIG_UNSURE", speech=None, top3=top3, lat=lat,
                            text=f"[{qtype}] unclear (maybe {a1} or {a2}): big model")
            if qtype == "OBJECT":
                speech = f"That looks like a {a1}." if sure else f"I'm not sure. Maybe a {a1}, or a {a2}."
            elif qtype == "COLOR":
                speech = f"It looks {a1}." if sure else f"I'm not sure. Maybe {a1}, or {a2}."
            else:
                speech = f"Looks like {a1}." if sure else f"I'm not sure. Maybe {a1}, or {a2}."
        else:  # YESNO
            thing = asked_thing(question)
            k = self.known(thing) if self.use_rules else thing
            if len(thing.split()) > 3 or k is None:  # not "is this a <known object>": the big model answers it
                return dict(type=qtype, type_conf=tconf, branch="BIG", speech=None,
                            text=f"[{qtype}] '{thing}' is not a yes/no about a known object: big model", lat=lat)
            thing = k
            if eg and thing in self.eg_vocab:  # ask.py's way: EmbeddingGemma 2 vector of "a photo of a {thing}"
                asked, best, delta = float(self.eg_vocab[thing] @ va), float(obj[top[0]]), self.eg_delta
                src = "eg"
            else:  # word not in the vocabulary: MobileCLIP's own text model and image vector
                Ec, _ = self.tables["objects"]
                asked = float(self.text(TEMPLATES["objects"].format(thing)) @ v)
                best, delta, src = float((Ec @ v).max()), self.delta, "clip"
            yes = asked >= best - delta
            if eg and src == "eg" and self.hedge and self.unsure == "big" and abs(asked - (best - delta)) < self.tau_yesno:
                return dict(type=qtype, type_conf=tconf, branch="BIG_UNSURE", speech=None, lat=lat,
                            top3=[(f"asked: {thing}", asked), (names[top[0]], best)],
                            text=f"[{qtype}] unclear yes/no about {thing}: big model")
            speech = "Yes." if yes else f"No, it looks like a {names[top[0]]}."
            top3 = [(f"asked: {thing} ({src})", asked)] + [(names[i], float(obj[i])) for i in top[:2]]
        lat["answer_ms"] = (time.perf_counter() - t) * 1000
        return dict(type=qtype, type_conf=tconf, branch="SMALL" if sure else "SMALL_UNSURE", speech=speech,
                    top3=top3, lat=lat)
