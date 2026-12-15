"""Before (MobileCLIP alone) vs after (MobileCLIP + KD head) vs ask.py (EmbeddingGemma 2) on a few photos.
Runs anywhere the pi/ folder runs; ask.py's answers come from teacher vectors passed in teacher.npz (Mac only)."""
import json, sys
import numpy as np
from PIL import Image
from pi_common import PiAsker, frame_256, asked_thing

QS = {
    "p8.jpg": ["what's this", "what colour are the chairs", "what room is this", "is there a chair", "is there a cat",
               "how many chairs are there"],
    "p9.jpg": ["what am I looking at", "what colour is the sink", "where am I", "is this a toilet", "is this a bathtub",
               "what does the book say"],
    "p10.jpg": ["what's in front of me", "what colour is it", "what kind of place is this", "is that a motorcycle",
                "is there a horse", "why are all these people here"],
    "p11.jpg": ["identify this", "what color are the chairs", "am I outside", "is this a bench", "is this a sofa",
                "how many chairs can you see"],
    "p12.jpg": ["what is that", "what colour is the teddy bear", "what room am I in", "is there a teddy bear",
                "is this a fridge", "can you read the book titles"],
}
if __name__ == "__main__":
    teach = dict(np.load(sys.argv[1])) if len(sys.argv) > 1 else {}
    after = PiAsker(mode="eg")
    before = PiAsker(mode="clip")
    before.use_rules = False  # the old pipeline: text-model prototypes only
    for name, qs in QS.items():
        v = after.image(frame_256(Image.open(f"sample/{name}")))
        t = teach.get(name.replace(".jpg", ""))
        for q in qs:
            a = after.answer(None, q, v=v)
            b = before.answer(None, q, v=v)
            after.hedge = False
            p = after.answer(None, q, v=v)
            after.hedge = True
            ref = None
            if t is not None and a["type"] in ("OBJECT", "COLOR", "SCENE"):
                k = {"OBJECT": "objects", "COLOR": "colors", "SCENE": "scenes"}[a["type"]]
                E, nm = after.eg_tables[k]
                ref = nm[int((E @ t).argmax())]
            elif t is not None and a["type"] == "YESNO":
                th = asked_thing(q)
                if th in after.eg_vocab:
                    E, nm = after.eg_tables["objects"]
                    ref = "Yes" if after.eg_vocab[th] @ t >= (E @ t).max() - 0.02 else f"No ({nm[int((E @ t).argmax())]})"
            out = lambda r: r["speech"] if r["speech"] else "-> big model"
            print(json.dumps({"photo": name, "q": q, "type_before": b["type"], "type_after": a["type"],
                              "before": out(b), "after": out(a), "after_plain": out(p), "ask_py": ref}))
