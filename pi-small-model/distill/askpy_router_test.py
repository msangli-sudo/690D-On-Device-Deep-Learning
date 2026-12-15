"""ask.py's own question router (EmbeddingGemma 2 question embedding -> nearest type prototype) on the same
hand-labelled question sets as the Pi router. Route = SMALL if the type is OBJECT/YESNO/COLOR/SCENE (ask.py has no
other check). Counts hard questions kept on the small branch (wrong-answer risk) and easy ones sent to the big model.

    HF_HUB_OFFLINE=1 .venv-teacher/bin/python distill/askpy_router_test.py
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pi"))
from ask import Asker, SMALL
from pi_eval import HELDOUT
from question_test import FRESH
from knowledge_qs import KNOWLEDGE, IDENTITY

a = Asker(768)
sets = {"original 42": HELDOUT, "fresh 42": FRESH, "ball 35": {"REASON": KNOWLEDGE, "OBJECT": IDENTITY}}
for name, qs in sets.items():
    exact = n = 0
    unsafe, slow = [], []
    t = time.time()
    for want, lst in qs.items():
        for q in lst:
            got, conf, _ = a.classify_question(q)
            if name == "ball 35" and q in IDENTITY:
                want = got if got in SMALL else "OBJECT"  # identity set: any small type is a fine route
            exact += got == want
            n += 1
            if got in SMALL and want not in SMALL:
                unsafe.append(f"{q} [{got} {conf:.2f}]")
            if got not in SMALL and want in SMALL:
                slow.append(f"{q} [{got}]")
    print(f"{name}: exact type {100*exact/n:.1f}% | hard kept on small branch {len(unsafe)} | easy sent to big {len(slow)}"
          f" | {1000*(time.time()-t)/n:.0f} ms/question on Mac GPU")
    for u in unsafe:
        print("    UNSAFE", u)
    for s in slow:
        print("    slow  ", s)
