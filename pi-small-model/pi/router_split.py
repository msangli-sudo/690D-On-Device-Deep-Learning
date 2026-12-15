"""Where the 107 sample questions go (13 photos), with step 1 = keyword rules vs. our question classifier.
Step 2 (confidence gap) is the same for both. Runs on the Mac or the Pi.

    python3 router_split.py            # prints the split per router and the questions that differ
"""
import json
from collections import Counter

from PIL import Image

from pi_common import PiAsker, frame_256
from pi_sample import COMMON, PER_PHOTO
from sample_compare import QS
from knowledge_qs import KNOWLEDGE, IDENTITY

SETS = [(p, COMMON + extra) for p, extra in PER_PHOTO.items()] + list(QS.items()) + [("ball.jpg", KNOWLEDGE + IDENTITY)]
PATH = {"SMALL": "answered on Pi", "SMALL_UNSURE": "answered on Pi", "BIG": "big model by type",
        "BIG_UNSURE": "big model, unclear"}

if __name__ == "__main__":
    asker = PiAsker()
    rows = []
    for photo, qs in SETS:
        v = asker.image(frame_256(Image.open(f"sample/{photo}")))
        for q in qs:
            row = {"photo": photo, "q": q}
            for typer in ("rules", "qclf"):
                asker.typer = typer
                r = asker.answer(None, q, v=v)
                row[typer] = {"type": r["type"], "path": PATH[r["branch"]], "answer": r["speech"] or r["text"]}
            rows.append(row)
    n = len(rows)
    print(f"{n} questions, {len(SETS)} photos")
    for typer in ("rules", "qclf"):
        c = Counter(r[typer]["path"] for r in rows)
        print(typer, {k: f"{v} ({100 * v / n:.0f}%)" for k, v in sorted(c.items())})
    print("differences:")
    for r in rows:
        if r["rules"]["path"] != r["qclf"]["path"]:
            print(f"  {r['photo']:9s} {r['q']!r}: rules {r['rules']['type']} -> {r['rules']['path']} | "
                  f"classifier {r['qclf']['type']} -> {r['qclf']['path']} ({r['qclf']['answer']})")
    with open("router_split.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
