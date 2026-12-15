"""Embed the answer tables by building ask.py's own Asker, so the vectors are ask.py's, bit for bit.

    .venv-teacher/bin/python distill/embed_tables.py
"""
import sys, time
import numpy as np
from common import ROOT, TABLES
sys.path.insert(0, str(ROOT))
from ask import Asker, TYPE_EXAMPLES

TABLES.mkdir(parents=True, exist_ok=True)
a = Asker(768)
for name, names, vecs in [("objects", a.objects, a.obj_vecs), ("colors", a.colors, a.col_vecs),
                          ("scenes", a.scenes, a.scn_vecs)]:
    np.save(TABLES / f"{name}.npy", vecs.astype(np.float32))
    (TABLES / f"{name}.txt").write_text("\n".join(names))
    print(name, vecs.shape)
np.save(TABLES / "type_vecs.npy", a.type_vecs.astype(np.float32))
(TABLES / "types.txt").write_text("\n".join(a.types))
cal = [l.strip() for l in (ROOT / "distill_mac_kit/reference_student/vocab/caltech101.txt").read_text().splitlines() if l.strip()]
np.save(TABLES / "caltech101.npy", a.enc.text([f"a photo of a {c}" for c in cal], None).astype(np.float32))
(TABLES / "caltech101.txt").write_text("\n".join(cal))
# YESNO asks "a photo of a {thing}" for the asked thing; objects table covers most of these.
print("saved to", TABLES)
