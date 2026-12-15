"""Weak labels for the Pi's question classifier, from VQA v2 questions and their 10 human answers.

Step 1 of the router asks what KIND of answer a question wants; whether the Pi knows the answer is step 2's job
(the confidence gap). So a question gets a small-branch type if the humans' answer is of that kind:
  OBJECT  what/which question, majority answer is a common object name (tables/objects.txt, 687, + Pi vocabulary)
  COLOR   majority answer is a colour (tables/colors.txt), possibly "X and Y"
  SCENE   where/room/place wording, majority answer is a place (tables/scenes.txt, 58, + indoors/outside ...)
  YESNO   yes/no identity or existence check about one thing ("is this a dog", "is there a cup", "are these keys");
          whether the Pi knows the thing is checked at run time (pi_common.PiAsker.route)
Big-model types:
  COUNT   "how many / count / number of" with a number answer
  READ    read / say / written / text / sign / label / title wording
  REASON  everything else (knowledge, time, actions, attributes, "what is it made of", ...)
Small-branch labels need >= 4 of 10 annotators on the majority answer; low-agreement questions that would have been
small are dropped (ambiguous), never relabelled.

    .venv-teacher/bin/python distill/qclf_data.py      # -> data/vqa/qclf_{train,val}.jsonl
"""
import json, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pi"))
from pi_common import asked_thing  # noqa: E402  (pure python, no onnx needed)

VQA = ROOT / "data/vqa"
AUX = {"is", "are", "does", "do", "can", "was", "were", "has", "have", "am"}
COLOUR_Q = re.compile(r"\b(colou?rs?|shade|hue)\b")
SCENE_Q = re.compile(r"\b(where|room|place|setting|location|indoors?|outdoors?|outside|inside)\b")
READ_Q = re.compile(r"\b(read|reads|reading|say|says|said|written|write|writing|text|spell|letters?|words?|sign|label|title|caption)\b")
YESNO_Q = re.compile(r"^(is|are|does|do|can) (this|that|these|those|it|there|you see|i see)( (a|an|any|some|my))? "
                     r"(?!(?:\w+ )?(?:happy|sad|real|new|old|good|safe|on|off|open|closed|clean|full|empty|made|being|for)\b)"
                     r"[a-z' ]{2,30}$")
COUNT_Q = re.compile(r"\b(how many|count|number of)\b")


def words(q):
    return re.sub(r"[^a-z' ]", " ", q.lower()).split()


def table(name):
    return [l.strip().lower() for l in (ROOT / "tables" / f"{name}.txt").read_text().splitlines() if l.strip()]


def strip_article(s):
    return s.split(" ", 1)[1] if s.split(" ", 1)[0] in ("a", "an", "the") and " " in s else s


def load_pi_vocab():
    """(object answers, colour answers, scene answers, things the Pi's yes/no branch knows)."""
    known = set()
    for f in ("bundle.npz", "bundle_eg.npz"):
        z = np.load(ROOT / "pi" / f)
        for k in ("objects", "colors", "scenes"):
            known |= {str(x) for x in z[f"{k}_names"]}
        if "vocab_words" in z.files:
            known |= {str(w) for w in z["vocab_words"]}
    objects = set(table("objects")) | known
    colours = set(table("colors"))
    scenes = {strip_article(s) for s in table("scenes")} | {
        "indoors", "outdoors", "inside", "outside", "room", "house", "home", "city", "street", "park", "beach", "field",
        "airport", "train station", "zoo", "farm", "restaurant", "store", "office", "kitchen", "bathroom", "bedroom",
        "living room", "dining room", "forest", "mountains", "ocean", "lake", "river", "road", "parking lot"}
    return objects, colours, scenes, known


def singular(a, table):
    for t in (a, a[:-1] if a.endswith("s") else None, a[:-2] if a.endswith("es") else None):
        if t and t in table:
            return t
    return None


def label(q, ans, ans_type, agree, V):
    objects, colours, scenes, known = V
    ql = " " + " ".join(words(q)) + " "
    w = ql.split()
    if not w:
        return None
    if READ_Q.search(ql):
        return "READ"
    if COUNT_Q.search(ql) or (ans_type == "number" and w[0] == "how"):
        return "COUNT"
    ok = agree >= 4
    first = ans.replace(",", " ").split()[0] if ans.split() else ""
    if COLOUR_Q.search(ql) or (ans_type != "yes/no" and first in colours):
        if first in colours:
            return "COLOR" if ok else None
        return "REASON"
    if SCENE_Q.search(ql) and strip_article(ans) in scenes:
        return "SCENE" if ok else None
    if ans_type == "yes/no":
        if YESNO_Q.search(" ".join(w)) and len(asked_thing(q).split()) <= 3:
            return "YESNO" if ok else None
        return "REASON"
    if w[0] in ("what", "what's", "whats", "which") and singular(ans, objects):
        return "OBJECT" if ok else None
    return "REASON"


def build(split, V):
    qs = json.load(open(VQA / f"v2_OpenEnded_mscoco_{split}2014_questions.json"))["questions"]
    an = {a["question_id"]: a for a in json.load(open(VQA / f"v2_mscoco_{split}2014_annotations.json"))["annotations"]}
    by_text = defaultdict(Counter)
    for q in qs:
        a = an[q["question_id"]]
        ans = a["multiple_choice_answer"].lower().strip()
        agree = sum(x["answer"].lower().strip() == ans for x in a["answers"])
        lab = label(q["question"], ans, a["answer_type"], agree, V)
        if lab:
            by_text[" ".join(words(q["question"]))][lab] += 1
    rows = [{"q": t, "type": c.most_common(1)[0][0], "n": sum(c.values())} for t, c in by_text.items() if t]
    return rows


if __name__ == "__main__":
    t0 = time.time()
    V = load_pi_vocab()
    for split in ("train", "val"):
        rows = build(split, V)
        out = VQA / f"qclf_{split}.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(split, len(rows), "unique questions", dict(Counter(r["type"] for r in rows)), "->", out)
    print(f"{time.time() - t0:.0f} s")
