"""Question type by rules, tried before the text model.

Default is the BIG model. The small branch only gets questions whose shape it can really answer:
  OBJECT  "what is this / what am I looking at / what's on the table": every word is an identity word or a known noun
  COLOR   "what colour is the ball / is it red or blue": identity + colour words + known nouns only
  SCENE   "where am I / what room is this / am I outside": identity + place words + known nouns only
  YESNO   "is this a ball / is there a dog": starts with is/are/does..., the asked thing is checked later
Any extra word ("made", "brand", "play", "score", "should", "why"...) means it needs knowledge: big model.
Sending an easy question to the big model only costs time; keeping a hard one gives a confident wrong answer.
"""
import re

COLOURS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "grey",
           "beige", "tan", "navy", "maroon", "gold", "silver", "cream", "teal", "turquoise", "violet", "dark", "light"}
IDENT = {"what", "whats", "what's", "which", "is", "are", "this", "that", "it", "its", "it's", "these", "those", "thing",
         "things", "object", "objects", "item", "items", "here", "there", "over", "in", "front", "of", "me", "my",
         "hand", "hands", "am", "i", "looking", "look", "at", "holding", "hold", "do", "you", "see", "can", "could",
         "identify", "name", "tell", "the", "a", "an", "kind", "type", "sort", "on", "called", "right", "now", "just",
         "please", "exactly", "currently", "with", "near", "next", "to", "behind", "under"}
COLOUR_WORDS = {"colour", "color", "colours", "colors", "shade", "hue", "or", "and"} | COLOURS
SCENE_WORDS = {"where", "room", "place", "setting", "location", "indoors", "indoor", "outdoors", "outdoor", "outside",
               "inside", "area", "building", "or", "and", "kind", "type"}
AUX = {"is", "are", "does", "do", "can", "was", "were", "has", "have", "am"}


def words(q):
    s = re.sub(r"[^a-z' ]", " ", q.lower())
    return [w for w in s.split() if w]


def rule_type(q, nouns=frozenset()):
    """Returns OBJECT / YESNO / COLOR / SCENE (small branch), or REASON / COUNT / READ (big model), or None.
    nouns: words the small branch knows (object, colour and scene table entries, yes/no vocabulary)."""
    w = words(q)
    if not w:
        return None
    s = " " + " ".join(w) + " "
    ws = set(w)
    first = w[0]
    # big-model types, checked first
    if re.search(r" (read|reads|reading|written|write|says?|text|label|sign|title|spell|caption) ", s):
        return "READ"
    if re.search(r" (how many|count|number of) ", s):
        return "COUNT"
    if first in ("why", "how", "should", "could", "would", "will", "who", "whose", "when", "explain", "describe") \
            and not (first == "describe" and " where " in s):
        return "REASON"
    if re.search(r" (can i|could i|should i|do i|will i|would i|shall i|may i) ", s):
        return "REASON"
    # small-branch types, only when every word fits that type
    if ws & {"colour", "color", "colours", "colors", "shade", "hue"} or (ws & COLOURS and "or" in ws):
        return "COLOR" if ws <= IDENT | COLOUR_WORDS | nouns else "REASON"
    if ws & {"where", "room", "place", "setting", "location", "indoors", "outdoors", "outside", "inside"}:
        return "SCENE" if ws <= IDENT | SCENE_WORDS | nouns else "REASON"
    if first in AUX and "what" not in ws and "which" not in ws:
        return "YESNO"  # the asked thing must be a known object; PiAsker checks that
    if ws <= IDENT | nouns and ws & {"what", "whats", "what's", "which", "identify", "name", "see"}:
        return "OBJECT"
    if first in ("what", "whats", "what's", "which", "who", "where", "when", "how", "why"):
        return "REASON"  # a question we cannot answer from the tables
    return None
