"""Question-type test: text-model prototypes only (old) vs keyword rules first (new).
Two hand-labelled sets: the 42 used before (pi_eval.HELDOUT) and 42 FRESH ones written after the rules.

    python3 question_test.py
"""
from pi_common import PiAsker
from pi_eval import HELDOUT

FRESH = {
    "OBJECT": ["what is that over there", "what's on the table", "identify the thing in my hand", "what am I looking at now",
               "what kind of object is this", "which thing is this"],
    "YESNO": ["is that my laptop", "are these keys", "does this look like a phone", "is there a person here",
              "is this a banana", "can you see a bottle"],
    "COLOR": ["what colour is my shirt", "what color is the car", "is the cup black or white", "tell me the color of this",
              "which colour is the wall", "what shade of blue is it"],
    "SCENE": ["what type of room am I in", "am I outside", "where is this", "what place am I at",
              "is this an office or a kitchen", "which room is this"],
    "COUNT": ["how many people are in front of me", "count the chairs", "how many apples do you see",
              "what's the number of bottles", "how many cars are parked", "how many fingers am I holding up"],
    "READ": ["what does that sign say", "read the menu", "what's written on the board", "what is the text on my screen",
             "can you read this label", "what does the note say"],
    "REASON": ["why is the door open", "how do I turn this on", "is it safe to drink this", "what is this used for",
               "should I take an umbrella", "what is happening here"],
}
SMALL = {"OBJECT", "YESNO", "COLOR", "SCENE"}


def score(asker, qs, rules):
    asker.use_rules = rules
    exact = route = 0
    wrong = []
    for want, lst in qs.items():
        for q in lst:
            got, _ = asker.classify_question(q)
            exact += got == want
            route += (asker.route(q) == "SMALL") == (want in SMALL)
            if got != want:
                wrong.append(f"{q!r}: {want} -> {got}")
    n = sum(len(v) for v in qs.values())
    return exact / n, route / n, wrong


if __name__ == "__main__":
  asker = PiAsker()
  for name, qs in [("old 42", HELDOUT), ("fresh 42", FRESH)]:
    for rules in [False, True]:
        e, r, wrong = score(asker, qs, rules)
        print(f"{name:9s} {'rules + model' if rules else 'model only   '}: exact type {100*e:5.1f}%  route {100*r:5.1f}%")
        for w in wrong:
            print("     ", w)
