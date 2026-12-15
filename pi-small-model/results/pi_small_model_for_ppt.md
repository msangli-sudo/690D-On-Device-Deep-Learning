# Brief for the slide agent: the small model on the Pi (router + knowledge distillation)

Source of every number: `results/distill.md` (measured 2026-12-05/06). Do not add numbers that are not here.
Hardware: **Raspberry Pi 3B+** (4x Cortex-A53 1.4 GHz, 1 GB RAM) on the glasses; an Android phone runs the big
model (Gemma). Older docs say "Pi Zero": that is out of date.

## 1. One-sentence story
The glasses' Pi answers easy questions itself in about 1.5-2.5 s with a small distilled image model, and hands
everything else (plus the camera frame) to the big model on the phone.

## 2. System diagram (draw this)
```
phone: question text ──► Pi server (pi/server.py)
                          │
                          ├─ ROUTER step 1: question type (keyword rules, pi/qrules.py)
                          │     COUNT / READ / REASON / anything unknown ──► reroute: frame + question ──► Gemma on phone
                          │     OBJECT / COLOR / SCENE / YESNO ──► small branch
                          │
                          ├─ small branch: webcam frame ─► MobileCLIP2-S0 image model (ONNX, frozen)
                          │                              ─► 512-d ─► KD head (MLP, numpy) ─► 768-d "EmbeddingGemma 2" vector
                          │                              ─► compare with answer tables (objects 159, colours 19, scenes 30)
                          │
                          └─ ROUTER step 2: confidence check
                                clear answer ──► spoken template ("That looks like a cat.")
                                unclear (top-2 gap < tau) ──► reroute to Gemma on phone
```

## 3. Knowledge distillation (KD)
**Teacher:** EmbeddingGemma 2 vision (~440M params with text). Too big for the Pi: estimated 80-95 s per image
and more RAM than the Pi has free (~390 MB). 8-bit keeps its answers but is not faster on ARM CPU.

**Student:** MobileCLIP2-S0 image tower (11.4M params, frozen) + a small head **we train**:
512 → Dense 1024 (GELU) → 768, dropout 0.2. Head file: 5.3 MB, runs in plain numpy on the Pi (~1 ms).

**What it learns:** to output the vector EmbeddingGemma 2 would give the same photo, so the Pi can reuse the
teacher's own answer tables (text vectors computed offline).

**Loss** (per photo, s = student vector, t = teacher vector, E = answer table):
`(1 − cos(s, t)) + Σ_tables KL( softmax(50·t·Eᵀ) ‖ softmax(50·s·Eᵀ) )`, over objects, colours, scenes.
The KL term makes the student rank the answers like the teacher, not just point the same way.

**Data:** teacher vectors cached for 17,152 COCO training photos; 1,000 val photos for choosing the best epoch;
300 held-out test photos for the numbers below. AdamW, best epoch 22.

**How we got here (good "design journey" slide):**
| Student tried | Same object as teacher (val) |
|---|---|
| MobileNetV2 0.35 @ 96 px, fine-tuned | 18.1% |
| MobileNetV2 0.35 @ 96 px, frozen + head | 25.1% |
| MobileNetV2 1.0 @ 224 px, frozen + head | 41.2% |
| MobileCLIP2-S0 alone (its own text tables, no KD) | 53.7% (test) |
| **MobileCLIP2-S0 + KD head** | **61.7% (test)** |

Ceiling for context: the teacher agrees with itself only 82% at 224 px (it was answering from the full photo).
Scores are packed tight (median gap between 1st and 2nd answer 0.012), so exact agreement is hard.

**Headline KD result** (300 test photos, "same answer as the teacher"):
| | before KD | after KD |
|---|---|---|
| objects | 53.7% | 61.7% |
| colours | 38.7% | 50.7% |
| scenes | 54.0% | 70.0% |
| question typing, fresh 42 questions (exact / route) | 71.4 / 78.6% | 97.6 / 100% |
(The typing gain comes from the new keyword router, shipped in the same step.)
Against true labels (5-way main object, 271 photos): before 45.4%, after 48.0%, teacher 50.9%.
Caveat: ±6 points on ~300 photos.

## 4. Router (adaptive inference), two checks
**Check 1, question type (rules, ~0 ms):** big model by default. The Pi keeps a question only if every word is an
identity, colour or place word or a known object name. "why / how / should / who", "read / sign / title",
"how many", or any extra knowledge word ("brand", "made of") → big model.
Reason: sending an easy question to the big model only costs time; keeping a hard one gives a confident wrong answer.
| Hand-written question set | hard questions kept on Pi (bad) | easy sent to big (only slower) |
|---|---|---|
| ball, 35 knowledge/identity Qs | 0 (old v1 rules: 12) | 0 |
| original 42 | 0 | 2 |
| fresh 42 | 0 | 1 |
Comparison: ask.py's embedding router kept 7 hard ball questions on the small branch.

**Check 2, confidence (after the image model):** if the gap between the top-2 table answers is below tau
(tau set so confident answers agree with the teacher 70% of the time on val), send to Gemma.
Yes/no: unclear if the score is within 0.006 of the yes/no line.
Result on 13 sample photos, 107 questions: **59% answered on the Pi**, 30% to big model by type, 11% to big
model because unclear (mostly colours).

## 5. Latency on the Pi 3B+ (measured, webcam kept open)
| Path | total on Pi |
|---|---|
| answered on Pi (capture + image model + head) | 1.5-2.5 s |
| rerouted by type (image model skipped) | 0.25-0.28 s |
| image model alone (fp32, 4 threads) | median 1.25 s (730 ms in an earlier run; Pi showed under-voltage throttling) |

## 6. Quantisation note (honest)
MobileCLIP image model in int8: plain int8 destroyed it (cos 0.12 to fp32). Best mixed int8 (only 1x1 convs,
percentile calibration): 20.9 MB vs 45.5 MB, cos 0.83, same object 66%, and not faster on the Pi (734 vs 730 ms).
So the Pi runs the image model in **fp32**; the text model is int8 (cos 0.999) but the rule router no longer
needs it for most questions.

## 7. Limitations to show
- Colours are the weakest type (50.7%; most "unclear" reroutes).
- Copies the teacher's caution on yes/no (rarely says "yes": 21% yes-when-present).
- "What colour are the chairs" gets the whole picture's colour.
- Sample-photo judgements were made by Claude looking at photos: qualitative only.
- Pi power supply looked weak (throttling flag set); latency may improve with a better supply.
