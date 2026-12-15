# Distilling EmbeddingGemma 2 vision into a Pi Zero student

Seeds: 0. Teacher: `google/embeddinggemma-2`, float32, MPS, audio tower off, loaded via `glance/encoders.py`.
Envs: `.venv-teacher` (py 3.12.16, torch 2.15.0, sentence-transformers 6.3.0, transformers 5.26.0),
`.venv-student` (py 3.12.16, tensorflow 2.22.0, keras 3.16.0).

## Answer tables (2026-12-05)
`distill/embed_tables.py` builds `ask.py`'s own `Asker` and saves its vectors, so they are ask.py's exactly:
objects 159, colours 19, scenes 30 (prompts "a photo of a {}", "a photo of a {} object", "a photo of {}",
no prefix), plus 101 Caltech class names. Saved in `distill/tables/`.

## Teacher resolution ceiling (2026-12-06)
Command: `cd distill && HF_HUB_OFFLINE=1 ../.venv-teacher/bin/python teacher_ceiling.py --n 300`
300 held-out COCO photos. The teacher is shown the photo squashed to a small square (what a student sees) and
compared with its own answer on the original photo. This is an upper bound for a student at that size.

| Teacher input | cos to original | objects top-1 | objects in top-3 | colours top-1 | colours in top-3 | scenes top-1 | scenes in top-3 | img/s |
|---|---|---|---|---|---|---|---|---|
| original | 1.000 | 100% | 100% | 100% | 100% | 100% | 100% | 1.7 |
| square 224 | 0.960 | 82.3% | 96.3% | 72.7% | 92.7% | 84.3% | 98.7% | 1.4 |
| square 128 | 0.929 | 73.0% | 92.7% | 65.3% | 89.7% | 76.7% | 95.3% | 1.3 |
| square 96 | 0.919 | 67.3% | 88.3% | 63.0% | 86.3% | 75.7% | 95.7% | 1.2 |

Objects: median gap between the teacher's 1st and 2nd answer is 0.0123; in 27% of photos it is under 0.005.
Problems: teacher speed is ~1.2-1.7 img/s on this Air (on battery during this run); small inputs are not
faster (the processor rescales them to the same token budget). Hugging Face network calls hung; runs use
`HF_HUB_OFFLINE=1`. 300 photos: differences under ~5 points are noise.

## Hardware change (2026-12-06)
Ujwal switched the glasses computer from a Raspberry Pi Zero to a **Raspberry Pi 3B+** (4x Cortex-A53 1.4 GHz,
NEON, 1 GB). Official TFLite wheels exist for 64-bit Pi OS, and much larger students become affordable, so the
candidate list grows to alpha 0.35 @ 96, 0.5 @ 128, 0.75 @ 160 and 1.0 @ 224. Pi latency is not measured yet.

## Training trials on 1,000 photos (2026-12-06, debugging only)
Trained on the 1,000 TEST photos only to debug the code; these models are thrown away and never evaluated as
results. Checked on 768-1,000 val photos. alpha 0.35, 96 px, D 256, 15 epochs, ~1.4 min per run on CPU.

- First loss version matched raw table scores: huge loss (1,333), student collapsed to one vector (mean
  pairwise cos 0.92, same object for 754/768 photos). Fix: ask.py only compares scores within one photo, so
  the score term now matches scores centred on each photo's mean.
- Majority-answer baseline on val (always say the most common ask.py answer): objects 5.3% (desk),
  colours 15.4% (cream), scenes 19.0% (a living room).

| Loss | objects top-1 | objects top-3 | colours top-1 | scenes top-1 |
|---|---|---|---|---|
| cos + KL (tau 50) | 10.2% | 18.0% | 18.9% | 21.7% |
| + centred score 0.1 (tau 50) | 8.8% | 17.9% | 18.2% | 24.6% |
| + centred score 0.1 (tau 100) | 9.0% | 17.7% | 12.2% | 27.8% |

With 1,000 photos the student over-fits (train loss keeps falling, val flat). The three losses are within
noise on 768 photos; the comparison is repeated on the real training set.
Command: `.venv-student/bin/python distill/train.py --alpha 0.35 --res 96 --dim 256 --epochs 15 --train-split test --lam-score L --tau T --out models/_smoke_X`

## First real comparisons on 5,120 training photos (2026-12-06)
Checked on the 1,000 val photos (never trained on). "Objects" = share of photos where the student's top
object equals ask.py's (EmbeddingGemma 2, original photo, 768-d). D = 256. Under ~3 points is noise here.

### Full fine-tuning vs frozen backbone (alpha 0.35, 96 px, `distill/train.py`, 15 epochs)
| Run | objects top-1 | objects top-3 | colours top-1 | scenes top-1 | minutes |
|---|---|---|---|---|---|
| full fine-tune, lr 2e-3 (best = epoch 1, then over-fits) | 15.2% | 26.4% | 20.5% | 25.4% | 8.8 |
| full fine-tune, lr 2e-4 | 18.1% | 34.1% | 22.1% | 32.7% | 7.1 |
| frozen backbone (head only) | 25.1% | 42.9% | 28.1% | 38.2% | 2.2 |

### Frozen backbone size (`distill/probe_features.py`, linear head; MLP head 1024 gave the same within noise)
| Frozen MobileNetV2 | objects top-1 | objects top-3 | colours top-1 | scenes top-1 | scenes top-3 |
|---|---|---|---|---|---|
| alpha 0.35 @ 96 | 26.6% | 43.7% | 27.3% | 38.9% | 67.4% |
| alpha 0.5 @ 128 | 31.9% | 49.8% | 31.1% | 44.6% | 69.9% |
| alpha 0.75 @ 160 | 38.2% | 56.9% | 29.7% | 48.4% | 73.2% |
| alpha 1.0 @ 224 | 41.2% | 59.5% | 30.3% | 51.9% | 77.4% |
| alpha 1.0 @ 224, 2,560 photos | 38.3% | 56.6% | 27.4% | 49.8% | 75.9% |
| alpha 1.0 @ 224 + colour histogram | 41.6% | 59.9% | 31.8% | 52.1% | 77.7% |

Findings: with this little data, freezing the ImageNet backbone beats fine-tuning; a bigger backbone at a
higher resolution is the biggest gain; doubling the photos adds ~3 points; colours stay near 30% (ImageNet
features are trained to ignore colour; a colour histogram adds only ~1.5 points, within noise).
Command: `.venv-student/bin/python distill/probe_features.py --alpha A --res R --limit N [--hidden 0 1024] [--colour]`

## MobileCLIP2-S0 as an all-on-Pi model (2026-12-06, exploring at Ujwal's request)
Model: `MobileCLIP2-S0` / `dfndr2b` via open_clip 4.2.2 (`.venv-clip`). Re-parameterised with timm before export.
Measured sizes: image 11.41M params (11.36M after re-parameterising), text 63.43M, embedding 512-d.

ONNX export (`clip/export_onnx.py`): fp32 image 45.5 MB, text 253.8 MB; outputs identical to PyTorch (cos 1.0000).
Mac M5 CPU time per call: image fp32 105 ms (1 thread) / 53 ms (4 threads); text int8 31 / 14 ms.
Text model 8-bit (dynamic): 64.0 MB, cos 0.9991 to fp32.

### 8-bit image model (`clip/quant_sweep.py`, `clip/quant_mixed.py`; 50 val frames, 100 calibration frames)
| Setting | MB | cos to fp32 | same top object as fp32 |
|---|---|---|---|
| all ops, MinMax | 12.4 | 0.116 | 0% |
| Conv+MatMul+Gemm, MinMax | 12.3 | 0.139 | 2% |
| Conv only, Percentile 99.99 | 20.1 | 0.385 | 18% |
| 1x1 convs only, MinMax | 20.9 | 0.446 | 16% |
| 1x1 convs except stage 0, MinMax | 21.0 | 0.712 | 56% |
| **1x1 convs only, Percentile 99.999** | 20.9 | **0.832** | **66%** |

Per-layer debug (`clip/quant_debug.py`): error already exceeds the signal in stage 0; worst single layers are
the depthwise convs inside each block's ConvFFN (`mlp/conv/conv`, activations up to 67) and the layer-scale
multiplies. Not good enough yet; next options: more exclusions, outlier equalisation, or QAT.
On the Mac the mixed int8 model is not faster than fp32 (65 vs 53 ms, 1 thread). Pi timing pending (`pi/`).

## MobileCLIP2-S0 small branch running ON THE PI 3B+ (2026-12-06)
Device: Raspberry Pi 3 Model B Plus Rev 1.4, Debian 13 (trixie) 64-bit, Python 3.13.5, onnxruntime 1.32.0,
905 MB RAM (391 MB available before loading), 52 C at start.
Code: `pi/pi_common.py` (ask.py's logic: type prototypes from ask.py's TYPE_EXAMPLES, ask.py's table prompts and
YESNO rule), `pi/pi_ask.py`, `pi/pi_eval.py`, stand-alone tokenizer `pi/clip_tokenizer.py` (token ids identical to
open_clip on 169 test strings). Built by `clip/build_pi_bundle.py --n 300`.
YESNO margin refitted for MobileCLIP on 300 COCO val photos: 0.075 (ask.py's EmbeddingGemma 2 value: 0.02).

### Speed on the Pi (`python3 pi_check.py --runs 10`)
| Model | MB | 4 threads median | 1 thread median | cos to Mac fp32 |
|---|---|---|---|---|
| image fp32 | 45.5 | 730 ms | 1,986 ms | 1.0000 |
| image int8 (mixed, 1x1 convs, Percentile) | 20.9 | 734 ms | 1,687 ms | 0.8366 |
| text int8 (dynamic) | 64.0 | 359 ms | 1,001 ms | 0.9847 |

### Accuracy on the Pi (`python3 pi_eval.py`, 300 held-out COCO test photos, image fp32 + text int8)
| Test | MobileCLIP2-S0 on Pi | EmbeddingGemma 2 (ask.py, Mac) |
|---|---|---|
| main object, 5-way (chair/couch/tv/remote/book, 271 photos) | 45.4% | 50.9% |
| yes/no "is there a X", balanced accuracy | 61.7% (yes 41.9%, no 81.4%) | 60.1% |
| same object as ask.py (159) | 53.7% | 100% by definition |
| same colour as ask.py (19) | 38.7% | |
| same scene as ask.py (30) | 54.0% | |
| question type, 42 new hand-labelled questions | 88.1% (route 88.1%) | not measured |

Latency per question on the Pi: image 728 ms median, question typing 360 ms, yes/no thing 400 ms
=> OBJECT/COLOR/SCENE ~1.1 s, YESNO ~1.5 s (steady state; a fresh process's first image takes ~0.9 s).
The Mac (fp32) gives 63.2% yes/no balanced and 90.5% question typing; the Pi's int8 text model (cos 0.985 on
the Pi vs 0.999 on the Mac) costs ~1.5 / 2.4 points, within noise on 42 questions.
Caveats: only 5 categories have true labels in the COCO sample; 271-300 photos => about +/-6 points;
the 42 typing questions were labelled by hand for this test. EmbeddingGemma 2's 5-way score uses its table rows.
Example (`pi_ask.py --image cats.jpg`): "what is this" -> cat; "is this a dog" -> No, it looks like a cat;
"why is the cat here" was typed YESNO (should be REASON) and answered "Yes." (a question-typing error).

## Sample answers on the Pi (2026-12-06, `cd ~/pi && python3 pi_sample.py`, 7 held-out COCO photos, 42 questions)
Raw output: `results/pi_sample_answers.jsonl`. Correctness judged by looking at each photo (Claude), so treat as
a qualitative check, not a benchmark. Small branch: OBJECT 5/7 right (+1 reasonable: "pot" for a vase, which is
not in the table), COLOR 5/7 (+1 debatable), SCENE 3/7 (+1 partial), YESNO 14/14. Big-model questions: 5/7
routed to the big model; both "why ..." questions were typed YESNO and answered "Yes." (wrong route).
Agreement with ask.py on these 7 photos: objects 4/7 (+1 synonym sofa/couch), colours 3/7, scenes 3/7.
Time per question incl. the image: 1.0-1.7 s.

## EmbeddingGemma 2 itself in 8-bit on CPU (2026-12-06, `distill/eg_int8_speed.py`)
Text + vision, audio off (as in every run here): 439M parameters, 1,755 MB in fp32. Mac M5 CPU, 4 threads
(like the Pi's 4 cores), 4 COCO test photos, default 280 image tokens. Two runs (teacher cache was using the GPU).
| Setting | s per image (Mac CPU, 4 threads) | cos to fp32 | same top object |
|---|---|---|---|
| fp32 | 6.90 / 6.14 / 5.88 | 1 | 4/4 |
| torchao int8 weights + activations (dynamic) | 12.81 | 0.9992 | 4/4 |
| torchao int8 weights only | 6.41 | 0.9998 | 4/4 |
8-bit keeps the answers but is not faster with PyTorch on this ARM CPU (no fast int8 kernels; dynamic
activation quantisation is 2x slower). torch.ao quantize_dynamic broke the model's forward (Gemma code reads
`.weight.dtype`) and skipped 332 Linear layers. Size after torchao was not measured correctly by the
parameter count (tensor subclasses), so no size claim. Pi estimate (Mac->Pi ratio 13.8x measured for
MobileCLIP ONNX): ~80-95 s per image in fp32; the model also needs more RAM than the Pi has free (~390 MB).

### 4-bit (2026-12-06)
torchao `Int4WeightOnlyConfig` needs the `mslk` kernel library (not available for this CPU);
`Int8DynamicActivationInt4WeightConfig` is not in torchao 0.18. So no real 4-bit CPU kernels here (none for the
Pi either). Accuracy measured by rounding every Linear weight (332 layers, 289M weights) to symmetric
int-N per group of 128 and running in float (`distill/eg_int4_accuracy.py --n 12`, 12 COCO test photos):
| Weights | cos to fp32 | same object | same colour | same scene |
|---|---|---|---|---|
| int8 | 0.9999 | 12/12 | 11/12 | 12/12 |
| int4 | 0.9668 | 10/12 | 8/12 | 12/12 |
12 photos: rough. 4-bit would cut weight memory ~8x vs fp32 (the image path's Linear weights: ~1.16 GB fp32 ->
~0.15 GB int4) but not the ~1e12 operations per photo, so it does not change the ~80-95 s Pi estimate.

## KD: MobileCLIP2-S0 -> EmbeddingGemma 2 space, for the Pi (2026-12-06)
Teacher cache paused at 17,152 train photos (+ all 1,000 val, 1,000 test) to free the GPU. MobileCLIP features
(`clip/extract_features.py`, MPS, ~6 min for 2 x 21,837 photos). Heads trained with `distill/probe_features.py
--feat F --dim 768` on val (1,000 photos), same answer as ask.py:
| MobileCLIP features | head | objects | colours | scenes |
|---|---|---|---|---|
| crop, 1024 pre-projection | linear / MLP 1024 | 61.3 / 63.0% | 49.4 / 51.8% | 66.8 / 70.3% |
| squash, 1024 | linear / MLP | 59.8 / 62.5% | 49.3 / 50.5% | 66.7 / 71.2% |
| crop, 512 embedding | linear / MLP | 61.7 / 62.4% | 51.1 / 52.2% | 68.9 / 70.7% |
| squash, 512 | linear / MLP | 61.4 / 61.8% | 50.4 / 50.4% | 67.8 / 71.7% |
Chosen: crop + 512 embedding (what the Pi's ONNX model already outputs) + MLP 1024 (`distill/train_mclip_head.py`,
best epoch 22, val 63.5 / 50.2 / 69.8%). Saved as numpy `pi/eg_head.npz` (5.3 MB); the Pi runs it in numpy.
`clip/build_eg_bundle.py`: ask.py's table vectors, EmbeddingGemma 2 vectors for 397 yes/no words, student YESNO
margin 0.0225 (reproduces ask.py's yes/no on 86.4% of val questions), confidence gaps tau for 85% agreement on val:
objects 0.0160 (40% confident), colours 0.0180 (12%), scenes 0.0117 (59%). Low-confidence answers are spoken as
"I'm not sure. Maybe A, or B." (`--plain` turns this off).
Routing: keyword rules first (`pi/qrules.py`), text-model prototypes only as fallback; yes/no "things" longer than
3 words go to the big model.

### Before vs after on 300 held-out COCO test photos (`cd pi && python3 pi_eval.py`, run on the Mac; the Pi
gives identical image vectors, cos 1.0000, so accuracy carries over; Pi re-run pending, Pi was offline)
| | before (MobileCLIP alone) | after (+ KD head) | EmbeddingGemma 2 |
|---|---|---|---|
| same object as ask.py | 53.7% | 61.7% | |
| same colour as ask.py | 38.7% | 50.7% | |
| same scene as ask.py | 54.0% | 70.0% | |
| true labels, main object 5-way (271) | 45.4% | 48.0% | 50.9% |
| true labels, yes/no balanced | 63.2% | 59.2% | 60.1% |
| yes when present / no when absent | 40.7 / 85.8% | 21.2 / 97.3% | |
| confident answers: objects / colours / scenes | | 38 / 9 / 56% of photos, 84 / 96 / 88% same as ask.py | |
| question type, original 42 (exact / route) | 90.5 / 92.9% | 95.2 / 97.6% | |
| question type, fresh 42 written after the rules | 71.4 / 78.6% | 97.6 / 100% | |
The after-model copies ask.py, including its caution on yes/no (it rarely says yes, like ask.py).
7-photo sample (`pi_sample.py`, `results/pi_sample_answers_after.jsonl`): same answer as ask.py on 15/21
object/colour/scene questions (before 10/21; objects 7/7 vs 4/7); both "why ..." questions now go to the big model.
Latency on the Pi is expected to drop by the 360 ms text-model call for rule-typed questions (KD head ~1 ms);
to be measured when the Pi is back.

### 5 more held-out photos, 30 questions (2026-12-06, `cd pi && python3 sample_compare.py sample/teacher.npz`, Mac)
Kitchen/dining, bathroom, street with motorcycles, park chairs, bookshelf with teddy bear. Raw: `results/sample5_compare.jsonl`.
Judged by Claude looking at the photos (qualitative). Routing: all 5 READ/COUNT/REASON questions went to the big model,
all 25 others to the right small type. Object/colour/scene/yes-no answers judged right: before ~21/25, after ~23/25,
but after hedged ("I'm not sure, maybe A or B") on 10 of 15 object/colour/scene answers (first guess right in most).
Same answer as ask.py: object/colour/scene 10/15 before and after (top answer); yes/no 10/10 after vs 8/10 before.
Errors after: "is there a teddy bear" -> No (copies ask.py's caution); colour questions about a named object
("what colour are the chairs") get the whole picture's colour. Colours are the weakest type.

### Less hedging: confidence bar lowered from 85% to 70% agreement on val (2026-12-06)
`HF_HUB_OFFLINE=1 .venv-teacher/bin/python clip/build_eg_bundle.py --target 0.70`: tau objects 0.0033, colours
0.0081, scenes 0.0001. On the 300 test photos (`pi_eval.py`): the Pi states its answer plainly on 81% of objects
(67.5% of those same as ask.py), 31% of colours (73.1%), 99.3% of scenes (70.5%); before (85% bar) 38 / 9 / 56%.
On the 12 sample photos, "I'm not sure" answers fell from 21 of 36 object/colour/scene answers to 10 of 36
(9 of the 10 are colours). Raw: `results/pi_sample_answers_hedge70.jsonl`, `results/sample5_compare_hedge70.jsonl`.

### Routing v2: big model by default (2026-12-06, `pi/qrules.py`)
Test that exposed it: ball photo, 20 knowledge questions ("what sports could I play with it", "what is it made of",
"what brand is this", "who is winning", "is it expensive" ...) + 15 identity questions (`pi/knowledge_qs.py`).
Routing v1 kept 12 of the 20 knowledge questions on the Pi ("That looks like a football.").
v2: the small branch only takes a question if every word is an identity / colour / place word or a known object name
(table entries + yes/no vocabulary); yes/no only if the asked thing is a known object; everything else -> big model.
| Set | hard question kept on the Pi | easy question sent to big model (slower only) |
|---|---|---|
| ball 35 | 0 (v1: 12) | 0 |
| original 42 | 0 | 2 ("am I in a kitchen", "describe where I am") |
| fresh 42 | 0 | 1 ("is this an office or a kitchen") |
Question sets are hand-written (Claude); the ball set was written before the v2 rules, the others earlier.

### ask.py's own router and "unclear -> big model" (2026-12-06)
ask.py's router (EmbeddingGemma 2 question embedding -> nearest TYPE_EXAMPLES prototype,
`distill/askpy_router_test.py`, 17 ms/question on the Mac GPU), same hand-written sets:
| Set | ask.py exact type | hard kept on small branch | Pi rules v2 hard kept |
|---|---|---|---|
| original 42 | 97.6% | 1 ("what's the title of this book" -> OBJECT, conf 0.32) | 0 |
| fresh 42 | 97.6% | 0 | 0 |
| ball 35 | 74.3% | 7 (conf 0.19-0.43: made of, brand, who is winning, is it expensive ...) | 0 |
Unclear answers now go to the big model by default (`--hedge` restores "I'm not sure, maybe A or B"): gap below tau
(bar 70% agreement on val) for object/colour/scene, and |distance from the yes/no line| < 0.0060 for yes/no
(val: Pi keeps 90% of yes/no questions, 90% same as ask.py).
13 sample photos, 107 questions: answered on the Pi 63 (59%), big model by question type 32 (30%), big model because
the answer was unclear 12 (11%; 10 of them colours, plus "couch or sofa" and "is there a teddy bear", which was wrong
when answered on the Pi).

## Pi glasses server: phone question -> Pi webcam + small model -> answer or reroute (2026-12-06)
`pi/server.py` on the Pi 3B+ (stdlib HTTP, port 8000), Logitech C270 at 640x480, model = MobileCLIP2-S0 image fp32
+ distilled head (eg mode, same files as the laptop tests). Measured from the Mac over Wi-Fi, 13 questions:

| Step | fswebcam per question | OpenCV, webcam kept open |
|---|---|---|
| capture | 1,841-3,660 ms | 235-398 ms |
| image model (fp32, 4 threads) | 1,214-2,172 ms | 1,236-2,051 ms (median of standalone run: 1,245 ms) |
| total on Pi, answered on Pi | 3,108-5,884 ms | 1,547-2,518 ms |
| total on Pi, rerouted by type (image model skipped) | 2,334-2,442 ms | 248-277 ms |

- Image model alone (server stopped, 10 runs): median 1,245 ms, min 989, max 1,483. Earlier `pi_check.py` gave
  730 ms on this Pi. `vcgencmd get_throttled` = 0x50000 (under-voltage and throttling have occurred since boot), and
  the webcam dropped off USB once (dmesg: `device descriptor read/64, error -32`, then re-enumerated). Likely a
  weak power supply; not verified.
- Routing on the live webcam: COUNT / READ / REASON rerouted (with the frame) as designed. Answers on these
  frames not scored (no labels); the one frame we saved (curtains) was answered "curtain" for the yes/no.

## Router step 1: a trained question classifier replaces the keyword rules (2026-12-14)
Why: the keyword rules (`pi/qrules.py`, v2) were written while looking at our hand-written question sets. On
independent data they keep few questions and are not precise (table below). Asked by Ujwal: "build a small classifier".

**Data (weak labels, `distill/qclf_data.py`).** VQA v2 train / val questions (443,757 / 214,354; 150,489 / 80,754
unique strings after normalising) with their 10 human answers. Step 1 asks what KIND of answer a question wants, so:
OBJECT = what/which question whose majority answer is an object name the Pi knows (445 names: tables + yes/no
vocabulary); COLOR = majority answer starts with a colour; SCENE = where/room/place wording and the answer is a place;
YESNO = yes/no identity or existence check ("is this a X", "is there a X", <= 3-word thing); COUNT / READ by wording;
everything else REASON. Small-type labels need >= 4 of 10 annotators on the majority answer (else dropped).
Train label counts: REASON 89,266, YESNO 19,158, COUNT 14,002, OBJECT 13,405, COLOR 9,205, READ 4,642, SCENE 811.
Plus ask.py's 41 TYPE_EXAMPLES x 20 (no test question is among them).

**Model (`distill/train_qclf.py`, `pi/qclf.py`).** Binary n-gram features (unigrams, bigrams, first word, first two
words, length; contractions expanded; features seen >= 5 times: 22,288), L2-normalised -> multinomial logistic
regression (C 2, natural class frequencies, seed 0). Weights int8 with one scale per class: 156,023 parameters,
`pi/qclf.npz` 176 KB. Plain numpy on the Pi, 0.09 ms per question on the Mac (Pi not measured yet).
A small-branch type is returned only if its probability >= 0.55: the lowest threshold whose SMALL decisions are
>= 90% correct on VQA val (weak labels): precision 90.2%, recall 82.2%. VQA val 7-way accuracy: float 92.18%,
int8 92.19%.
Command: `.venv-teacher/bin/python distill/qclf_data.py && .venv-teacher/bin/python distill/train_qclf.py --model linear --target 0.90`

**What did not work (same data):** labels "answer is in the Pi's 159-object table" made step 1 send "what is this" to
the big model (VQA answers to it are often outside the table; that is step 2's job): 20/42 easy questions sent away.
Class-balanced weights pushed "what is it made of" to OBJECT (p 0.62). Labelling yes/no only when the thing is known
taught "is this a X" = REASON. 1-hidden-layer MLP (64, ReLU): int8 val acc 88.2%, 1,000 KB, no better on the hand sets.

### Rules vs classifier (route = SMALL only if step 1 gives a small type and, for yes/no, the thing is known)
| Router step 1 | VQA val: precision of SMALL | VQA val: recall of SMALL | VQA val: hard kept | knowledge kept, ball (of 20) | easy sent to phone, original 42 / fresh 42 / ball identity 15 |
|---|---|---|---|---|---|
| keyword rules v2 | 56.4% | 19.3% | 2,018 | 0 | 2 / 1 / 0 |
| **classifier (deployed)** | **84.5%** | **71.8%** | **1,776** | 1 ("what are they playing") | 9 / 7 / 1 |
| rules AND classifier | 90.4% | 15.8% | 227 | 0 | 9 / 7 / 1 |
| rules OR classifier | 74.0% | 75.2% | 3,567 | 1 | 2 / 1 / 0 |
VQA val: 80,754 questions, labels are weak (from answers), 67,231 of them not small after the yes/no check.
"Rules" without the text-model fallback (unmatched -> BIG). Hand sets: exact type original 42 76.2%, fresh 42 83.3%
(rules 95.2 / 97.6%); route 78.6 / 83.3% (rules 97.6 / 100%). The hand sets were written by us; the rules were written
against them, the classifier never saw them. Script: scratchpad comparison, same functions as `pi_common.route`.

### 107 sample questions, 13 photos (`cd pi && ../.venv-clip/bin/python router_split.py`, Mac; same models as the Pi)
| Step 1 | answered on Pi | big model by type | big model, unclear |
|---|---|---|---|
| keyword rules v2 (reproduces the earlier split) | 63 (59%) | 32 (30%) | 12 (11%) |
| classifier | 62 (58%) | 33 (31%) | 12 (11%) |
Differences: "what kind of place is this" and "what kind of ball is this" go to the phone (only slower);
"what are they playing" (ball photo) stays on the Pi and gets "That looks like a football." (wrong route).
`pi/pi_common.py` now uses the classifier when `qclf.npz` exists (`asker.typer = "rules"` restores the rules).
