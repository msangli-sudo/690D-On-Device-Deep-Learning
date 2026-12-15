# MetaGlance workshop paper: what changed and why

Source: `paper/metaglance_paper.tex` (IEEEtran, rebuilt from the PDF because no .tex was found).
Not compiled here (no TeX on this Mac). Paste it into Overleaf with the IEEE conference template.
Pi-side numbers come from `results/distill.md` and `results/eg_bundle_val.json`. Phone-side numbers are copied
from the PDF unchanged: the GitHub repo holds only the Android app, not the quantisation, resize or pruning code.

## Errors fixed (the PDF said something our logs contradict)
| Where | PDF said | Correct (source) |
|---|---|---|
| §IV-A, §VIII | tables hold 25 colours, 70 scenes | **19 colours, 30 scenes** (distill.md, slides) |
| Abstract, §I, A7, Table V | "0 of 35 hard questions kept" | The ball set has 35 questions, of which **20** need knowledge; 0 of 20 kept (v2), 12 (v1), 7 (teacher-embedding router). Source: `pi/knowledge_qs.py` |
| §IV-D, Table I, A5 | 53.7% = "head without the KD ranking loss" | 53.7% = **MobileCLIP zero-shot** (its own text tower, no head at all). No "head without KL" run exists |
| §IV-D | 18.1 → 25.1 → 41.2 → 53.7 → 61.7 as one series | First three are MobileNetV2 on **validation** with 5,120 photos; last two are **test**. Now split into Table II and Table III |
| §IV-D | 224 px is "the student's input size" | Student input is a **256 px centre crop** (`pi/pi_common.py: frame_256`) |
| §IV-A | "a small text classifier" | It is **keyword rules** (`pi/qrules.py`) with a nearest-prototype fallback using the MobileCLIP text encoder. Nothing is trained, so calling it a classifier overstates it |
| A7 | "Embedding-based" sounds like a step we took | It is ask.py's EmbeddingGemma 2 prototype router, used as a **comparison**. The order was v1 rules → v2 rules |
| Abstract | "On 107 questions … none of the hard questions were kept" | The 107-question split and the hard-question test are **different sets**. Now stated separately |
| §V-B | 87.5 s vs. 79.6 s (Fig. 4, Table V) with no explanation | Added a note that these are two single runs on the same photo |

## Added (Pi side, all measured)
- How the router really works: all-words-known rule, the 3-word yes/no check, the yes/no rule (δ = 0.0225, matches the teacher 86.4%), the unclear band (0.006: keeps 90%, 90% agree).
- Why the teacher can't run on the Pi: 439M params, 1,755 MB fp32, 5.9–6.9 s per image on Mac CPU, ×13.8 ≈ 80–95 s on the Pi. Int8/int4 study (int8 not faster; int4 cos 0.967).
- **Table I (new):** the teacher's accuracy ceiling at 224/128/96 px, plus the tight-scores finding (median gap 0.012).
- **Table II (new):** student design study, MobileNetV2 ×5 vs. MobileCLIP heads. Includes the "frozen beats fine-tune" finding, the colour weakness, the collapse failure, and the majority baseline.
- Head training details: standardisation, AdamW 1e-3/1e-4, batch 128, 40 epochs, best epoch 22, seed 0.
- **Table III:** KD results, plus the true-label 5-way and yes/no balanced rows and the yes-bias numbers.
- **Table IV (new):** confidence thresholds, coverage vs. agreement at the 85% and 70% targets, and the deployed τ values.
- **Table V (new):** int8 PTQ sweep of MobileCLIP (cos 0.12 → 0.83) and the per-layer cause.
- **Table VI (new):** Pi latency breakdown (fswebcam vs. OpenCV, 730 vs. 1,245 ms, under-voltage).
- **Table IX (new):** router step 1 on all three question sets. Ablations A6, A8, A9, A10 updated.
- Qualitative check on 7 photos (objects 7/7 vs. 4/7).

## Added (phone side, from the GitHub repo)
- App details: Kotlin + JNI bridge to llama.cpp (llama + mtmd), CPU only, all ARM CPU variants built and the best picked at runtime, 4 threads on 8+ core phones, 4,096-token context, 512 batch, single native thread, GGUF header check to tell model from mmproj, sentence-chunked streaming TTS, new question cancels the old one, Pi frames decoded to ≤1,024 px.
- Pi API: `POST /small_model`, `answered` / `reroute` / `error`, `GET /frame.jpg`.
- **New observation:** a 640×480 webcam frame is 307,200 px, already under the 524,288 px budget, so it gives about 300 visual tokens (test photo: 494). Rerouted Pi questions should take less than 41.6 s. This is **not measured**, and the paper says so.

## Please check before submitting
1. **Chat template in the repo is Gemma's.** `app/src/main/cpp/llm_jni.cpp` hard-codes `<start_of_turn>user … <end_of_turn>` and Gemma's sampling (temp 1.0, top-k 64, top-p 0.95). Qwen3-VL uses ChatML (`<|im_start|>`). Either the pushed repo is older than the Qwen build, or Qwen runs with the wrong template. Mihir/Nibin should confirm, and push the Qwen version if it exists.
2. **"Earlier student peaked at 249 MB"**: I found no log of this measurement. It is commented out in the .tex; re-add it only with its source.
3. **Offline speech-to-text**: the app uses Android `SpeechRecognizer` without asking for offline mode, and it has a "network error" path. The paper now says "offline" depends on an on-device recogniser. Consider adding `EXTRA_PREFER_OFFLINE`.
4. The Pi server supports `--token`, but the app never sends `X-Token`. This is noted as a limitation.
5. The paper is now about 8–9 pages. If the workshop has a page limit, cut Table V (int8 sweep) and Table IX (router sets) first.

## Update 2026-12-14: trained question classifier (router step 1)
The keyword rules were replaced by a trained classifier. The paper now describes it in a new §IV-B with a new table
(Table `tab:qclf`). The old router-sets table was folded into it. Code: `distill/qclf_data.py`,
`distill/train_qclf.py`, `pi/qclf.py`, `pi/qclf.npz`, `pi/router_split.py`. Numbers are in `results/distill.md`.
- The abstract, contributions, Fig. 2, ablations (A9–A11), end-to-end split, Eq. 4, the comparison table,
  limitations and conclusion are all updated.
- New split: **58 / 31 / 11%**, replacing 59 / 30 / 11 (the rules split was re-run and reproduced exactly).
  Wait estimate **18.9 s**, replacing 18.5 s.
- Honest trade-off, stated in the paper: on 80k VQA questions the classifier is much better (recall 71.8% vs. 19.3%,
  precision 84.5% vs. 56.4%). On our own hand-written sets it sends more easy questions to the phone and keeps
  1 of 20 knowledge questions ("what are they playing").
- New references: fastText (Joulin 2017), Snorkel (Ratner 2017), VQA v2 (Goyal 2017).
- Copy `pi/qclf.py` and `pi/qclf.npz` to the Pi. Without `qclf.npz` it falls back to the rules.
