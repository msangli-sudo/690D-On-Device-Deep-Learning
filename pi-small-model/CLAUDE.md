# CLAUDE.md: Smart Glance laptop pipeline (EmbeddingGemma 2 + Gemma E2B)

Instructions for Claude Code on Ujwal's laptop (macOS). Read all of this before writing code. You have the
go-ahead to build everything in "Build steps": write the scripts, run them, fix what breaks, and record
results. Stop and ask Ujwal only where this file says **ASK**.

## 1. What we are building

A smart-glasses assistant: **camera frame + question in, spoken answer out.** For the mid-project demo the
laptop webcam stands in for the camera, and the laptop stands in for the Android phone.

```
 camera frame ──► EmbeddingGemma 2 vision ──► image vector v ─┐
                                                               ├─► answer adapter ─► best answer + confidence
 question ─────► EmbeddingGemma 2 text ─────► question vector q ┤        (SMALL branch)          │
                                                               │                    confidence ≥ τ[type]? ──yes──► template answer ──► speak
                                                               └─► question-type head                    │ no
                                                                    OBJECT / YESNO / COLOR / SCENE ──► SMALL branch
                                                                    COUNT / READ / REASON ──────────────────────────► Gemma E2B (thinking) ──► speak
```

- **Small branch:** EmbeddingGemma 2 (frozen) plus small heads **we train**. It *picks* an answer from a
  table of candidate answers. It never writes free text.
- **Big branch:** Gemma E2B with thinking gets the frame, the question and the small branch's best guess.
- **Two checks decide the route:** first the question type, then, inside the small branch, whether the
  answer's confidence clears a per-type threshold τ. A low score falls back to Gemma.

### Hard rules (from Ujwal; don't break them)

- **Course project on on-device deep learning.** It must visibly use **quantisation, pruning, knowledge
  distillation and adaptive inference**, applied by us. Training heads, calibrating, quantising and
  measuring is the point. "Just calling a library" is not enough.
- **Nothing runs on a laptop in the final product.** The final runtime is the Android phone. The laptop is
  only a stand-in for the demo, and for training. Don't design laptop-only runtime parts.
- **No cloud inference.** Everything runs locally.
- **The answer is spoken aloud.** On macOS use the built-in `say` command.
- **Explain before big design changes.** If you want to change the pipeline above (not just fix code), **ASK**
  first and say why.

## 2. What already exists in this folder

| File | What it is | Status |
|---|---|---|
| `glance/qtypes.py` | Question types and the weak-labelling rules that turn VQA v2 questions into the 7 types | **Tested** on VQA v2 (see counts below) |
| `01_get_vqa.py` | Downloads the VQA v2 JSON (about 60 MB), labels questions, samples photos, downloads **only those** COCO photos | **Tested** with local photos (`--coco-local`); the download path is untested |
| `glance/encoders.py` | `EmbeddingGemma2` wrapper (sentence-transformers) + `SigLIP` stand-in with the same interface | **Untested with EmbeddingGemma 2**: the image-input format is a guess, check it first (step 0) |
| `tables/objects.txt`, `colors.txt`, `scenes.txt` | Candidate answers: 687 objects (Open Images + COCO + everyday items), 21 colours, 58 scenes | Done |

Label counts from a test run (3,000 train photos, 800 val photos):
train 16,289 questions = OBJECT 3,200 · YESNO 5,368 · COLOR 1,659 · SCENE 263 · COUNT 1,861 · READ 517 · REASON 3,421.
SCENE is small. If its results are noisy, say so in the results rather than over-fitting it.

Elsewhere in the repo (read only if needed): `../training/intent/vqa/gold_vqa.csv` and `gold_spoken.csv` are
hand-labelled test sets (labels IDENTIFY / VERIFY / REASON). `../training/intent/tiny/` holds a 16 KB int8
hashed-word question scorer, which is a good baseline against the EmbeddingGemma text head.
`../training/compression/results.md` has the earlier quantisation, pruning and KD results for the slides.

## 3. Setup (macOS)

```sh
cd pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -U torch sentence-transformers transformers pillow numpy scikit-learn matplotlib opencv-python requests
huggingface-cli login            # ASK Ujwal to run this if a token is needed; never handle Ujwal's token
```

- **EmbeddingGemma 2:** `google/embeddinggemma-2` on Hugging Face (Apache 2.0, released 2026-10-06; 740M =
  270M text + 170M vision + 300M audio). Load with `config_kwargs={"audio_config": None}` (text + vision,
  about 440M). The model card says use bfloat16 or float32, **never float16**.
  Text prefixes from the card: question = `task: question answering | query: {q}`; classification =
  `task: classification | query: {x}`. Re-normalise after Matryoshka truncation (768 / 512 / 256 / 128).
  Apple-silicon builds exist: `mlx-community/embeddinggemma-2-8bit`, `-4bit`, `-bf16`. These are useful for
  the quantisation experiment (step 7).
- **Gemma E2B for the big branch** runs through **Ollama** (`brew install ollama`, `ollama serve`). Find the
  current Gemma E2B tag that takes images, and check whether it supports thinking: look in the Ollama library
  and run `ollama show <tag>`. `gemma3n:e2b` is a known fallback without thinking. Write the tag you used into
  `results/RESULTS.md`. Use the HTTP API `POST http://localhost:11434/api/chat` with `images: [base64 jpeg]`
  and `"think": true` when the model supports it.
- **ASK** before any single download over 5 GB.

## 4. Build steps (in order; each ends with a check)

Put shared code in `glance/`, scripts as numbered files, outputs in `data/` (git-ignored), trained heads in
`models/`, and numbers and plots in `results/`. Seed everything (`seed=0`). Every script prints what it did
and how long it took.

### Step 0: `check_encoder.py`, prove EmbeddingGemma 2 works (do this first)

1. Load `glance.encoders.load("embeddinggemma")`. Embed 3 photos and print which image-input style worked
   (`_image_style`). If none works, read the model card's multimodal example and fix
   `EmbeddingGemma2.images()`. Keep all three styles' errors in the message.
2. Zero-shot sanity test: download `https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz`,
   take 20 photos per class (daisy, dandelion, roses, sunflowers, tulips), and classify each by cosine with
   the text embeddings of the class names. Try three answer templates: `a photo of a {}`,
   `task: classification | query: a photo of a {}`, and plain `{}`. Keep the best in `EmbeddingGemma2.ANSWER`.
3. **Check:** best template ≥ 85% (our SigLIP B/16 gets 98.7% on the same task). Time per image on MPS and
   CPU. Write `results/encoder_check.md`. If it's below 60%, something is wrong with the input, so **ASK**
   before continuing.

### Step 1: data

```sh
python 01_get_vqa.py --train-images 4000 --val-images 1000      # about 5k photos, about 0.8 GB
```
**Check:** `data/train.jsonl` and `data/val.jsonl` exist, all 7 types have rows, and the photos open.

### Step 2: `02_embed.py`, embed once and cache (the slow part)

- Unique photos → `img[N,768]`. Questions with the question prefix → `q[M,768]`.
- **Answer table, one shared list with a type tag per answer:**
  - OBJECT: `data/words.json["object"]` plus every OBJECT training answer seen 3 or more times.
  - COLOR: `tables/colors.txt` plus COLOR training answers seen 3 or more times.
  - SCENE: `data/words.json["scene"]` plus SCENE training answers seen 3 or more times.
  - YESNO: `yes`, `no`.

  Embed each answer with its type's template (`EmbeddingGemma2.ANSWER[type]`).
- Also embed, for each YESNO question, a **statement** made from it ("is this a banana" → "a photo of a
  banana": drop the leading is/are/does + this/that/there, keep the rest). It's used by the zero-shot baseline.
- Save `data/emb_<backend>_<dim>.npz` (float16 is fine), keyed so steps 3 and 4 never re-run the encoder.
  Make it resumable: write per-chunk files, skip done chunks.

### Step 3: `03_train.py`, the heads we train

**(a) Question-type head:** input `q` (768), output 7 types. Train a logistic regression and a 1-hidden-layer
MLP (256, GELU, dropout 0.2), with class-weighted cross-entropy and AdamW. Keep whichever is better on val.
Report:
- 7-way accuracy and the confusion matrix;
- **route accuracy** (SMALL vs BIG);
- the same on `../training/intent/vqa/gold_spoken.csv`, mapping IDENTIFY/VERIFY → SMALL and REASON → BIG.
  Note the caveat that gold labels colour questions as REASON.

Baseline: the 16 KB hashed-word scorer's 3-way route on the same gold set (see `../training/intent/tiny/`).

**(b) Answer adapter** (the core trained part):
```
z = normalize( MLP([v, q, v*q]) + v )        # MLP: 2304 → 1024 → 768, GELU, dropout 0.2; residual on the image
logits = exp(s) * z @ A_type.T                # A = frozen answer embeddings of the question's type; s learned, init log(20)
loss = soft cross-entropy against VQA scores   # target ∝ answers{a: score}, restricted to answers in the table
```
- Mask the logits to the **gold type's** answers when training, and to the **predicted type's** answers at
  test time.
- Questions whose answers aren't in the table: keep them for evaluation (they count as wrong), drop them
  from training.
- AdamW, lr 1e-3, weight decay 1e-4, batch 256, about 20 epochs, early stopping on val loss (hold out 10%
  of train for that, not val).

**Zero-shot baseline (no training):**
- OBJECT / COLOR / SCENE: the answer is argmax cos(v, A_type).
- YESNO: "yes" if cos(v, statement) ≥ max over OBJECT answers of cos(v, a) − δ, with δ fitted on train.

**Check:** report **VQA accuracy per small type, zero-shot vs adapter**, in `results/RESULTS.md`. The adapter
should beat zero-shot. If it doesn't, look for leakage or masking bugs before tuning.

### Step 4: `04_calibrate.py`, the threshold, with a real metric

- On **val**, for each small type: confidence = max softmax probability within the type's answers (fit a
  temperature on the held-out 10% first).
- Plot the **risk-coverage curve**: x = share answered by the small branch, y = error (1 − VQA accuracy)
  among those. Report **AURC**.
- Choose **τ[type]** = the lowest threshold whose error stays ≤ the target (default 10%, set by
  `--target-risk`). Save `models/thresholds.json`. Plot `results/risk_coverage.png`, which is a slide.
- System table on val:
  - % routed SMALL by the type head;
  - % answered by the small branch after τ;
  - accuracy of those answers;
  - % that go to Gemma.

  Compare against two baselines: "always Gemma" and the old router (40% answered locally at 92% precision,
  flower classifier, threshold 0.7).

### Step 5: `05_gemma_eval.py` (optional but valuable), measure the big branch

Run Gemma E2B through Ollama on 100 val questions (stratified by type, seed 0) with thinking on, and on 30
with thinking off. Record VQA accuracy (normalise answers: lowercase, strip punctuation and articles, map
number words to digits) and latency (time to first token, total). This gives **full-system accuracy and
average latency vs "always Gemma"**, the headline adaptive-inference number.

### Step 6: `demo.py`, the mid-project demo

- OpenCV webcam preview window. The user types a question in the terminal (optional `--voice`: on-device
  speech-to-text, e.g. whisper.cpp or faster-whisper, if Ujwal asks).
- On Enter: grab the frame → type head → small branch (answer + confidence vs τ) or Gemma. **Speak** with
  `say`. Print and overlay:
  - type probabilities;
  - the branch taken;
  - confidence vs τ;
  - per-stage latency (encode image, encode question, heads, Gemma).
- Templates:
  - OBJECT "That looks like a {a}."
  - YESNO "Yes." / "No, it looks like a {top object}."
  - COLOR "It's {a}."
  - SCENE "Looks like a {a}."
- Gemma prompt: you are a smart-glasses assistant; the image is what the wearer sees; a small model guessed
  "{best answer}" (may be wrong); answer in one or two short spoken sentences.
- `--image path.jpg` runs one photo without the webcam (for the backup video and tests).
- Log every query to `results/demo_log.csv`.
- **Check:** "what is this?" on a mug → small branch, under 0.5 s on the laptop. "Why is this here?" → Gemma.

### Step 7: course-concept experiments (after the demo works)

Each one becomes a row in `results/RESULTS.md`, with numbers measured on the same val set.

1. **Quantisation:**
   - Int8 the heads (`torch.ao.quantization.quantize_dynamic`), and report size and accuracy.
   - EmbeddingGemma 2 at 8-bit and 4-bit through the MLX builds, and report small-branch accuracy, latency
     and RAM vs bf16/fp32.
2. **Matryoshka 768 / 512 / 256 / 128:** accuracy of both heads at each size. Be honest in the write-up:
   truncation saves storage and comparison cost, not encoder compute.
3. **Pruning:** magnitude-prune the adapter MLP at 50% and 75% (`torch.nn.utils.prune`) and report accuracy.
4. **Distillation:** fine-tune the type head with Gemma's labels on 200 unlabelled spoken-style questions,
   *or* (bigger) distil EmbeddingGemma's image vectors into a MobileNetV2 for the glasses.
   **ASK** which one Ujwal wants.
5. **Adaptive inference:** the router itself (step 4), plus scene-change gating (re-encode the frame only
   when it has changed; measure how many encoder calls this saves in a 2-minute webcam session).

## 5. Results file for the slides

`results/RESULTS.md` should contain:

- the encoder check;
- question-type head accuracy (with the confusion matrix);
- per-type small-branch accuracy, zero-shot vs adapter;
- the risk-coverage plot and the chosen τ;
- the system table (local share, accuracy, latency vs always-Gemma);
- the step 7 table.

Put the model tags, versions and seeds at the top. Under 2 points of difference on fewer than 1,000
questions is noise, so say so when it applies.

## 6. Known unknowns: verify, don't assume

- The exact image-input format for EmbeddingGemma 2 in sentence-transformers (step 0 finds it).
- Which answer template works best (step 0 picks it).
- Whether MPS handles bfloat16 for this model (the wrapper uses float32 on MPS).
- The Ollama tag for a Gemma E2B with vision and thinking.
- How the 191 MB (text) / 567 MB (all encoders) RAM figures from Google's release hold up on the laptop.

## 7. Background docs

- Design (router training, related work): https://claude.ai/artifact/27hnCJkbze7Lt8qxkt3osK
- Prior work on CLIP/SigLIP distillation: https://claude.ai/artifact/TXpxkwtWUAXZ8omzeqDm3N
- Mid-project outline: https://claude.ai/artifact/1hf9VXJgDFw5Eu6KaqYtPa
