# CLAUDE.md: distil the Pi Zero image encoder on this MacBook

You are Claude Code on Ujwal's MacBook Air (M5, 24 GB unified memory, 1 TB SSD, macOS, fanless). Work inside
the Meta-Glance repo. Read this whole file before writing code. You may build and run everything in "Steps".
Stop and **ASK** Ujwal only where this file says ASK.

## 1. Goal

Ujwal's laptop pipeline (`ask.py`) answers easy questions by comparing an **EmbeddingGemma 2 image vector**
with **EmbeddingGemma 2 text vectors** of answer tables (`tables/objects.txt`, `colors.txt`, `scenes.txt`).

The final product cannot run EmbeddingGemma 2's vision tower on the glasses. The glasses carry an
**original Raspberry Pi Zero** (single-core ARMv6 at 1 GHz, no NEON, 512 MB). So we distil:

```
OFFLINE (this Mac)                                     RUNTIME (final product)
photos ─► EmbeddingGemma 2 vision (teacher) ─► cache    Pi Zero: frame 96x96 ─► int8 MobileNetV2 student ─► v (+9 cell vectors)
labels ─► EmbeddingGemma 2 text ─► answer tables        Phone:   v · answer tables, question typing, yes/no (same logic as ask.py)
cache + photos ─► train MobileNetV2 student ─► int8     Phone:   hard / low-confidence questions ─► Gemma 3n with the JPEG
```

The student never sees text. It learns to output the vector EmbeddingGemma 2 would give the same photo, so
its output can be compared with EmbeddingGemma 2 text vectors on the phone. **Success = the student picks the
same table answer as the teacher as often as possible, while running on the Pi Zero.**

### Hard rules (from Ujwal)

- Course project on **on-device inference**. Knowledge distillation, quantisation, pruning and adaptive
  inference must be done by us and measured. Not "just call a library".
- **Nothing runs on a laptop in the final product.** The Mac is only for training and testing.
- **Explain before big design changes.** To change the pipeline above (not just fix code), **ASK** first.
- Record every result with numbers in `results/distill.md`. Never claim a result you did not measure.

## 2. What exists

- `glance/encoders.py`: `EmbeddingGemma2` wrapper (sentence-transformers, float32, MPS, audio tower off).
  Use `.images()` for teacher image vectors and `.text(..., None)` with `"a photo of a {}"` for table rows,
  exactly as `ask.py` does. Do not change these prompts, or the tables stop matching.
- `experiments/patch_heatmap.py`: per-patch localisation. It was noisy (`results/heatmap.png`). The student's
  3x3 region head replaces it.
- `reference_student/` (Ujwal copies this in from the Smart Glance project folder
  `smart-glance/training/student/`): working Keras code from an earlier SigLIP teacher.
  - `teacher_cache.py`: full frame + 3x3 crops, saved in shards.
  - `distill.py`: MobileNetV2 student, global head + 3x3 region head, three losses.
  - `export.py`: full-int8 TFLite PTQ.
  - `evaluate.py`: zero-shot and agreement tests.

  Reuse their structure. Swap the SigLIP teacher for EmbeddingGemma 2. If the folder is missing, **ASK**.

## 3. Environments (two venvs, on purpose)

- `.venv-teacher`: `torch`, `sentence-transformers`, `transformers`, `pillow`, `numpy`. The teacher runs on
  **MPS**, float32 only (EmbeddingGemma 2 must not use float16).
- `.venv-student`: `tensorflow` (CPU is fine; try `tensorflow-metal` only if CPU training is too slow),
  `keras`, `numpy`, `pillow`. Training, int8 TFLite export and the TFLite interpreter run here.

The two venvs share data only through `.npz` / `.npy` files on disk. Python 3.11 or 3.12. Use `caffeinate -i`
for long runs and keep the Mac plugged in.

## 4. Steps

### Step 0: feasibility probe (do this first, then report)
1. Set up both venvs and print versions. Check that EmbeddingGemma 2 loads (Hugging Face login may be needed:
   **ASK** if it fails on access).
2. Time the teacher on MPS: 256 COCO-size photos at batch 8, 16 and 32. Report images per second and peak memory.
3. **Thermal check:** run the teacher for 10 minutes non-stop and log images per second each minute. This Air
   has no fan, so expect it to slow down. Use the throttled rate for estimates.
4. Time one student training epoch on 2,000 cached samples for MobileNetV2 alpha 0.35 at 96 px, and for
   0.5 at 128 px, on CPU.
5. Estimate total hours for steps 2 to 4 from the measured rates. Write `results/feasibility.md`.
   - If the teacher cache would take more than 6 hours, **ASK** before starting. Fallbacks: fewer photos,
     crops for fewer photos, or the cache on Colab.

### Step 1: data
- Training photos: the fast.ai `coco_sample` (about 21.8k indoor COCO photos). Download and unpack it under
  `data/` (git-ignored).
- **Glasses-domain photos:** write `tools/capture.py` to save about 1 webcam frame per second while Ujwal walks
  around. Aim for at least 500 frames. Keep 150 as a held-out test set. **ASK** Ujwal to run it, because it
  needs him.
- Evaluation: Caltech-101 (10 photos per class, never trained on).

### Step 2: teacher check (one decision for Ujwal)
Zero-shot on Caltech-101 with `"a photo of a {class}"`. Compare EmbeddingGemma 2 against SigLIP 2 B/16-256
(`google/siglip2-base-patch16-256` through `transformers`). Report top-1, top-5 and images per second for both.
**ASK** which teacher to use. The default is EmbeddingGemma 2 unless SigLIP 2 is more than 5 points better.
Everything below assumes EmbeddingGemma 2.

### Step 3: teacher cache (`distill/teacher_cache.py`)
- For each training photo, save:
  - the **full-frame** teacher vector;
  - **2 augmented views** (random resized crop of 0.6 to 1.0 of the area, horizontal flip, colour jitter, mild
    blur). Save each augmented image itself, already resized to 96 and 128 px, so the student sees exactly
    the pixels the teacher saw. Re-augmenting at train time would break the targets.
- **3x3 crop vectors** for 5,000 photos. Use the cell order from `reference_student/teacher_cache.py`
  (row-major, 4 = centre).
- Store 768-d float16 in shards, resumable. If a shard file exists, skip it.
- Embed the answer tables (objects, colours, scenes) and the Caltech-101 class names with EmbeddingGemma 2
  text. Save them in `distill/tables/*.npy`.

### Step 4: student (`distill/train.py`, adapted from `reference_student/distill.py`)
- Keras MobileNetV2 with ImageNet weights, `alpha` 0.35 (96 px) and 0.5 (128 px). Global average pool →
  Dense to D, plus the 3x3 region head as in `distill.py`.
- **D = 256:** use the first 256 Matryoshka dimensions of the teacher vectors and table rows, each
  re-normalised. Also train one D = 768 run to measure what the truncation costs.
- Loss (global) = (1 − cos(s, t)) + λ1 · KL( softmax(τ·t·Eᵀ) ‖ softmax(τ·s·Eᵀ) ), where E is the objects table.
  Keep the softmax, because `ask.py` picks the argmax. Start with τ = 50, λ1 = 1.
- Loss (regions) = mean over cells of (1 − cos), only for photos with crop targets.
- AdamW, cosine schedule, about 30 epochs. Keep the best epoch by validation top-1 agreement.
- **Baseline:** the same network with the backbone frozen (heads only). Also the untrained random-projection
  baseline, so the slide shows what distillation added.

### Step 5: int8 export (`distill/export.py`)
- Full-integer PTQ with uint8 input and 200 calibration frames (glasses frames if available).
- Report: file size, float-vs-int8 cosine, and the int8 interpreter time on the Mac with 1 thread (only a
  rough reference; the Pi is far slower).
- If int8 loses more than 2 points of top-1 agreement, try QAT and report both.

### Step 6: evaluation (`distill/evaluate.py`), all on held-out photos
For teacher, each student (float and int8) and the baselines:
1. Mean cosine(student, teacher) on full frames.
2. **Top-1 agreement** with the teacher on the objects, colours and scenes tables.
3. Caltech-101 zero-shot top-1 and top-5.
4. Left / centre / right: for photos with crops, does the highest-scoring cell column match the teacher's?
5. **`ask.py` end to end:** write `distill/ask_student.py`, which is `ask.py` with `enc.images()` replaced by
   the int8 student. Run 50 held-out frames × the example questions of each SMALL type. Report the share of
   answers equal to the teacher's, per type. Refit the YESNO margin (now 0.02) for the student on validation
   frames and report the value.
6. Accuracy against compute: one table with params, multiply-adds, int8 KB and agreement per student.

Write everything to `results/distill.md` as tables, with the command that produced each number.

### Step 7: hand-off for the Pi
- `pi/reference.npz`: 20 test images (uint8, 96x96x3) and the Mac's int8 outputs for them.
- `pi/pi_check.py`: runs the `.tflite` on the Pi and prints the max difference from the reference (expect
  ≤ 1 quantisation step) and median / p90 latency over 100 runs.
- There is no official TFLite wheel for armv6l. Write `pi/README.md` with the options and do not try to solve
  it here: build the TFLite C++ library on the Pi, or use TFLite Micro for Linux.

### Optional step 8 (only after step 6 passes): phone student
Distil the same cache into MobileCLIP2-S0's image tower (PyTorch, `apple/MobileCLIP2-S0`, 11.4M params) with a
512 → D projection, at 256 px. It is a candidate replacement for EmbeddingGemma 2 vision on the phone. Then try
it as a middle teacher for the Pi student. **ASK** before starting.

## 5. Practical notes

- Don't commit data, caches or models. Add them to `.gitignore`.
- Make every long script resumable and print progress with images per second.
- Set seeds and log hyperparameters in each run's `meta.json`.
- If MPS throws an unsupported-op error, fall back to CPU for that op (`PYTORCH_ENABLE_MPS_FALLBACK=1`) and say so.
- After each step, append a short entry to `results/distill.md`: what ran, the time it took, the numbers and
  any problem.
