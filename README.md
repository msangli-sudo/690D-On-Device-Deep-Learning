# MetaGlance: Offline Visual Question Answering for Smart Glasses

**ECE 690OD: Advanced On-Device Deep Learning, UMass Amherst (final project)**
[Ujwal Konanur Vinay](https://github.com/ujju0906) · [Mihir Sangli](https://github.com/msangli-sudo) · [Nibin Joseph](https://github.com/nibinvjoseph)

MetaGlance lets someone wearing camera glasses ask a spoken question about what they see ("what is this?",
"what colour is this shirt?", "what does this sign say?") and hear an answer, **with no internet and no cloud**.
Everything runs on two devices the user owns:

- **A Raspberry Pi 3B+ on the glasses** answers simple questions in about 2 seconds using a small distilled model.
- **An Android phone** runs a 4-bit vision-language model (VLM) through llama.cpp for everything else.

## Demo

[![MetaGlance demo: click to watch on YouTube](https://img.youtube.com/vi/gnYXhh2Gwpo/hqdefault.jpg)](https://youtube.com/shorts/gnYXhh2Gwpo)

*Click the image to watch the demo on YouTube.*

---

## How it works

```
 User ──voice──► Phone (speech-to-text)
                   │  question text only
                   ▼
            Raspberry Pi 3B+  ◄── webcam frame (640x480) from the glasses
            ┌─────────────────────────────────────────────────────┐
            │ Step 1  Question classifier (176 KB, int8)          │
            │         simple type? (object / colour / scene /     │──no──┐
            │         yes-no)                                     │      │
            │ Step 2  Distilled MobileCLIP2-S0 image model        │      │
            │         frame vs. answer table, top-2 gap ≥ τ ?     │──no──┤
            └───────────────────────┬─────────────────────────────┘      │
                         yes: answer│ (1.5–2.5 s)        reroute: frame + question
                                    ▼                                    ▼
                         Phone speaks the answer        Phone runs Qwen3-VL 4B (4-bit,
                                                        512 visual tokens), ~42 s to first word
```

The Pi answers only when **both** checks pass. Otherwise the question goes to the phone, because a confident wrong
answer is worse than a slow right one for a user who cannot see the scene.

## Results

| What | Result |
|---|---|
| Questions answered on the Pi (107 questions, 13 photos) | **58%**, in 1.5–2.5 s |
| Estimated mean wait, Pi + phone vs. phone only | **18.9 s** vs. 41.6 s (2.2× faster) |
| Question classifier vs. keyword rules (80,754 VQA v2 questions) | keeps **71.8%** of simple questions at **84.5%** precision (rules: 19.3% at 56.4%) |
| Distillation: agreement with the teacher (objects / colours / scenes) | 53.7 / 38.7 / 54.0% → **61.7 / 50.7 / 70.0%** |
| Gemma 3 4B compression | 8.62 GB → **3.08 GB**, same VizWiz score |
| Phone time to first token, Qwen3-VL 4B | 119.6 s → **41.6 s** with a 512-visual-token budget |

Full details, method and limitations are in the paper (`pi-small-model/paper/`).

## Repository layout

```
.
├── app/                      Android app (Kotlin + Jetpack Compose, JNI bridge to llama.cpp)
│   └── src/main/
│       ├── cpp/              llm_jni.cpp, CMakeLists.txt (builds llama + mtmd + ggml)
│       └── java/.../
│           ├── chat/         chat screen and view model (routing between Pi and local VLM)
│           ├── llm/          LlamaEngine, GGUF inspector
│           ├── remote/       PiClient: talks to the Pi server
│           └── voice/        speech-to-text and text-to-speech
├── gradle/, gradlew          Android build
└── pi-small-model/           Everything for the Pi tier
    ├── pi/                   Code that runs on the Raspberry Pi (server, router, models)
    ├── distill/              Training on a laptop: teacher cache, distillation, question classifier
    ├── clip/                 MobileCLIP2-S0 export to ONNX, quantization experiments, Pi bundle
    ├── tables/               Answer tables (159 objects, 19 colours, 30 scenes)
    ├── results/              Measured results (distill.md has every number and the command behind it)
    └── paper/                Paper (ICML-format LaTeX)
```

## Running it

### 1. Raspberry Pi (glasses)

Needs 64-bit Raspberry Pi OS and a USB webcam. See `pi-small-model/pi/README.md` for details.

```bash
# On your laptop: copy the Pi folder over
scp -r pi-small-model/pi <user>@<pi-hostname>.local:~/pi

# On the Pi: one-time setup, then start the server
bash ~/pi/setup_pi.sh
source ~/glance/bin/activate && pip install opencv-python-headless
bash ~/pi/start_server.sh          # serves http://<pi-ip>:8000
```

Endpoints:
- `POST /small_model` with `{"text": "what is in front of me"}` returns either
  `{"status": "answered", "answer": ...}` or `{"status": "reroute", "image_b64": ..., "reason": ...}`
- `GET /health`, `GET /frame.jpg` (what the camera sees)

Test from a laptop: `python3 pi-small-model/pi/phone_client.py --pi http://<pi-ip>:8000 -q "is this a chair"`

### 2. Android app (phone)

```bash
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp   # not committed
```

1. Open the project in Android Studio and build for an `arm64-v8a` phone (12 GB RAM recommended).
2. Copy a vision-language model to the phone: a `.gguf` language model and its `mmproj` vision projector,
   e.g. Qwen3-VL 4B Instruct Q4_K_M. Import both in the app.
3. In the app settings, set the Pi address (e.g. `http://192.168.1.50:8000`). Phone and Pi must be on the same network.
4. Tap the mic and ask a question.

The 512-visual-token budget is set in the model file, not in code: write `image_max_pixels = 524288`
(512 × 16² × 2²) into the `mmproj` GGUF header.

### 3. Re-training the Pi models (optional, laptop)

```bash
cd pi-small-model
python distill/teacher_cache.py        # teacher (EmbeddingGemma 2) vectors for COCO photos
python distill/embed_tables.py         # answer tables in the teacher's text space
python distill/train_mclip_head.py     # distil MobileCLIP2-S0 into the teacher space
python clip/build_pi_bundle.py         # package head + tables for the Pi
python distill/qclf_data.py            # weak labels from VQA v2 (downloads to data/vqa)
python distill/train_qclf.py --model linear --target 0.90   # question classifier → pi/qclf.npz
```

Data (COCO sample, VQA v2), caches and large model files are not committed.

## On-device techniques used

- **Knowledge distillation:** a frozen MobileCLIP2-S0 image tower with a learned head, trained so its output matches a
  440M-parameter EmbeddingGemma teacher that is too large for the Pi.
- **Adaptive inference / cascades:** a two-step router that keeps simple questions on the Pi and sends the rest to the phone.
- **Quantization:** int8 question classifier; int8 / mixed-precision experiments for MobileCLIP2 on the Pi; 13
  llama.cpp quantizations of Gemma 3 4B (2–16 bit).
- **Token reduction:** a visual-token budget applied before the vision encoder, plus a FastV-style token-pruning
  implementation in llama.cpp (measured, not deployed).

## Known limitations

- Evaluations are small: 107 end-to-end questions on 13 photos, 300 test photos for distillation, and single-run phone timings.
- Rerouted questions still wait about 40 s for the first word.
- The app uses Android's built-in speech recognizer, which may need a network connection on some phones.
- Memory and energy use have not been measured.

## Acknowledgements

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp), [MobileCLIP2](https://github.com/apple/ml-mobileclip),
EmbeddingGemma, Qwen3-VL and Gemma 3, and the COCO and VQA v2 datasets.
