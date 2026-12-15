# Timing MobileCLIP2-S0 on the Raspberry Pi 3B+

## 1. Which OS is on the Pi?
On the Pi (keyboard + screen, or `ssh pi@<pi-address>`), run:

```sh
uname -m                  # aarch64 = 64-bit (good). armv7l = 32-bit (needs reinstall, see below)
cat /etc/os-release | head -2
```

### If it says `armv7l` (32-bit) or you are unsure: install 64-bit Raspberry Pi OS Lite
1. On your Mac, install **Raspberry Pi Imager** (raspberrypi.com/software).
2. Choose device **Raspberry Pi 3**, OS **Raspberry Pi OS (other) -> Raspberry Pi OS Lite (64-bit)**.
3. In the settings (gear / "Edit settings"): set a username and password, your Wi-Fi, and **enable SSH**.
4. Write it to the SD card (this erases the card), put it in the Pi, power on, wait ~2 minutes.
5. From the Mac: `ssh <username>@<hostname>.local`

## 2. Set up (on the Pi, once)
```sh
sudo apt update && sudo apt install -y python3-venv
python3 -m venv ~/glance && source ~/glance/bin/activate
pip install onnxruntime numpy
```

## 3. Copy this folder to the Pi (from the Mac)
```sh
scp -r pi <username>@<hostname>.local:~/pi
```
Files: `pi_check.py`, `reference.npz` (5 test frames + the Mac's answers), and the models:
- `image_fp32.onnx` (45.5 MB): MobileCLIP2-S0 image model, full precision
- `image_int8_mixed.onnx` (20.9 MB): first 8-bit attempt (changes ~1/3 of answers, still being fixed)
- `text_int8.onnx` (64 MB): text model, 8-bit (matches full precision, cos 0.999)
- `qclf.py` + `qclf.npz` (176 KB): our int8 question classifier, router step 1 (`distill/train_qclf.py`). Without
  `qclf.npz` the Pi falls back to the keyword rules (`qrules.py`).

## 4. Run
```sh
source ~/glance/bin/activate && cd ~/pi && python3 pi_check.py
```
Paste the whole output back to Claude. It shows the OS, temperature, and per model: median and p90 time with
4 threads and 1 thread, and whether the output matches the Mac (cos close to 1.0000).
Tip: the Pi 3B+ slows down when hot; a heatsink or small fan helps for steady numbers.

## 5. Glasses server (phone -> Pi): `server.py`
The phone sends the question; the Pi grabs a webcam frame and runs the small model
(MobileCLIP2-S0 image model + our distilled head -> ask.py's EmbeddingGemma 2 answer tables).
```sh
bash ~/pi/start_server.sh            # http://<pi>:8000, webcam kept open with OpenCV; log in ~/pi/server.out
bash ~/pi/stop_server.sh
```
- `POST /small_model` `{"text": "what is in front of me"}` (or `GET /small_model?text=...`)
  - `"status": "answered"` + `"answer"`: speak it.
  - `"status": "reroute"` + `"image_b64"` (the JPEG frame), `"reason"`, `"hint"`: send to Gemma on the phone.
  - `"status": "error"` (HTTP 500, e.g. webcam gone): the phone should use the big model with its own camera.
- `GET /health`, `GET /frame.jpg` (last frame: check what the camera sees).
- Optional `--token X` (or env `GLANCE_TOKEN`): then every request needs header `X-Token: X`.
- Test from a laptop: `python3 phone_client.py --pi http://<pi>:8000 -q "is this a chair"`
Needs `pip install opencv-python-headless` in `~/glance` (falls back to `fswebcam`, ~2-4 s per frame).
