#!/bin/bash
# One-time setup on the Pi: a venv with onnxruntime, numpy, pillow, regex, ftfy. Prints system info.
set -e
tr -d '\000' < /proc/device-tree/model; echo
echo "arch $(uname -m), $(nproc) cores, $(python3 --version)"
free -m | head -2
df -h / | tail -1
command -v vcgencmd >/dev/null && vcgencmd measure_temp || true
if [ ! -d ~/glance ]; then python3 -m venv ~/glance; fi
source ~/glance/bin/activate
pip install --quiet --upgrade pip
pip install --quiet onnxruntime numpy pillow regex ftfy
python -c "import onnxruntime, numpy, PIL, regex; print('onnxruntime', onnxruntime.__version__, 'numpy', numpy.__version__, 'pillow', PIL.__version__)"
