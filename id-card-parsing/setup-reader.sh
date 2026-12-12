#!/usr/bin/env bash
# Bootstrap an isolated CPU reader without changing the training environment.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.11 .venv
fi
python=.venv/bin/python
"$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else "Use Python 3.11 in id-card-parsing/.venv")'
# PaddleX needs the contrib wheel. Both OpenCV distributions would install cv2.
set --
if [[ "$(uname -s)" == Linux ]]; then
    set -- --torch-backend cpu
fi
printf 'opencv-python\n' | uv pip install --python "$python" --excludes - \
    -r requirements.txt ultralytics==8.4.235 "$@"
unzip -n models/lizard_id_card_yolo11m_obb.zip best.pt -d models/yolo11m_obb
"$python" -E -s -c 'from card_pipeline.detector import YoloObbDetector
from pathlib import Path
YoloObbDetector(Path("models/yolo11m_obb/best.pt"), device="cpu")
print("Card detector ready. PaddleOCR downloads its English model on first read.")'
