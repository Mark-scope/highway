#!/usr/bin/env bash
#
# setup_pi.sh — One-click setup for Raspberry Pi 5
#
# Usage:
#   chmod +x setup_pi.sh
#   ./setup_pi.sh
#
# Prerequisites:
#   - Raspberry Pi 5 running Raspberry Pi OS (Bookworm) or Ubuntu 24.04 ARM64
#   - Python 3.11+
#   - Internet connection

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo " Highway Detection — Pi 5 Setup"
echo "=========================================="

# ── 1. System dependencies ─────────────────────────────────────
echo ""
echo "[1/5] Installing system dependencies..."
sudo apt update
sudo apt install -y \
  python3-dev \
  python3-venv \
  libopenblas-dev \
  libatlas-base-dev \
  libavcodec-dev \
  libavformat-dev \
  libswscale-dev \
  libfreetype6-dev \
  libpng-dev \
  libjpeg-dev \
  mosquitto \
  mosquitto-clients \
  cmake \
  g++

# ── 2. Create virtual environment ──────────────────────────────
echo ""
echo "[2/5] Creating Python virtual environment..."
if [ -d ".venv" ]; then
    echo "  Removing old .venv..."
    rm -rf .venv
fi
python3 -m venv .venv
source .venv/bin/activate
echo "  Virtual environment created at .venv/"

# ── 3. Install pip packages (excluding torch) ──────────────────
echo ""
echo "[3/5] Installing pip packages..."
pip install --upgrade pip setuptools wheel -q
pip install -r requirements_pi.txt -q
echo "  Done"

# ── 4. Install PyTorch for ARM64 ───────────────────────────────
echo ""
echo "[4/5] Installing PyTorch (ARM64 aarch64)..."

PYTORCH_URL="https://kumatea.github.io/pytorch-aarch64/"
echo "  Trying community index: $PYTORCH_URL"
pip install torch torchvision --index-url "$PYTORCH_URL" 2>&1 || {
    echo "  Community index failed. Trying PyTorch CPU index..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu 2>&1 || {
        echo "  WARNING: PyTorch installation failed."
        echo "  Manual installation required."
        echo "  See: https://github.com/KumaTea/pytorch-aarch64"
    }
}

# Verify PyTorch
python -c "import torch; print(f'  PyTorch {torch.__version__} installed')" 2>/dev/null && \
  echo "  ✓ PyTorch OK" || echo "  ✗ PyTorch not available"

# ── 5. Verify installation ─────────────────────────────────────
echo ""
echo "[5/5] Verification..."
echo ""
python -c "
import sys
import cv2
import numpy as np
import ultralytics
import paho.mqtt.client as mqtt

print(f'  Python           : {sys.version.split()[0]}')
print(f'  OpenCV           : {cv2.__version__}')
print(f'  NumPy            : {np.__version__}')
print(f'  Ultralytics      : {ultralytics.__version__}')
print(f'  MQTT (paho)      : {mqtt.__version__}')
try:
    import torch
    print(f'  PyTorch          : {torch.__version__} (CPU: {torch.backends.cpu})')
except ImportError:
    print('  PyTorch          : NOT INSTALLED')
" 2>&1 || echo "  Some imports failed — check errors above."

echo ""
echo "=========================================="
echo " Setup complete!"
echo "=========================================="
echo ""
echo "Activate the environment:"
echo "  source .venv/bin/activate"
echo ""
echo "Run the detection system:"
echo "  HEADLESS=1 python main.py"
echo ""
echo "Run MQTT→Firebase bridge (in another terminal):"
echo "  source .venv/bin/activate"
echo "  python mqtt_firebase_bridge.py"
echo ""
echo "Note: Set HEADLESS=1 on Pi without a monitor."
echo "  Omit it (or set HEADLESS=0) if you have a display."
echo ""
