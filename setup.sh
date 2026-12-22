#!/usr/bin/env bash
# Create the Python environment for this folder (Linux / macOS): .venv/ with PyTorch + everything in requirements.txt,
# then check it with check_env.py. Needs internet; takes a few minutes. Safe to re-run.
#   ./setup.sh                default PyTorch from PyPI (Linux: NVIDIA CUDA build; macOS: Apple GPU/CPU build)
#   ./setup.sh --cpu          CPU-only PyTorch (much smaller download; attack training will be slow)
#   ./setup.sh --cuda cu126   PyTorch for a specific CUDA version (cu118, cu124, cu126, ...; see pytorch.org)
#   PYTHON=python3.12 ./setup.sh   use a specific Python (3.10-3.13)
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
TORCH_INDEX=""
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) TORCH_INDEX=https://download.pytorch.org/whl/cpu ;;
    --cuda) shift; TORCH_INDEX="https://download.pytorch.org/whl/$1" ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
  shift
done
echo ">> Creating .venv with $($PY --version)"
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [ -n "$TORCH_INDEX" ]; then
  .venv/bin/python -m pip install torch torchvision --index-url "$TORCH_INDEX"
fi
.venv/bin/python -m pip install -r requirements.txt
touch .venv/.installed
.venv/bin/python -s check_env.py
