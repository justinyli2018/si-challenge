#!/usr/bin/env bash
# Start the web GUI (Linux / macOS). Runs ./setup.sh first if the environment is missing.
#   ./run.sh                       open http://127.0.0.1:7860
#   ./run.sh --cpu                 (first start only) install CPU-only PyTorch
#   ./run.sh --host 0.0.0.0        let other devices on your network open it
#   ./run.sh --max-file-size 5mb   largest upload accepted (default 10mb)
set -e
cd "$(dirname "$0")"
ARGS=(); SETUP=()
for a in "$@"; do if [ "$a" = "--cpu" ]; then SETUP+=(--cpu); else ARGS+=("$a"); fi; done
[ -f .venv/.installed ] || ./setup.sh "${SETUP[@]}"
exec .venv/bin/python -s website.py "${ARGS[@]}"
