#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/source:$PWD/source/scripts" HF_HUB_OFFLINE=1
python evaluate.py
