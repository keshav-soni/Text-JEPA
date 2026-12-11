#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/source:$PWD/source/scripts" HF_HUB_OFFLINE=1
python source/scripts/train_mixed_decoder.py --observation-state --full-reconstruction --steps 3000 --run training --data inputs/data --views inputs/views --qwen inputs/qwen --backbone inputs/bert
