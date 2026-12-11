#!/usr/bin/env bash
# Reproduce the two base-Qwen baselines on the matched phase-change test panel.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=".:scripts${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py=${PYTHON:-python}
forecast_py=${FORECAST_PYTHON:-$py}
backend=${FORECAST_BACKEND:-transformers}
batch=${FORECAST_BATCH_SIZE:-48}
run=runs/scienceworld_phase/generative
for variant in zero_shot three_shot; do
    shots=0
    if [[ "$variant" == three_shot ]]; then shots=3; fi
    "$forecast_py" -u scripts/run_generative_alfworld.py --data data/decoder_tasks/scienceworld_phase \
        --backend "$backend" --batch-size "$batch" --split test --shots "$shots" --demo-seed 42 \
        --horizon 10 --cap 387 --out "$run/$variant/test"
    "$py" -u scripts/read_generative_scienceworld.py --forecasts "$run/$variant/test" --out "$run/$variant/reader_shared"
done
"$py" -u scripts/score_prompted_scienceworld.py
