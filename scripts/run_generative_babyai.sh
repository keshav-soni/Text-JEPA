#!/usr/bin/env bash
# Run the three BabyAI observation generators and compare their shared frozen readout.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=".:scripts${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=${PYTHON:-python}
run=runs/generative_babyai
bundle=data/decoder_tasks/babyai
reference=results/babyai/text-jepa/decoder_tasks/heldout_rollouts_3k
mkdir -p "$run"
"$py" -u scripts/train_generative_alfworld.py --data "$bundle" --out "$run/sft" --micro 2
for variant in sft zero_shot three_shot; do
    options=()
    case "$variant" in
        sft) options=(--model "$run/sft/epoch_5") ;;
        three_shot) options=(--shots 3 --demo-seed 42) ;;
    esac
    "$py" -u scripts/run_generative_alfworld.py --data "$bundle" "${options[@]}" \
        --split test --cap 256 --batch-size 64 --out "$run/$variant/test"
    "$py" -u scripts/read_generative_scienceworld.py --bundle "$bundle" --views runs/babyai_decoder_views \
        --decoder runs/babyai_mixed_decoder_3k --wm runs/babyai_fixed_mean --reference "$reference" \
        --forecasts "$run/$variant/test" --out "$run/$variant/reader_shared" --encoder-batch 32 --batch-size 96
done
"$py" -u scripts/score_generative_babyai.py
