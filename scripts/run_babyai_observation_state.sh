#!/usr/bin/env bash
# Train each reader and publish its verified BabyAI figure before advancing.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env-train.sh
export PYTHONPATH="$PWD:$PWD/scripts" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME=/usr/local/cuda-12.8 PATH="/usr/local/cuda-12.8/bin:$PATH"
work=runs/babyai_observation_state
data=data/decoder_tasks/babyai
views=runs/babyai_decoder_views
latent=results/babyai/text-jepa/decoder_tasks/observation_state
comparison=results/babyai/generative_wm/observation_state
gpu_python=.cache/scienceworld-vllm/bin/python
mkdir -p "$work"
exec 9>"$work/queue.lock"
flock -n 9 || exit 1
rm -f "$work/exit"
trap 'echo "$?" > "$work/exit"' EXIT
stage() {
    local name="$1"
    shift
    if [[ -f "$work/$name.done" ]]; then return; fi
    echo "$name" > "$work/stage"
    date -u "+%F %T $name"
    "$@" >> "$work/$name.log" 2>&1
    touch "$work/$name.done"
}
publish() {
    local src="$1" dest="../CS546-Report/assets/${1##*/}"
    cp "$src" "$dest.tmp"
    cmp "$src" "$dest.tmp"
    mv "$dest.tmp" "$dest"
}
base=runs/babyai_decoder_baseline/run.json
qwen=$(python -c "import json; print(json.load(open('$base'))['qwen_path'])")
bert=$(python -c "import json; print(json.load(open('$base'))['backbone'])")
stage train_projector python -u scripts/train_mixed_decoder.py --observation-state --full-reconstruction --steps 3000 --data "$data" --views "$views" --qwen "$qwen" --backbone "$bert" --run "$latent/training"
stage eval_projector python -u scripts/evaluate_babyai_decoder_rollouts.py --decoder "$latent/training" --out "$latent" --max-horizon 7 --batch-size 96
stage figure2 python scripts/observation_state_figures.py babyai --latent "$latent" --out "$latent"
stage publish_figure2 publish "$latent/babyai_decoder_evaluation.pdf"
stage train_sft python -u scripts/train_observation_state_sft.py --data "$data" --out "$work/model"
stage read_zero "$gpu_python" -u scripts/evaluate_observation_state_sft.py --data "$data" --mode zero --forecast-cap 256 --forecasts runs/generative_babyai/zero_shot/test --out "$work/zero"
stage read_icl "$gpu_python" -u scripts/evaluate_observation_state_sft.py --data "$data" --mode icl --forecast-cap 256 --forecasts runs/generative_babyai/three_shot/test --out "$work/icl"
stage read_sft "$gpu_python" -u scripts/evaluate_observation_state_sft.py --data "$data" --mode sft --forecast-cap 256 --model "$work/model/final" --out "$work/sft"
stage figure3 python scripts/observation_state_figures.py babyai --latent "$latent" --readers "$work/zero" "$work/icl" "$work/sft" --out "$comparison"
stage publish_figure3 publish "$comparison/babyai_generative_wm_comparison.pdf"
echo complete > "$work/stage"
