#!/usr/bin/env bash
# Sequential ALFWorld / ScienceWorld runs on the shared GPU. Re-entry resumes completed stages.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env-train.sh
export PYTHONPATH="$PWD:$PWD/scripts" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME=/usr/local/cuda-12.8 PATH="/usr/local/cuda-12.8/bin:$PATH"
monitor=runs/observation_state_figures
mkdir -p "$monitor"
exec 9>"$monitor/lock"
flock -n 9 || exit 1
trap 'echo "$?" > "$monitor/exit"' EXIT
stage() {
    local name="$1"
    shift
    if [[ -f "$monitor/$name.done" ]]; then return; fi
    echo "$name" > "$monitor/stage"
    echo "$(date -u) $name"
    "$@" >> "$monitor/$name.log" 2>&1
    touch "$monitor/$name.done"
}
assets=../CS546-Report/assets
ap=results/alfworld/text-jepa/decoder_tasks/observation_state
asft=runs/alfworld_observation_state_sft
ac=results/alfworld/generative_wm/observation_state
sw=runs/scienceworld_phase
sp=results/scienceworld/text-jepa/phase_change/observation_state
ssft="$sw/observation_state_sft"
sc=results/scienceworld/generative_wm/phase_change/observation_state
qwen="$HF_HOME/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
bert="$HF_HOME/hub/models--answerdotai--ModernBERT-base/snapshots/8949b909ec900327062f0ebf497f51aef5e6f0c8"
inference=.cache/scienceworld-vllm/bin/python
finish_alf_decoder() {
    python "$ap/verify.py" || return
    cp "$ap/alfworld_decoder_evaluation.pdf" "$assets/"
    local archive=results/archive/alfworld/text-jepa/decoder_tasks
    for dir in original_projector masked_inverse_training; do
        if [[ -d "$ap/../$dir" && ! -e "$archive/$dir" ]]; then
            mv -T "$ap/../$dir" "$archive/$dir"
        fi
        [[ -d "$archive/$dir" && ! -e "$ap/../$dir" ]] || return 1
    done
    cat > "$ap/../README.md" <<'EOF'
# ALFWorld decoder evaluation

[Figure 2, observation and state QA](observation_state/README.md) contains the independent training bundle, matched test predictions and scores through horizon 7.

[Earlier projector evaluations](../../../archive/alfworld/text-jepa/decoder_tasks/) retain the original and masked-inverse experiments.
EOF
}
publish_fig() {
    local folder="$1" name="$2"
    cp "$folder/$name.pdf" "$assets/$name.pdf"
    cmp "$folder/$name.pdf" "$assets/$name.pdf"
}
echo waiting-for-alfworld-decoder > "$monitor/stage"
while [[ ! -f "$ap/eval.exit" ]]; do
    if [[ -f "$ap/train.exit" && "$(cat "$ap/train.exit")" != 0 ]]; then
        echo "ALFWorld projector training exited $(cat "$ap/train.exit")"
        exit 1
    fi
    sleep 30
done
[[ "$(cat "$ap/eval.exit")" = 0 ]]
stage alfworld_publish_decoder finish_alf_decoder
stage alfworld_train_sft python -u scripts/train_observation_state_sft.py --data data/decoder_tasks/alfworld --out "$asft/model"
stage alfworld_read_sft "$inference" -u scripts/evaluate_observation_state_sft.py --mode sft --data data/decoder_tasks/alfworld --model "$asft/model/final" --out "$asft/test"
stage alfworld_compare python scripts/observation_state_figures.py alfworld --latent "$ap" --readers runs/alfworld_fig2_generative/zero runs/alfworld_fig2_generative/icl "$asft/test" --out "$ac"
stage alfworld_publish_comparison publish_fig "$ac" alfworld_generative_wm_comparison

stage scienceworld_train_projector python -u scripts/train_mixed_decoder.py --observation-state --full-reconstruction --steps 3000 --data "$sw/decoder_bundle" --views "$sw/decoder_bundle/views" --run "$sp/training" --qwen "$qwen" --backbone "$bert"
stage scienceworld_eval_projector python -u scripts/evaluate_scienceworld_phase_decoder.py --bundle "$sw/decoder_bundle" --decoder "$sp/training" --wm "$sw/wm" --out "$sp" --max-horizon 7
stage scienceworld_fig2 python scripts/observation_state_figures.py scienceworld --latent "$sp" --out "$sp"
stage scienceworld_publish_decoder publish_fig "$sp" scienceworld_decoder_evaluation
stage scienceworld_train_sft python -u scripts/train_observation_state_sft.py --data data/decoder_tasks/scienceworld_phase --out "$ssft/model"
stage scienceworld_read_zero "$inference" -u scripts/evaluate_observation_state_sft.py --mode zero --data data/decoder_tasks/scienceworld_phase --forecasts "$sw/generative/zero_shot/test" --out "$ssft/zero"
stage scienceworld_read_icl "$inference" -u scripts/evaluate_observation_state_sft.py --mode icl --data data/decoder_tasks/scienceworld_phase --forecasts "$sw/generative/three_shot/test" --out "$ssft/icl"
stage scienceworld_read_sft "$inference" -u scripts/evaluate_observation_state_sft.py --mode sft --data data/decoder_tasks/scienceworld_phase --model "$ssft/model/final" --out "$ssft/sft"
stage scienceworld_compare python scripts/observation_state_figures.py scienceworld --latent "$sp" --readers "$ssft/zero" "$ssft/icl" "$ssft/sft" --out "$sc"
stage scienceworld_publish_comparison publish_fig "$sc" scienceworld_generative_wm_comparison
echo complete > "$monitor/stage"
