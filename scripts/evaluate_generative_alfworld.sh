#!/usr/bin/env bash
set -e -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env-train.sh
export PYTHONPATH=.:scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run=runs/generative_alfworld
mkdir -p "$run"
exec 9>"$run/validation.lock"
flock -n 9
exec > >(tee -a "$run/validation.log") 2>&1
status() {
    date -u "+%FT%TZ $*" | tee "$run/status.tmp"
    mv "$run/status.tmp" "$run/status.txt"
}
stage() {
    local name="$1"
    shift
    local attempt code
    for attempt in 1 2 3; do
        status "running $name (attempt $attempt)"
        if "$@" >> "$run/$name.log" 2>&1; then
            status "finished $name"
            return 0
        else
            code=$?
        fi
        tail -n 20 "$run/$name.log"
        if [[ "$code" != 137 && "$code" != 143 ]]; then break; fi
    done
    status "failed $name with exit $code"
    return "$code"
}
forecast() {
    local arm="$1"
    shift
    if [[ ! -f "$run/$arm/complete.json" ]]; then
        stage "forecast_$arm" python -u scripts/run_generative_alfworld.py --out "$run/$arm" "$@"
    fi
    stage "score_$arm" python scripts/score_generative_alfworld.py --run "$run/$arm"
}
reader() {
    local arm="$1" mode="$2" bs="$3"
    if [[ ! -f "$run/$arm/reader_$mode/complete.json" ]]; then
        stage "read_${arm}_${mode}" python -u scripts/read_generative_alfworld.py --run "$run/$arm" --reader "$mode" --batch-size "$bs"
    fi
}
checkpoint="$run/sft/epoch_5"
if [[ ! -f "$checkpoint/metrics.json" ]]; then
    echo "The five-epoch checkpoint is required for the paired validation suite." >&2
    exit 1
fi
forecast lookup_dev --lookup
forecast pilot_lookup --lookup --games-per-type 1
forecast pilot_zero --games-per-type 1 --batch-size 24
for seed in 42 7 123; do
    forecast "pilot_three$seed" --games-per-type 1 --shots 3 --demo-seed "$seed" --batch-size 24
done
reader pilot_zero native_gold 24
for arm in pilot_zero pilot_three42 pilot_lookup; do
    reader "$arm" shared 48
    reader "$arm" native 24
    stage "score_${arm}_paired" python scripts/score_generative_alfworld.py --run "$run/$arm" --gold-run "$run/pilot_zero"
done
stage plot_training python scripts/plot_generative_alfworld.py --cohort training
forecast pilot_sft --games-per-type 1 --model "$checkpoint" --batch-size 24
reader pilot_sft shared 48
reader pilot_sft native 24
stage score_pilot_sft python scripts/score_generative_alfworld.py --run "$run/pilot_sft" --gold-run "$run/pilot_zero"
stage plot_pilot python scripts/plot_generative_alfworld.py --cohort pilot
forecast sft_dev --model "$checkpoint" --batch-size 64
forecast three42_dev --shots 3 --demo-seed 42 --batch-size 64
forecast zero_dev --batch-size 64
reader sft_dev native_gold 64
for arm in sft_dev three42_dev zero_dev lookup_dev; do
    reader "$arm" shared 128
    stage "score_${arm}_shared" python scripts/score_generative_alfworld.py --run "$run/$arm"
done
stage plot_dev python scripts/plot_generative_alfworld.py --cohort dev
for arm in sft_dev three42_dev zero_dev lookup_dev; do
    reader "$arm" native 64
    stage "score_${arm}_all" python scripts/score_generative_alfworld.py --run "$run/$arm" --gold-run "$run/sft_dev"
done
status "completed all full-validation conditions"
