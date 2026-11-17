# Source this file to stage and activate the separate CUDA training environment.
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
text_jepa_stage="${TMPDIR:-/tmp}/text-jepa-train-cu128"
if [ ! -f "$text_jepa_stage/.ready" ]; then
    mkdir -p "$text_jepa_stage"
    tar -xf "$TEXT_JEPA_RUNTIME_ROOT/training-env-cu128.tar" -C "$text_jepa_stage"
    touch "$text_jepa_stage/.ready"
fi
source "$text_jepa_stage/venv/bin/activate"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
