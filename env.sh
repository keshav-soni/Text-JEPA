# Text-JEPA runtime paths. Source from any working directory.
text_jepa_env_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TEXT_JEPA_RUNTIME_ROOT="${TEXT_JEPA_RUNTIME_ROOT:-$text_jepa_env_root/.cache/runtime}"
export ALFWORLD_DATA="$TEXT_JEPA_RUNTIME_ROOT/alfworld"
export HF_HOME="$TEXT_JEPA_RUNTIME_ROOT/hf-home"
export UV_CACHE_DIR="$TEXT_JEPA_RUNTIME_ROOT/uv-cache"

if [ -f "$text_jepa_env_root/.conda/etc/profile.d/conda.sh" ] && [ -x "$text_jepa_env_root/.conda/envs/text-jepa/bin/python" ]; then
    source "$text_jepa_env_root/.conda/etc/profile.d/conda.sh"
    conda activate "$text_jepa_env_root/.conda/envs/text-jepa"
elif [ -f "$text_jepa_env_root/.venv/bin/activate" ]; then
    source "$text_jepa_env_root/.venv/bin/activate"
fi
unset text_jepa_env_root
