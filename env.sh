# Text-JEPA runtime paths. Source after ~/.bashrc.
text_jepa_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
text_jepa_default_runtime="$text_jepa_project_root/.runtime"
if [ -d /work/hdd/bgzj/skumar4/text-jepa ]; then
    text_jepa_default_runtime=/work/hdd/bgzj/skumar4/text-jepa
fi

export TEXT_JEPA_RUNTIME_ROOT="${TEXT_JEPA_RUNTIME_ROOT:-$text_jepa_default_runtime}"
export ALFWORLD_DATA="$TEXT_JEPA_RUNTIME_ROOT/alfworld"
export HF_HOME="$TEXT_JEPA_RUNTIME_ROOT/hf-home"
export UV_CACHE_DIR="$TEXT_JEPA_RUNTIME_ROOT/uv-cache"

if [ -f "$text_jepa_project_root/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    . "$text_jepa_project_root/.venv/bin/activate"
fi
