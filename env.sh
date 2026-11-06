# Text-JEPA runtime paths on Delta. Source after ~/.bashrc.
# Usage: source /projects/bgzj/Text-JEPA/env.sh

export TEXT_JEPA_RUNTIME_ROOT="${TEXT_JEPA_RUNTIME_ROOT:-/work/hdd/bgzj/skumar4/text-jepa}"
export ALFWORLD_DATA="$TEXT_JEPA_RUNTIME_ROOT/alfworld"
export HF_HOME="$TEXT_JEPA_RUNTIME_ROOT/hf-home"
export UV_CACHE_DIR="$TEXT_JEPA_RUNTIME_ROOT/uv-cache"

if [ -f /projects/bgzj/Text-JEPA/.venv/bin/activate ]; then
    # shellcheck disable=SC1091
    . /projects/bgzj/Text-JEPA/.venv/bin/activate
fi
