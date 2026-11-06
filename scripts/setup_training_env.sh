#!/usr/bin/env bash
# Build on local disk, then bundle the pinned CUDA environment for compute nodes.
set -euo pipefail
text_jepa_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$text_jepa_root/env.sh"
text_jepa_build="${TMPDIR:-/tmp}/text-jepa-cuda-build"
export UV_CACHE_DIR="${TMPDIR:-/tmp}/text-jepa-cuda-cache"
if [ ! -x "$text_jepa_build/venv/bin/python" ]; then
    uv venv --relocatable --python 3.10 "$text_jepa_build/venv"
fi
uv pip install --python "$text_jepa_build/venv/bin/python" \
    --index-strategy unsafe-best-match -r "$text_jepa_root/requirements-training.lock.txt"
uv pip check --python "$text_jepa_build/venv/bin/python"
tar -C "$text_jepa_build" -cf "$TEXT_JEPA_RUNTIME_ROOT/training-env-cu128.tar.tmp" venv
mv "$TEXT_JEPA_RUNTIME_ROOT/training-env-cu128.tar.tmp" "$TEXT_JEPA_RUNTIME_ROOT/training-env-cu128.tar"
printf '\nActivate with: source %s/env-train.sh\n' "$text_jepa_root"
