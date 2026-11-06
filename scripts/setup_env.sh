#!/usr/bin/env bash
# Install only the ALFWorld runtime. No trajectories or model weights are fetched.
set -euo pipefail

text_jepa_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../env.sh
source "$text_jepa_root/env.sh"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$ALFWORLD_DATA"
if [ ! -x "$text_jepa_root/.venv/bin/python" ]; then
    uv venv --python 3.10 "$text_jepa_root/.venv"
fi
uv pip install --python "$text_jepa_root/.venv/bin/python" \
    --link-mode copy -r "$text_jepa_root/requirements-alfworld.lock.txt"
uv pip check --python "$text_jepa_root/.venv/bin/python"
printf '\nActivate with: source %s/env.sh\n' "$text_jepa_root"
