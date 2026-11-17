#!/usr/bin/env bash
# Local all-in-one training + text-only ALFWorld runtime; no model weights or trajectories.
set -euo pipefail
text_jepa_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
text_jepa_conda="$text_jepa_root/.conda"
mkdir -p "$text_jepa_root/.cache/setup"
if [ ! -x "$text_jepa_conda/bin/conda" ]; then
    curl -fL --retry 3 https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
        -o "$text_jepa_root/.cache/setup/miniconda.sh"
    bash "$text_jepa_root/.cache/setup/miniconda.sh" -b -p "$text_jepa_conda"
fi
if [ ! -x "$text_jepa_conda/envs/text-jepa/bin/python" ]; then
    "$text_jepa_conda/bin/conda" create -y -p "$text_jepa_conda/envs/text-jepa" \
        --override-channels -c conda-forge python=3.10 pip
fi
export PATH="$text_jepa_conda/envs/text-jepa/bin:$PATH"
# Upstream TextWorld wheel has a blank line before Tag metadata; build locally
# so pip check can validate the platform tags correctly.
"$text_jepa_conda/envs/text-jepa/bin/python" -m pip install --no-binary=textworld \
    -r "$text_jepa_root/requirements-local.lock.txt"
"$text_jepa_conda/envs/text-jepa/bin/python" -m pip check
source "$text_jepa_root/env-train.sh"
mkdir -p "$ALFWORLD_DATA" "$HF_HOME" "$UV_CACHE_DIR"
python "$text_jepa_root/scripts/prepare_alfworld.py" --download --smoke-test
printf '\nActivate with: source %s/env-train.sh\n' "$text_jepa_root"
