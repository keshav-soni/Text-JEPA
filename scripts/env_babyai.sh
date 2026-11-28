#!/usr/bin/env bash
# Activate your local BabyAI venv, then unset conflicting host CUDA/torch libs.
# Example: source /path/to/venv/bin/activate && source scripts/env_babyai.sh
unset LD_LIBRARY_PATH
