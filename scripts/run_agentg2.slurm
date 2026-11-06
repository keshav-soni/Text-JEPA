#!/usr/bin/env bash
#SBATCH --job-name=agentg2-replay
#SBATCH --account=bgzj-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=12G
#SBATCH --time=00:20:00

set -euo pipefail
source /projects/bgzj/Text-JEPA/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
frozen_source="${1:?frozen importer path}"
printf 'Host: %s; job: %s; CPUs: %s\n' "$(hostname)" "$SLURM_JOB_ID" "$SLURM_CPUS_PER_TASK"
python -u -B "$frozen_source" --workers "$SLURM_CPUS_PER_TASK"
