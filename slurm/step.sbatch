#!/bin/bash
# One pipeline step as a SLURM job. Resources (--mem, --cpus-per-task, --gres, --job-name) are given by the
# submit scripts on the sbatch command line; this file only runs the command and logs time + peak memory.
#   sbatch [resources] slurm/step.sbatch <script.py> [args...]
# Env passed through with --export: NOMAP, PUB, DRAFT, ...
#SBATCH --partition=gpu
#SBATCH --time=02:00:00                 # short default: fits before maintenance windows; submit scripts raise it where needed
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
cd /srv/scratch/maximva/xtal_segmentation/scripts
export CUDA_DEVICE_ORDER=PCI_BUS_ID          # SLURM sets CUDA_VISIBLE_DEVICES to the allocated GPU(s)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export VTK_DEFAULT_EGL_DEVICE_INDEX=0        # offscreen rendering on the allocated GPU only
echo "$(date '+%F %T') start $* on $(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} mem=${SLURM_MEM_PER_NODE:-?}M gpus=${CUDA_VISIBLE_DEVICES:-none}"
/usr/bin/time -v ../env/xtal/bin/python -W ignore "$@"     # time -v report (peak RSS) goes to the log
echo "$(date '+%F %T') done $*"
