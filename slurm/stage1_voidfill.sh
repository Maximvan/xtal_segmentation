#!/bin/bash
# Stage 1: fill machine-artefact voids in the crystal (25) for all crystal samples + QC sections
# (03_Output/<run>/qc/voidfill_xz_*.png). Check the QC images before submitting stage 2.
# Memory: largest is 6M (crystal region 6.8 Gvox, float16 occupancy x3 copies ~45 GB) -> 64G.
set -euo pipefail
cd /srv/scratch/maximva/xtal_segmentation
sbatch --job-name=xtal-voidfill --mem=64G --cpus-per-task=8 --gres=gpu:rtx3090:1 --time=04:00:00 \
       slurm/step.sbatch 25_fill_voids.py largeXtal_cM run0910 run0110 smallXtal_6M
