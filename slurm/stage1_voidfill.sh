#!/bin/bash
# Stage 1: fill machine-artefact voids in the crystal (25) for all crystal samples + QC sections
# (03_Output/<run>/qc/voidfill_xz_*.png). Check the QC images before submitting stage 2.
# Memory: largest is run0110 (crystal region 3.1 Gvox, float16 occupancy x3 copies ~20 GB) -> 32G.
set -euo pipefail
cd /srv/scratch/maximva/xtal_segmentation
sbatch --parsable --job-name=xtal-voidfill --mem=32G --cpus-per-task=8 --gres=gpu:rtx3090:1 --time=04:00:00 \
       slurm/step.sbatch 25_fill_voids.py largeXtal_cM run0910 run0110
