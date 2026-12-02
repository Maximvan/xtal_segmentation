#!/bin/bash
# Stage 2 (after stage 1 QC is OK). Heavy steps share the job name "xtal-heavy" with --dependency=singleton,
# so SLURM runs them ONE AT A TIME. Light steps (viewer file update) run alongside.
# Samples: largeXtal_cM, run0910, run0110 (6M / 6D2P dropped 2026-12-02).
#  1. viewer meshes per sample (10, NOMAP=1) -> viewer_update (JSON + shrink < 16 MB)
#  2. slice-browser export per sample (26), after that sample's meshes (needs native_reg10 from 10)
#  3. publication meshes (10, PUB=1) for cM, run0910, run0110
#  4. publication figure + movie (24) on 1 RTX 3090, after the publication meshes
# --mem = estimate from array sizes (memory-light 10: ~10.5 B per voxel of the crystal region + ~3 B per voxel of
# the 10 nm label crop); check the real peak in logs/slurm/*.out ("Maximum resident set size") and sacct MaxRSS.
set -euo pipefail
cd /srv/scratch/maximva/xtal_segmentation
declare -A MEM10=([largeXtal_cM]=32G [run0910]=32G [run0110]=96G)
declare -A MEM26=([largeXtal_cM]=12G [run0910]=12G [run0110]=24G)
H="--job-name=xtal-heavy --cpus-per-task=8 --parsable"
# optional: AFTER=<stage-1 job id> -> every heavy step also waits until stage 1 finished successfully
A=${AFTER:+afterok:$AFTER,}
for r in largeXtal_cM run0910 run0110; do
  j=$(sbatch $H --mem=${MEM10[$r]} --dependency=${A}singleton --export=ALL,NOMAP=1 slurm/step.sbatch 10_mesh_sdf_surfacemap.py $r)
  sbatch --parsable --job-name=xtal-viewer-$r --mem=8G --cpus-per-task=2 --dependency=afterok:$j slurm/step.sbatch viewer_update.py $r >/dev/null
  s=$(sbatch $H --mem=${MEM26[$r]} --dependency=afterok:$j,singleton slurm/step.sbatch 26_slice_browser_export.py $r)
  echo "$r: meshes $j, slices $s"
done
P=""
for r in largeXtal_cM run0910 run0110; do
  j=$(sbatch $H --mem=${MEM10[$r]} --dependency=${A}singleton --export=ALL,PUB=1,NOMAP=1 slurm/step.sbatch 10_mesh_sdf_surfacemap.py $r)
  P="$P:$j"; echo "$r: publication meshes $j"
done
j=$(sbatch --parsable --job-name=xtal-render --mem=32G --cpus-per-task=8 --gres=gpu:rtx3090:1 --dependency=afterok$P \
     slurm/step.sbatch 24_render_publication.py all)
echo "render (figure + movies): $j"
squeue -u $USER -o "%.10i %.22j %.8T %.10M %.6m %.30E"
