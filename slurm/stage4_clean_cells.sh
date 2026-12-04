#!/bin/bash
# Stage 4 (2026-12-04): 30 thin-structure cleanup of the cells -> crystal pieces >=10 % only (10) -> rebuild viewer meshes,
# slices, 3D cell check, publication meshes, figure + movies (24: redraw fix + tilt).
set -euo pipefail
cd /srv/scratch/maximva/xtal_segmentation
declare -A MEM30=([largeXtal_cM]=24G [run0910]=32G [run0110]=96G)
declare -A MEM10=([largeXtal_cM]=32G [run0910]=32G [run0110]=96G)
declare -A MEM26=([largeXtal_cM]=12G [run0910]=12G [run0110]=24G)
# one singleton name per sample: steps of a sample run in order, samples run in parallel (node has ~350 GB)
P=""
for r in largeXtal_cM run0910 run0110; do
  H="--job-name=xtal-heavy-$r --cpus-per-task=8 --parsable"
  c=$(sbatch --parsable --job-name=xtal-clean30-$r --mem=${MEM30[$r]} --cpus-per-task=8 --time=02:00:00 slurm/step.sbatch 30_clean_cells.py $r)
  j=$(sbatch $H --mem=${MEM10[$r]} --dependency=afterok:$c,singleton --export=ALL,NOMAP=1 slurm/step.sbatch 10_mesh_sdf_surfacemap.py $r)
  sbatch --parsable --job-name=xtal-viewer-$r --mem=8G --cpus-per-task=2 --dependency=afterok:$j slurm/step.sbatch viewer_update.py $r >/dev/null
  sbatch --parsable --job-name=xtal-cells3d-$r --mem=16G --cpus-per-task=4 --gres=gpu:rtx3090:1 --time=00:30:00 --dependency=afterok:$j slurm/step.sbatch diag/render_cells.py $r >/dev/null
  s=$(sbatch $H --mem=${MEM26[$r]} --dependency=afterok:$j,singleton slurm/step.sbatch 26_slice_browser_export.py $r)
  p=$(sbatch $H --mem=${MEM10[$r]} --dependency=afterok:$j,singleton --export=ALL,PUB=1,NOMAP=1 slurm/step.sbatch 10_mesh_sdf_surfacemap.py $r)
  P="$P:$p"; echo "$r: meshes $j slices $s publication $p"
done
j=$(sbatch --parsable --job-name=xtal-render --mem=32G --cpus-per-task=8 --gres=gpu:rtx3090:1 --dependency=afterok$P \
     slurm/step.sbatch 24_render_publication.py all)
echo "render (figure + movies): $j"
