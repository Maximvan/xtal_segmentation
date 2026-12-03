#!/bin/bash
# Stage 3 (2026-12-03): complete cells + nuclei (28), complete the sac incl. its membrane (29), then rebuild everything that uses lab10:
# viewer meshes (10 NOMAP) -> viewer_update + slice export (26); publication meshes (10 PUB); figure + movies (24).
# Heavy steps share job name xtal-heavy + singleton (one at a time).
set -euo pipefail
cd /srv/scratch/maximva/xtal_segmentation
declare -A MEM28=([largeXtal_cM]=24G [run0910]=32G [run0110]=80G)
declare -A MEM29=([largeXtal_cM]=24G [run0910]=48G [run0110]=112G)
declare -A MEM10=([largeXtal_cM]=32G [run0910]=32G [run0110]=96G)
declare -A MEM26=([largeXtal_cM]=12G [run0910]=12G [run0110]=24G)
declare -A ZQ=([largeXtal_cM]="8.44 8.84 9.64" [run0910]="" [run0110]="15.99 4.5")
H="--job-name=xtal-heavy --cpus-per-task=8 --parsable"
P=""
for r in largeXtal_cM run0910 run0110; do
  # SKIP28=1: lab10 already fixed by 28 (checked) -> start at 29
  # DONE29="largeXtal_cM ...": sac (29) already done for these -> straight to the meshes
  if [[ " ${DONE29:-} " == *" $r "* ]]; then
    f=""
  elif [ -z "${SKIP28:-}" ]; then
    f=$(sbatch --parsable --job-name=xtal-fix28-$r --mem=${MEM28[$r]} --cpus-per-task=8 --time=03:00:00 slurm/step.sbatch 28_fix_cells_nuclei.py $r ${ZQ[$r]})
    f=$(sbatch --parsable --job-name=xtal-sac29-$r --mem=${MEM29[$r]} --cpus-per-task=8 --time=03:00:00 --dependency=afterok:$f slurm/step.sbatch 29_sac_envelope.py $r ${ZQ[$r]})
  else
    f=$(sbatch --parsable --job-name=xtal-sac29-$r --mem=${MEM29[$r]} --cpus-per-task=8 --time=03:00:00 slurm/step.sbatch 29_sac_envelope.py $r ${ZQ[$r]})
  fi
  j=$(sbatch $H --mem=${MEM10[$r]} --dependency=${f:+afterok:$f,}singleton --export=ALL,NOMAP=1 slurm/step.sbatch 10_mesh_sdf_surfacemap.py $r)
  sbatch --parsable --job-name=xtal-viewer-$r --mem=8G --cpus-per-task=2 --dependency=afterok:$j slurm/step.sbatch viewer_update.py $r >/dev/null
  s=$(sbatch $H --mem=${MEM26[$r]} --dependency=afterok:$j,singleton slurm/step.sbatch 26_slice_browser_export.py $r)
  p=$(sbatch $H --mem=${MEM10[$r]} --dependency=${f:+afterok:$f,}singleton --export=ALL,PUB=1,NOMAP=1 slurm/step.sbatch 10_mesh_sdf_surfacemap.py $r)
  P="$P:$p"; echo "$r: fix $f meshes $j slices $s publication $p"
done
j=$(sbatch --parsable --job-name=xtal-render --mem=32G --cpus-per-task=8 --gres=gpu:rtx3090:1 --dependency=afterok$P \
     slurm/step.sbatch 24_render_publication.py all)
echo "render (figure + movies): $j"
