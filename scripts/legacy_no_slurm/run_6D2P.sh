#!/bin/bash
# 6D2P cells-only (no crystal in the stack): full pipeline on the v3 re-import
cd /srv/scratch/maximva/xtal_segmentation/scripts
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 NOMAP=1
PY="../env/xtal/bin/python -W ignore"; N=../logs/NIGHT2; r=smallXtal_6D2P
for s in 02_segment_classical 07_refine10 05_mito_and_meshes 06_qc_overlays 10_mesh_sdf_surfacemap; do
  echo "$(date '+%d %H:%M') 6D2P: $s running" >> $N
  $PY $s.py $r > ../logs/n9_${r}_$s.log 2>&1 || { echo "$(date '+%d %H:%M') 6D2P: $s FAILED" >> $N; exit 1; }
done

$PY shrink_glb.py $r 14 >> ../logs/n9_${r}_10_mesh_sdf_surfacemap.log 2>&1
echo "$(date "+%d %H:%M") 6D2P: DONE (v2)" >> $N
