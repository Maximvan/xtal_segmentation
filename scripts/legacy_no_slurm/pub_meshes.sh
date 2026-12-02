#!/bin/bash
cd /srv/scratch/maximva/xtal_segmentation/scripts
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 NOMAP=1 PUB=1
PY="../env/xtal/bin/python -W ignore"; N=../logs/NIGHT2
for r in largeXtal_cM run0910 run0110; do
  ( echo "$(date '+%d %H:%M') pub-mesh: $r running" >> $N
    $PY 10_mesh_sdf_surfacemap.py $r > ../logs/pub_${r}_10.log 2>&1 && echo "$(date '+%d %H:%M') pub-mesh: $r DONE" >> $N || echo "$(date '+%d %H:%M') pub-mesh: $r FAILED" >> $N ) &
done
wait
