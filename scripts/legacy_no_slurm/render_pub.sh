#!/bin/bash
cd /srv/scratch/maximva/xtal_segmentation/scripts
N=../logs/NIGHT2
until [ $(grep -c "pub-mesh: .* \(DONE\|FAILED\)" $N) -ge 3 ]; do sleep 30; done
grep -q "pub-mesh: .* FAILED" $N && { echo "$(date '+%d %H:%M') render-pub: skipped (mesh failed)" >> $N; exit 1; }
echo "$(date '+%d %H:%M') render-pub: running" >> $N
CUDA_VISIBLE_DEVICES=3 VTK_DEFAULT_EGL_DEVICE_INDEX=3 ../env/xtal/bin/python -W ignore 24_render_publication.py all > ../logs/render_pub.log 2>&1 \
  && echo "$(date '+%d %H:%M') render-pub: DONE" >> $N || echo "$(date '+%d %H:%M') render-pub: FAILED" >> $N
