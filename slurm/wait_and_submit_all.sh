#!/bin/bash
# ONE-OFF (user-approved 2026-12-02, this time only): wait for the gpu partition to come back after the reboot,
# then submit stage 1 and stage 2 (stage 2 waits in SLURM for stage 1 to succeed) once, and exit.
# Only sinfo/squeue/sbatch, no compute. Gives up after 3 days.
cd /srv/scratch/maximva/xtal_segmentation
LOG=logs/slurm/wait_pipeline.log
echo "$(date '+%F %T') waiting for gpu partition (pid $$)" >> $LOG
for i in $(seq 1 864); do                                   # 864 x 5 min = 3 days
  if sinfo -h -p gpu -o "%T" 2>/dev/null | grep -q -E "^(idle|mixed|mix|allocated|alloc)"; then
    if squeue -h -u $USER -n xtal-voidfill 2>/dev/null | grep -q .; then
      echo "$(date '+%F %T') stage 1 already queued - nothing to do" >> $LOG; exit 0; fi
    echo "$(date '+%F %T') queue back: $(sinfo -h -p gpu -o '%T')" >> $LOG
    J1=$(bash slurm/stage1_voidfill.sh 2>>$LOG | tail -1)
    if [[ "$J1" =~ ^[0-9]+$ ]]; then
      echo "$(date '+%F %T') stage 1 submitted: job $J1" >> $LOG
      AFTER=$J1 bash slurm/stage2_meshes_render.sh >> $LOG 2>&1 \
        && echo "$(date '+%F %T') stage 2 submitted (waits for $J1); watcher exits" >> $LOG \
        || echo "$(date '+%F %T') stage 2 submission FAILED; watcher exits" >> $LOG
    else
      echo "$(date '+%F %T') stage 1 submission FAILED ($J1); watcher exits" >> $LOG
    fi
    exit 0
  fi
  sleep 300
done
echo "$(date '+%F %T') gave up after 3 days" >> $LOG
