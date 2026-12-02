# Running the pipeline on cn10293 - always through SLURM

Running jobs directly on cn10222 / cn10293 is not allowed. Every step goes through `sbatch` (`step.sbatch`
runs one script, logs `/usr/bin/time -v` incl. peak memory to `logs/slurm/<jobname>-<id>.out`).

1. `slurm/stage1_voidfill.sh` - fill machine-artefact voids in the crystal (25), 1 GPU, 64G.
   Check `03_Output/<run>/qc/voidfill_xz_*.png` (orange = before, blue = after).
2. `slurm/stage2_meshes_render.sh` - viewer meshes + viewer files, slice-browser export, publication meshes,
   publication figure + movies. Heavy steps share job name `xtal-heavy` + `--dependency=singleton`, so they
   run one at a time. Memory requests are estimates; compare with the logged peak and adjust.

Monitor: `squeue -u $USER`, `sacct -j <id> --format=JobName,State,Elapsed,MaxRSS`.
