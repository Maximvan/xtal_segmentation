# DO NOT USE - these drivers ran jobs directly on the node (setsid/nohup), outside SLURM.

That is not allowed on cn10222 / cn10293. On 2026-12-02, parallel jobs started this way exhausted cn10293's
memory and the node had to be rebooted. Kept only as a record of the earlier pipeline order.
Use the SLURM scripts in ../../slurm/ instead.
