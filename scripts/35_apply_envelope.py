"""35 - Apply the step-31 envelope proposal (envelope31.npz) after the user approved it on the review picture (2026-12-04, cM).
  added sac            -> native_occ10 sac = 1
  membrane, cell id    -> lab10 = that cell (10+i): the cell's plasma membrane wraps the sac
  membrane, 255        -> native_occ10 sac = 1 (no cell within 3 um: sac membrane)
First versions kept as native_occ10_before35.npz / lab10_before35.npz; reruns start from them.
usage: python 35_apply_envelope.py <run>
"""
import sys, shutil
import numpy as np
from xtal_lib import load, save, proc_dir

run = sys.argv[1]; D = proc_dir(run)
for f in ("native_occ10", "lab10"):
    if not (D / f"{f}_before35.npz").exists():
        shutil.copy(D / f"{f}.npz", D / f"{f}_before35.npz")
n = dict(np.load(D / "native_occ10_before35.npz")); L = load(D / "lab10_before35")
E = np.load(D / "envelope31.npz"); b = n["bbox10"]; assert (E["bbox10"] == b).all()
add_sac, mem = E["sac"], E["mem"]; nz, ny, nx = add_sac.shape
sac = n["sac"]; cr = n["crystal"]
put = (add_sac | (mem == 255)) & ~(cr > 0.5)
sac[put] = 1
Lv = L[b[0][0]:b[0][0] + nz, b[1][0]:b[1][0] + ny, b[2][0]:b[2][0] + nx]     # view into L
sh = Lv.shape; pv = put[:sh[0], :sh[1], :sh[2]]
Lv[pv & (Lv >= 10) & (Lv < 30)] = 1          # sac cap taken back from the cell (31 TIP) -> no longer cell
cm = (mem >= 10) & (mem < 30)
Lv[cm[:Lv.shape[0], :Lv.shape[1], :Lv.shape[2]]] = mem[:Lv.shape[0], :Lv.shape[1], :Lv.shape[2]][cm[:Lv.shape[0], :Lv.shape[1], :Lv.shape[2]]]
n["sac"] = sac
np.savez_compressed(D / "native_occ10.npz", **n); save(D / "lab10", L)
print(run, f"sac +{put.sum() * 1e-6:.2f} um3, membrane -> cells {cm.sum() * 1e-6:.2f} um3; saved", flush=True)
