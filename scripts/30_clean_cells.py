"""30 - Remove thin artefact structures hanging off the cells in the 10 nm labels (2026-12-04).

The 3D check (diag/render_cells.py) showed in run0110 one-slice-thick horizontal plates (bad / streaky slices labelled
as cell) and thin stalks running from a cell to the edge of the volume; in cM a few needle-like bits at the tip.
Per cell (cell + its nucleus), inside its bounding box:
  core   = voxels deeper than R (50 nm) inside the cell (erosion by a ball, via the distance transform)
  keep   = core pieces >= 5 % of the largest one; grown back by R (= opening: body without parts thinner than 2R)
  result = cell voxels within MARGIN (20 nm) of the opened body -> surface detail kept, thin plates/stalks dropped
Removed pieces larger than KEEP_UM3 are put back (not thin artefacts). Then z-plates: pieces > 0.5 um3 with no cell
120 nm above and below (bad slices labelled as cell) are removed. Removed voxels -> label 3 (other tissue).
lab10.npz updated; first version kept as lab10_before30.npz (reruns start from it).
usage: python 30_clean_cells.py <run>
"""
import sys, shutil
import numpy as np, cc3d, edt
from scipy import ndimage as ndi
from xtal_lib import load, save, proc_dir, NT

R, MARGIN, KEEP_UM3 = 5, 2, 1.0          # 10 nm voxels / um3
PZ, PLATE_UM3 = 12, 0.5                  # plate test: no cell 12 slices (120 nm) above and below; min size
run = sys.argv[1]; D = proc_dir(run)
if not (D / "lab10_before30.npz").exists():
    shutil.copy(D / "lab10.npz", D / "lab10_before30.npz")
L = load(D / "lab10_before30")
ids = sorted(int(i) - 10 for i in np.unique(L[::4, ::4, ::4]) if 10 <= i < 30)
for i in ids:
    zz, yy, xx = [np.nonzero(((L == 10 + i) | (L == 30 + i)).any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
    sl = tuple(slice(max(a.min() - 2, 0), a.max() + 3) for a in (zz, yy, xx))
    Lb = L[sl]; m = (Lb == 10 + i) | (Lb == 30 + i)
    core = edt.edt(m, parallel=NT) > R
    cl = cc3d.connected_components(core, connectivity=26); sz = np.bincount(cl.ravel()); sz[0] = 0
    ok = sz >= 0.05 * sz.max(); ok[0] = False
    body = ok[cl]; del cl, core
    opened = edt.edt(~body, parallel=NT) <= R + 0.5; del body
    keep = m & (edt.edt(~opened, parallel=NT) <= MARGIN); del opened
    rem = m & ~keep
    rl = cc3d.connected_components(rem, connectivity=26); rs = np.bincount(rl.ravel()); rs[0] = 0
    big = rs > KEEP_UM3 * 1e6; big[0] = False
    rem &= ~big[rl]; del rl
    Lb[rem] = 3
    print(f"  cell {i}: removed {rem.sum() * 1e-6:.2f} um3 of thin structures "
          f"({(rs[1:] > 0).sum() - big.sum()} pieces; {big.sum()} larger pieces kept), cell now {(m & ~rem).sum() * 1e-6:.1f} um3", flush=True)
    # plates: large pieces present in a slice but with no cell 120 nm above AND below (run0110 z 1.98-2.05 um: 8 slices
    # of resin labelled cell 1 after a brightness jump). Real cells are never flat plates; small thin bits stay.
    m = (Lb == 10 + i) | (Lb == 30 + i)
    sup = ndi.binary_dilation(m, np.ones((1, 7, 7), bool))
    up = np.zeros_like(m); dn = np.zeros_like(m); up[PZ:] = sup[:-PZ]; dn[:-PZ] = sup[PZ:]
    cand = m & ~up & ~dn; del up, dn, sup
    cl = cc3d.connected_components(cand, connectivity=26); cs = np.bincount(cl.ravel()); cs[0] = 0
    big = cs > PLATE_UM3 * 1e6; big[0] = False
    plate = big[cl]; del cl
    if plate.any():
        Lb[plate] = 3
    print(f"  cell {i}: removed {plate.sum() * 1e-6:.2f} um3 of z-plates ({big.sum()} pieces)", flush=True)
save(D / "lab10", L)
print(run, "lab10 saved", flush=True)
