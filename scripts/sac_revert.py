"""Undo 29 (sac envelope): sac = sac_orig in native_occ10.npz (2026-12-03: the user saw sac where there is none; checks
showed 29 added missed crystal edge (run0910) and cytoplasm / granules (cM) as sac). sac_orig is kept.
Also drops sac pieces not within ~300 nm of the crystal (e.g. a block in the protective layer on top of cM).
usage: python sac_revert.py <run>"""
import sys, json
import numpy as np, cc3d, edt
from xtal_lib import proc_dir

run = sys.argv[1]; D = proc_dir(run)
n = dict(np.load(D / "native_occ10.npz"))
if "sac_orig" in n:
    n["sac"] = n["sac_orig"].copy()
# loose sac pieces: components on a 4x max-pooled grid (40 nm), kept if within 8 coarse voxels (~300 nm) of the crystal
F = 4; sac, cr = n["sac"], n["crystal"]; sh = [k // F * F for k in sac.shape]
def pool(a):
    out = np.zeros([k // F for k in sh], bool)
    for z0 in range(0, sh[0], 64):
        z1 = min(z0 + 64, sh[0]); b = a[z0:z1, :sh[1], :sh[2]].astype(np.float32) > 0.5
        out[z0 // F:z1 // F] = b.reshape((z1 - z0) // F, F, sh[1] // F, F, sh[2] // F, F).any((1, 3, 5))
    return out
ps, pc = pool(sac), pool(cr)
comp = cc3d.connected_components(ps, connectivity=26)
near = edt.edt(~pc) <= 8
keep = np.unique(comp[near & ps]); keep = keep[keep > 0]
drop = ps & ~np.isin(comp, keep)
removed = 0
if drop.any():
    for z0 in range(0, sh[0], 64):
        z1 = min(z0 + 64, sh[0])
        d = np.repeat(np.repeat(np.repeat(drop[z0 // F:z1 // F], F, 0), F, 1), F, 2)
        blk = sac[z0:z1, :sh[1], :sh[2]]; m = d & (blk.astype(np.float32) > 0)
        removed += int((blk[m].astype(np.float32) > 0.5).sum()); blk[m] = 0
print(run, "loose sac pieces removed: %.3f um3 (%d pieces)" % (removed * 1e-6, len(np.unique(comp[drop]))), flush=True)
n["sac"] = sac
np.savez_compressed(D / "native_occ10.npz", **n)
E = json.load(open(D / "native_edges.json")); E.pop("sac_envelope_added_um3", None)
json.dump(E, open(D / "native_edges.json", "w"), indent=1)
print(run, "sac reverted to the original")
