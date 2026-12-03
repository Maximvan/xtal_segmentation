"""Undo 29 (sac envelope): sac = sac_orig in native_occ10.npz (2026-12-03: the user saw sac where there is none; checks
showed 29 added missed crystal edge (run0910) and cytoplasm / granules (cM) as sac). sac_orig is kept.
usage: python sac_revert.py <run>"""
import sys, json
import numpy as np
from xtal_lib import proc_dir

run = sys.argv[1]; D = proc_dir(run)
n = dict(np.load(D / "native_occ10.npz"))
if "sac_orig" in n:
    n["sac"] = n["sac_orig"].copy()
    np.savez_compressed(D / "native_occ10.npz", **n)
E = json.load(open(D / "native_edges.json")); E.pop("sac_envelope_added_um3", None)
json.dump(E, open(D / "native_edges.json", "w"), indent=1)
print(run, "sac reverted to the original")
