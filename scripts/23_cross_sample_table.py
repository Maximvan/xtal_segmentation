"""23 - Cross-sample table: one row per sample + one row per cell, from the pipeline outputs.

Sample: stack size, native voxel, crystal volume (native edges, 22), crystal surface (mesh, open where the crystal
leaves the imaged volume), crystal cut by the stack edge?, cells on the crystal, covered fraction, sac volume
(native), sac on the crystal surface, sac thickness (10 nm grid).
Cell: volume, which stack faces cut it + % of its surface there, nucleus volume + lobes, mitochondria count/volume, share of
the crystal surface covered.
Outputs: 03_Output/summary/{samples,cells}.csv + tables.md
usage: python 23_cross_sample_table.py
"""
import json, csv
import numpy as np, cc3d, tifffile
from scipy import ndimage as ndi
from xtal_lib import ROOT, RUNS, load, proc_dir

O = ROOT / "03_Output/summary"; O.mkdir(parents=True, exist_ok=True)
NATIVE = {"run0910": "5x5x10", "run0110": "5x5x10", "largeXtal_cM": "6x6x6", "smallXtal_6M": "8x8x8",
          "smallXtal_6D2P": "6x6x6"}
S, C = [], []
for run in RUNS:
    D = proc_dir(run)
    vj = ROOT / f"03_Output/viewer/data_{run}.json"
    if not (D / "lab10.npz").exists() or not vj.exists():
        print(run, "not processed, skipped"); continue
    d = json.load(open(vj)); vol, sf = d["volumes"], d.get("surface", {})
    sh = tifffile.TiffFile(RUNS[run]["bin2"]).series[0].shape          # 10 nm grid of the whole stack
    ok = load(D / "ok").astype(bool)                                     # imaged region (20 nm grid)
    edge = ndi.binary_dilation(~np.pad(ok, 1), iterations=3)[1:-1, 1:-1, 1:-1]   # within 60 nm of the stack edge
    L = load(D / "lab10"); c10 = json.load(open(D / "crop10.json")); lo = np.array(c10["lo10"])
    cr = L == 2
    has_cr = cr.sum() > 1000
    c20 = load(D / "cells")
    def cutinfo(m):
        """which stack faces the object is cut by (z0/z1 = first/last slice, y0/y1, x0/x1, 'canvas' = empty
        border of the image) and % of its surface voxels lying there (20 nm grid)"""
        surf = m & ~ndi.binary_erosion(m, border_value=0)
        tags = []
        for ax, nm in ((0, "z"), (1, "y"), (2, "x")):
            idx = np.nonzero(m.any(axis=tuple(a for a in range(3) if a != ax)))[0]
            if idx.min() <= 2: tags.append(nm + "0")
            if idx.max() >= m.shape[ax] - 3: tags.append(nm + "1")
        inner = np.zeros_like(m); inner[3:-3, 3:-3, 3:-3] = True
        if (surf & inner & edge).sum() > 0.01 * surf.sum(): tags.append("canvas")
        return " ".join(tags) or "none", round(100 * float((surf & edge).sum()) / max(surf.sum(), 1), 1)
    E = json.load(open(D / "native_edges.json")) if (D / "native_edges.json").exists() else {}
    ids = sorted(int(i) - 10 for i in np.unique(L) if 10 <= i < 30)
    mito = load(D / "mito10").astype(bool) if (D / "mito10.npz").exists() else np.zeros_like(cr)
    mlab = cc3d.connected_components(mito, connectivity=26) if mito.any() else np.zeros(L.shape, np.uint32)
    for i in ids:
        cm = (L == 10 + i) | (L == 30 + i)
        nm = L == 30 + i
        lobes = cc3d.connected_components(nm[::2, ::2, ::2], connectivity=6).max() if nm.any() else 0
        mids = np.unique(mlab[cm & mito]); mids = mids[mids > 0]
        sides, cutpct = cutinfo(c20 == i)
        C.append(dict(sample=run, cell=i, cell_um3=round(cm.sum() * 1e-6, 1), cut_sides=sides, cut_surface_pct=cutpct,
                      nucleus_um3=round(nm.sum() * 1e-6, 1), nucleus_lobes=int(lobes),
                      mito_n=int(len(mids)), mito_um3=round(float((cm & mito).sum()) * 1e-6, 2),
                      crystal_surface_covered_pct=round(100 * sf.get(f"surface_fraction_cell_{i}", 0), 1) if has_cr else ""))
    S.append(dict(sample=run, native_voxel_nm=NATIVE.get(run, ""),
                  stack_um="x".join(f"{s * 0.01:.1f}" for s in sh),
                  crystal_um3=round(E.get("crystal_um3_native", vol.get("crystal", 0)), 1) if has_cr else "",
                  crystal_surface_um2=round(sf.get("crystal_surface_um2", 0)) if has_cr else "",
                  crystal_cut_sides=cutinfo(load(D / "crystal").astype(bool))[0] if has_cr else "",
                  cells=len(ids), cells_uncut=sum(c["cut_sides"] == "none" for c in C if c["sample"] == run),
                  crystal_covered_pct=round(100 * sf.get("covered_fraction", 0)) if has_cr else "",
                  sac_um3=round(E.get("sac_um3_native", vol.get("vacuole_crystal", 0)), 1) if has_cr else "",
                  sac_on_crystal_pct=round(100 * sf.get("vacuole_surface_fraction", 0)) if has_cr else "",
                  sac_thickness_median_nm=round(sf.get("vacuole_thickness_nm_median", 0)) if has_cr else "",
                  sac_thickness_p90_nm=round(sf.get("vacuole_thickness_nm_p90", 0)) if has_cr else ""))
    print(S[-1], flush=True)


def write(rows, name):
    with open(O / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    h = list(rows[0].keys())
    return "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] +
                     ["| " + " | ".join(str(r[k]) for k in h) + " |" for r in rows])


md = "## Samples\n\n" + write(S, "samples") + "\n\n## Cells\n\n" + write(C, "cells") + "\n"
(O / "tables.md").write_text(md)
print(md)
