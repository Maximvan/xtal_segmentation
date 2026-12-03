"""29 - Complete the sac (vacuole around the crystal) incl. its membrane, at 10 nm, in native_occ10 (used by 10).

The user (2026-12-03): "it misses a lot of the sac and the membrane around the sac" - e.g. at the cM crystal tip a
continuous envelope (light sac band + darker membrane layer, 50-150 nm) surrounds the crystal but only patches were
segmented. Rule, per voxel outside the crystal, non-resin (10 nm grey smoothed 10 nm < resin level of the slice - 20):
  * not in a cell / nucleus (lab10): sac if within 300 nm of the crystal
  * inside a cell (lab10 10+i): sac if within 80 nm of the crystal (continuous shell; the cell cytoplasm beyond it
    stays cell - the existing sac from the classifier is kept where it is thicker)
  * nucleus voxels never become sac
and the piece must be connected (26) to the crystal surface. Existing sac is kept (only additions).
native_occ10.npz: sac updated, original kept as sac_orig (rerun starts from sac_orig).
QC 03_Output/<run>/qc/sac29_montage.png: blue = crystal, orange = sac before, yellow = sac after.
usage: python 29_sac_envelope.py <run> [z_um ...]
"""
import sys, json
import numpy as np, tifffile, cc3d, edt
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from xtal_lib import RUNS, ROOT, load, proc_dir, NT

R_FREE, R_CELL = 30, 8          # 10 nm voxels
run = sys.argv[1]; zextra = [float(z) for z in sys.argv[2:]]
D = proc_dir(run); Q = ROOT / f"03_Output/{run}/qc"; Q.mkdir(parents=True, exist_ok=True)
n = dict(np.load(D / "native_occ10.npz"))
sac0 = n.get("sac_orig", n["sac"]); occ = n["crystal"]
b = n["bbox10"]; lo = json.load(open(D / "crop10.json"))["lo10"]
L = load(D / "lab10")
raw = tifffile.memmap(RUNS[run]["bin2"])
sac = sac0.copy()
nz = occ.shape[0]; added = 0; HALO = 32
for z0 in range(0, nz, 64):
    z1 = min(z0 + 64, nz); a0, a1 = max(z0 - HALO, 0), min(z1 + HALO, nz)
    cr = occ[a0:a1].astype(np.float32) > 0.5
    if not cr[z0 - a0:z1 - a0].any():
        continue
    g = np.asarray(raw[lo[0] + b[0][0] + a0:lo[0] + b[0][0] + a1, lo[1] + b[1][0]:lo[1] + b[1][1],
                       lo[2] + b[2][0]:lo[2] + b[2][1]], np.float32)[:, :cr.shape[1], :cr.shape[2]]
    res = np.array([np.argmax(np.bincount(s[::3, ::3].astype(np.uint8).ravel(), minlength=256)[150:]) + 150 for s in g])
    g = ndi.gaussian_filter(g, (0, 1, 1))
    tissue = g < (res[:, None, None] - 20)
    lab = L[b[0][0] + a0:b[0][0] + a1, b[1][0]:b[1][1], b[2][0]:b[2][1]][:, :cr.shape[1], :cr.shape[2]]
    d = edt.edt(~cr, parallel=NT)
    incell = (lab >= 10) & (lab < 30); nuc = lab >= 30
    cand = tissue & ~cr & ~nuc & np.where(incell, d <= R_CELL, d <= R_FREE)
    cand |= sac0[a0:a1].astype(np.float32) > 0.5
    comp = cc3d.connected_components(cand | cr, connectivity=26)
    keep = np.unique(comp[cr]); keep = keep[keep > 0]
    new = np.isin(comp, keep) & cand & ~cr
    blk = sac[z0:z1]; nb = new[z0 - a0:z1 - a0] & (blk.astype(np.float32) <= 0.5)
    blk[nb] = 1.0; added += int(nb.sum())
    del g, tissue, lab, d, cand, comp, new, cr
n["sac_orig"] = sac0; n["sac"] = sac
np.savez_compressed(D / "native_occ10.npz", **n)
v0 = sum(float((sac0[z:z + 64].astype(np.float32) > 0.5).sum()) for z in range(0, nz, 64)) * 1e-6
v1 = sum(float((sac[z:z + 64].astype(np.float32) > 0.5).sum()) for z in range(0, nz, 64)) * 1e-6
E = json.load(open(D / "native_edges.json")); E["sac_envelope_added_um3"] = round(added * 1e-6, 2)
json.dump(E, open(D / "native_edges.json", "w"), indent=1)
print(run, f"sac {v0:.2f} -> {v1:.2f} um3 (+{added * 1e-6:.2f})", flush=True)

# QC montage: 8 slices through the crystal + requested z (um)
zz = np.nonzero([occ[z].max() > 0.5 for z in range(nz)])[0]
zs = list(np.linspace(zz.min(), zz.max(), 10).astype(int)[1:-1]) + [int(round(z / 0.01)) - b[0][0] for z in zextra]
tiles = []
for z in zs:
    if not 0 <= z < nz:
        continue
    gi = np.asarray(raw[lo[0] + b[0][0] + z, lo[1] + b[1][0]:lo[1] + b[1][1], lo[2] + b[2][0]:lo[2] + b[2][1]])[:occ.shape[1], :occ.shape[2]]
    rgb = np.stack([gi] * 3, -1).astype(np.uint8)
    for m, col in ((occ[z] > 0.5, (86, 180, 233)), (sac0[z] > 0.5, (230, 159, 0)), (sac[z] > 0.5, (240, 228, 66))):
        rgb[m & ~ndi.binary_erosion(m)] = col
    ys, xs = np.nonzero(occ[z] > 0.5)
    if ys.size:
        rgb = rgb[max(ys.min() - 60, 0):ys.max() + 60, max(xs.min() - 60, 0):xs.max() + 60]
    tiles.append((z, Image.fromarray(rgb)))
tw = 600; rows = []
for z, t in tiles:
    s = tw / t.width; rows.append((z, t.resize((tw, max(1, int(t.height * s))))))
cols = 2; H = [max(r[1].height for r in rows[k:k + cols]) for k in range(0, len(rows), cols)]
M = Image.new("RGB", (cols * tw, sum(h + 18 for h in H)), (20, 20, 20)); dr = ImageDraw.Draw(M); y = 0
for k in range(0, len(rows), cols):
    for j, (z, t) in enumerate(rows[k:k + cols]):
        M.paste(t, (j * tw, y + 18)); dr.text((j * tw + 4, y + 3), f"z {(z + b[0][0]) * 0.01:.2f} um", fill=(230, 230, 230))
    y += H[k // cols] + 18
M.save(Q / "sac29_montage.png"); print("montage", Q / "sac29_montage.png", flush=True)
