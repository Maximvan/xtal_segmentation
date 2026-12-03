"""29 - Complete the sac (vacuole around the crystal) incl. its membrane, at 10 nm, in native_occ10 (used by 10).

The user (2026-12-03): "it misses a lot of the sac and the membrane around the sac". In the images the sac is a smooth
mid-grey band directly around the crystal (darker than resin / cytoplasm, lighter than the crystal) with a thin dark
membrane on its outside. v2 (after v1 made a ring in the darker resin halo and speckles in the cytoplasm), purely from
the image, no trained classifier and no imposed shell:
  * grey g2 = 10 nm image smoothed 20 nm. Sac grey statistics from this sample's existing sac (median s_med, 2nd
    percentile s_lo); resin median r_med (labelled resin 300-1000 nm from the crystal, saturated padding excluded); cytoplasm median c_med (in cells, 300-1000 nm from the crystal)
  * outside cells: sac-like if s_lo <= g2 < (s_med + resin) / 2     (halfway to resin: excludes the shading halo)
  * inside cells : sac-like if s_lo <= g2 < (s_med + c_med) / 2     (only if c_med - s_med >= MIN_CONTRAST, else none)
  * never crystal or nucleus; within R_FREE of the crystal; per-slice opening r = 3 (30 nm) removes thin membranes and
    specks; kept only when 6-connected to the crystal / existing sac; in cells, added parts that stick out of the
    crystal+sac shape narrower than 200 nm (opening r = 100 nm: attached organelles) are dropped
  * membrane: voxels <= 20 nm outside the new sac that are darker than the band threshold (the dark rim) are added
Existing sac is kept (only additions). native_occ10.npz: sac updated, original kept as sac_orig (rerun starts from it).
QC 03_Output/<run>/qc/sac29_montage.png: blue = crystal, orange = sac before, yellow = sac after.
usage: python 29_sac_envelope.py <run> [z_um ...]
"""
import sys, json
import numpy as np, tifffile, cc3d, edt
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from xtal_lib import RUNS, ROOT, load, proc_dir, NT

R_FREE = 30                     # 10 nm voxels (300 nm)
run = sys.argv[1]; zextra = [float(z) for z in sys.argv[2:]]
D = proc_dir(run); Q = ROOT / f"03_Output/{run}/qc"; Q.mkdir(parents=True, exist_ok=True)
n = dict(np.load(D / "native_occ10.npz"))
sac0 = n.get("sac_orig", n["sac"]); occ = n["crystal"]
b = n["bbox10"]; lo = json.load(open(D / "crop10.json"))["lo10"]
L = load(D / "lab10")
raw = tifffile.memmap(RUNS[run]["bin2"])
sac = sac0.copy()
nz = occ.shape[0]; added = 0; HALO = 32


def slab(a0, a1):
    """crystal, smoothed grey, local std, tissue mask, labels, distance to crystal for slices a0..a1"""
    cr = occ[a0:a1].astype(np.float32) > 0.5
    g = np.asarray(raw[lo[0] + b[0][0] + a0:lo[0] + b[0][0] + a1, lo[1] + b[1][0]:lo[1] + b[1][1],
                       lo[2] + b[2][0]:lo[2] + b[2][1]], np.float32)[:, :cr.shape[1], :cr.shape[2]]
    res = np.array([np.argmax(np.bincount(s_[::3, ::3].astype(np.uint8).ravel(), minlength=256)[150:]) + 150 for s_ in g])
    g = ndi.gaussian_filter(g, (0, 1, 1)); m = ndi.gaussian_filter(g, (0, 2, 2))
    sd = np.sqrt(np.maximum(ndi.gaussian_filter(g * g, (0, 2, 2)) - m * m, 0))
    lab = L[b[0][0] + a0:b[0][0] + a1, b[1][0]:b[1][1], b[2][0]:b[2][1]][:, :cr.shape[1], :cr.shape[2]]
    g = ndi.gaussian_filter(g, (0, 1, 1))  # total smoothing ~20 nm
    return cr, g, sd, g < (res[:, None, None] - 20), lab, edt.edt(~cr, parallel=NT), res


MIN_CONTRAST = 15
R_BUMP = 10                     # 100 nm: in-cell additions sticking out of (crystal + sac) narrower than 200 nm are dropped


def open2d(m, r):
    """per-slice binary opening with a disk of radius r (via distance transforms)"""
    out = np.zeros_like(m)
    for k in range(m.shape[0]):
        if m[k].any():
            er = edt.edt(m[k], parallel=NT) > r
            out[k] = edt.edt(~er, parallel=NT) <= r if er.any() else False
    return out


# sample statistics: sac grey (existing sac >= 20 nm from the crystal) and cytoplasm grey (300-1000 nm from it)
rng = np.random.default_rng(0); Gs, Gc, Rs = [], [], []
for z0 in range(0, nz, 256):
    z1 = min(z0 + 64, nz); cr, g, sd, tis, lab, d, res = slab(z0, z1)
    if not cr.any():
        continue
    ms = (sac0[z0:z1].astype(np.float32) > 0.5) & (d >= 2) & ~cr
    mc = (lab >= 10) & (lab < 30) & (d > R_FREE) & (d <= 100)
    mr = (lab == 1) & (d > R_FREE) & (d <= 100) & (g < 250)       # resin near (not at) the crystal, no saturated padding
    for m_, X in ((ms, Gs), (mc, Gc), (mr, Rs)):
        idx = np.flatnonzero(m_)
        if idx.size:
            X.append(g.ravel()[rng.choice(idx, min(40000, idx.size), replace=False)])
Gs, Gc, Rs = np.concatenate(Gs), np.concatenate(Gc), np.concatenate(Rs)
s_med, s_lo, c_med, r_med = (float(np.median(Gs)), float(np.percentile(Gs, 2)), float(np.median(Gc)), float(np.median(Rs)))
incell_ok = c_med - s_med >= MIN_CONTRAST
print(f"sac grey median {s_med:.0f} (2% {s_lo:.0f}); cytoplasm {c_med:.0f}; resin {r_med:.0f}; "
      f"in-cell sac/cytoplasm contrast {c_med - s_med:.0f} -> in-cell additions {'on' if incell_ok else 'OFF'}", flush=True)
for z0 in range(0, nz, 64):
    z1 = min(z0 + 64, nz); a0, a1 = max(z0 - HALO, 0), min(z1 + HALO, nz)
    if not (occ[z0:z1].max() > 0.5 if z1 > z0 else False):
        continue
    cr, g, sd, tissue, lab, d, res = slab(a0, a1)
    incell = (lab >= 10) & (lab < 30); nuc = lab >= 30
    thr = np.where(incell, (s_med + c_med) / 2 if incell_ok else -1.0, (s_med + r_med) / 2)
    band = (g >= s_lo) & (g < thr) & ~cr & ~nuc & (d <= R_FREE)
    band = open2d(band, 3)
    s0 = sac0[a0:a1].astype(np.float32) > 0.5
    cand = band | s0
    comp = cc3d.connected_components(cand | cr, connectivity=6)
    keep = np.unique(comp[cr]); keep = keep[keep > 0]
    new = np.isin(comp, keep) & cand & ~cr
    bump = new & incell & ~s0 & ~open2d(new | cr, R_BUMP)    # organelles attached to the envelope
    new &= ~bump
    comp = cc3d.connected_components(new | cr, connectivity=6)
    keep = np.unique(comp[cr]); keep = keep[keep > 0]; new = np.isin(comp, keep) & ~cr
    rim = ndi.binary_dilation(new, np.ones((1, 5, 5), bool)) & ~new & ~cr & ~nuc & (g < thr)
    new |= rim
    blk = sac[z0:z1]; nb = new[z0 - a0:z1 - a0] & (blk.astype(np.float32) <= 0.5)
    blk[nb] = 1.0; added += int(nb.sum())
    del g, sd, tissue, lab, d, cand, comp, new, cr, band, rim, thr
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
