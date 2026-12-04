"""36 - Move the crystal outline out to the real crystal edge where it stops short (run0910, 2026-12-04).
The user: "the crystal is a bit wider in the middle part, where there are no cells, the crystal line is just wrong there";
step 31 then filled that missed dark rim as sac. The edge of a blurred dark->light step lies at half-way grey, so:
  per slice, grey smoothed (sigma 1 px); T = (crystal + resin) / 2 (both measured in this sample)
  crystal grows (geodesic, from the current mask) into pixels darker than T, at most GROW px (250 nm) from the current
  crystal, never into cells / nuclei / the current sac; the grown rim is closed per slice and z-majority (3 of 5) smoothed.
Writes native_occ10 crystal (first version kept as native_occ10_before36.npz) and a review picture
03_Output/<run>/qc/crystal_edge36.png (raw | old outline blue + new outline yellow).
usage: python 36_crystal_edge.py <run> [apply=0|1] [z_um ...]   (apply 0: picture only)
"""
import sys, json, shutil
import numpy as np, tifffile
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
from xtal_lib import RUNS, ROOT, load, proc_dir

import os; GROW = int(os.environ.get("GROW", 25))   # px; tip of run0910 needs more (z 1.18 short by ~400 nm)
run, APPLY = sys.argv[1], int(sys.argv[2]); zextra = [float(z) for z in sys.argv[3:]]
D = proc_dir(run)
src = D / ("native_occ10_before36.npz" if (D / "native_occ10_before36.npz").exists() else "native_occ10.npz")
n = dict(np.load(src)); b = n["bbox10"]; lo = json.load(open(D / "crop10.json"))["lo10"]
occ, sac0 = n["crystal"], n["sac"]; L = load(D / "lab10"); raw = tifffile.memmap(RUNS[run]["bin2"])
nz, ny, nx = occ.shape
def lab_slice(z):
    return L[b[0][0] + z, b[1][0]:b[1][1], b[2][0]:b[2][1]][:ny, :nx]
def grey(z):
    return np.asarray(raw[lo[0] + b[0][0] + z, lo[1] + b[1][0]:lo[1] + b[1][1], lo[2] + b[2][0]:lo[2] + b[2][1]], np.float32)[:ny, :nx]
rng = np.random.default_rng(0); Gc, Gr = [], []
for z in range(0, nz, max(1, nz // 40)):
    cr = occ[z].astype(np.float32) > 0.5
    if cr.sum() < 1000:
        continue
    g = ndi.gaussian_filter(grey(z), 1.0); l = lab_slice(z); d = ndi.distance_transform_edt(~cr)
    for m, X in ((ndi.binary_erosion(cr, iterations=5), Gc), ((l == 1) & (d > 30) & (d < 100) & (g > 40) & (g < 235), Gr)):
        if m.any():
            v = g[m]; X.append(rng.choice(v, min(20000, v.size), replace=False))
c_med, r_med = float(np.median(np.concatenate(Gc))), float(np.median(np.concatenate(Gr)))
T = (c_med + r_med) / 2
print(f"{run}: crystal {c_med:.0f}, resin {r_med:.0f} -> edge at grey {T:.0f}", flush=True)

grow = np.zeros(occ.shape, bool)
for z in range(nz):
    cr = occ[z].astype(np.float32) > 0.5
    if cr.sum() < 200:
        continue
    g = ndi.gaussian_filter(grey(z), 1.0); l = lab_slice(z)
    allowed = (g < T) & (g > 40) & (l < 10) & ~(sac0[z].astype(np.float32) > 0.5) & (ndi.distance_transform_edt(~cr) <= GROW)
    new = ndi.binary_propagation(cr, mask=cr | allowed) & ~cr
    new = ndi.binary_opening(new | cr, iterations=1) & new          # no 1-px hairs
    grow[z] = new
grow = ndi.convolve(grow.astype(np.float32), np.ones((5, 1, 1)) / 5, mode="nearest") >= 0.55
grow &= ~(occ.astype(np.float32) > 0.5)
print(f"crystal grows by {grow.sum() * 1e-6:.2f} um3 (was {(occ.astype(np.float32) > 0.5).sum() * 1e-6:.1f} um3)", flush=True)

# review picture
F = ImageFont.truetype("/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf", 22)
BLUE, YEL = (86, 180, 233), (240, 228, 66)
zz = np.nonzero([occ[z].max() > 0.5 for z in range(nz)])[0]
zs = [int(round(z / 0.01)) - b[0][0] for z in zextra] + list(np.linspace(zz.min(), zz.max(), 6).astype(int)[1:-1])
tiles = []
for z in zs:
    if not 0 <= z < nz:
        continue
    g = grey(z); cr = occ[z].astype(np.float32) > 0.5; nw = cr | grow[z]
    base = np.stack([g] * 3, -1); ov = base.copy()
    for m, col in ((nw, YEL), (cr, BLUE)):
        ov[m & ~ndi.binary_erosion(m)] = col
    ys, xs = np.nonzero(nw)
    if not ys.size:
        continue
    sl = (slice(max(ys.min() - 40, 0), ys.max() + 40), slice(max(xs.min() - 40, 0), xs.max() + 40))
    t = np.concatenate([base[sl], np.full((base[sl].shape[0], 8, 3), 20), ov[sl]], 1).astype(np.uint8)
    im = Image.fromarray(t); s = min(1.0, 2400 / im.width); im = im.resize((int(im.width * s), int(im.height * s)))
    T_ = Image.new("RGB", (im.width, im.height + 30), (20, 20, 20)); T_.paste(im, (0, 30))
    ImageDraw.Draw(T_).text((6, 3), f"z {(z + b[0][0]) * 0.01:.2f} um    left raw | right: blue = crystal now, yellow = new crystal edge",
                            fill=(255, 255, 255), font=F)
    tiles.append(T_)
    # zooms (3x, full resolution) on the top and bottom edge in the middle of the crystal
    xm = int(np.median(xs)); col = np.nonzero(nw[:, xm])[0]
    zt = []
    for ye in (col.min(), col.max()):
        zsl = (slice(max(ye - 50, 0), ye + 50), slice(max(xm - 200, 0), xm + 200))
        zt.append(np.concatenate([base[zsl], np.full((base[zsl].shape[0], 4, 3), 20), ov[zsl]], 1))
    hh = max(a.shape[0] for a in zt); zt = [np.pad(a, ((0, hh - a.shape[0]), (0, 0), (0, 0))) for a in zt]
    zz_ = np.concatenate([zt[0], np.full((hh, 12, 3), 20), zt[1]], 1).astype(np.uint8)
    im = Image.fromarray(zz_); im = im.resize((im.width * 3 // 2, im.height * 3 // 2), Image.NEAREST)
    T_ = Image.new("RGB", (im.width, im.height + 30), (20, 20, 20)); T_.paste(im, (0, 30))
    ImageDraw.Draw(T_).text((6, 3), f"z {(z + b[0][0]) * 0.01:.2f} um zoom, middle of the crystal: top edge (raw | outlines)   bottom edge (raw | outlines)",
                            fill=(255, 255, 255), font=F)
    tiles.append(T_)
W = max(t.width for t in tiles); M = Image.new("RGB", (W, sum(t.height + 6 for t in tiles)), (20, 20, 20)); y = 0
for t in tiles:
    M.paste(t, (0, y)); y += t.height + 6
M.save(ROOT / f"03_Output/{run}/qc/crystal_edge36.png"); print("saved picture", M.size, flush=True)
if APPLY:
    if not (D / "native_occ10_before36.npz").exists():
        shutil.copy(D / "native_occ10.npz", D / "native_occ10_before36.npz")
    occ[grow] = 1; n["crystal"] = occ
    s = n["sac"]; s[grow] = 0; n["sac"] = s
    np.savez_compressed(D / "native_occ10.npz", **n); print("native_occ10 crystal updated", flush=True)
