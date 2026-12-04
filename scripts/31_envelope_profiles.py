"""31 - Sac band + membrane on the crystal sides that face resin, from grey profiles along the crystal surface normal.

Why: the user (2026-12-04) pointed at cM z 7.64 and run0910 z 3.93: the sac and its membrane go all the way around the
crystal and the cell covers it, but the labels stop and leave the crystal bare. Profiles (diag/radial_profiles.py)
show, where the labels stop, going outward from the crystal edge:
    crystal (dark) -> sac band (lighter, 30-100 nm) -> dark dip = membrane -> resin / protective layer
while a missed crystal edge stays at crystal grey (no band) and a plain blurred edge rises to resin without a dip.
Rule, per slice, per crystal edge pixel, walking outward along the smoothed normal (max R_MAX):
  * stop at an existing cell / nucleus label (that side is covered) -> nothing added
  * stop at resin: grey >= T_RES for >= RUN_RES consecutive steps, or at the canvas / protective layer (>235 / <40)
  * accept only if before the stop there is a BAND (max >= c_med + 0.3 (r_med - c_med)) followed by a DIP
    (local minimum >= DIP below the band maximum and below what follows it)
  * band (edge .. start of the dip) -> sac; dip (falling flank .. rising flank) -> membrane -> nearest cell (else sac)
Rasterised along the normals, gaps closed (closing r 2 px + holes between crystal and new layer), z-consistency
(majority over 5 slices). Existing labels are never overwritten. Nothing is applied here: the result goes to
02_Processed/<run>/envelope31.npz + QC 03_Output/<run>/qc/envelope31_montage.png for review.
usage: python 31_envelope_profiles.py <run> [z_um ...]
"""
import sys, json
import numpy as np, tifffile
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from xtal_lib import RUNS, ROOT, load, proc_dir

R_MAX, RUN_RES, DIP = 30, 6, 12            # 10 nm steps / grey levels
run = sys.argv[1]; zextra = [float(z) for z in sys.argv[2:]]
D = proc_dir(run); Q = ROOT / f"03_Output/{run}/qc"
n = np.load(D / "native_occ10.npz"); b = n["bbox10"]; lo = json.load(open(D / "crop10.json"))["lo10"]
occ, sac0 = n["crystal"], n["sac"]
L = load(D / "lab10"); raw = tifffile.memmap(RUNS[run]["bin2"])
nz, ny, nx = occ.shape
def lab_slice(z):
    return L[b[0][0] + z, b[1][0]:b[1][1], b[2][0]:b[2][1]][:ny, :nx]
def grey(z):
    g = np.asarray(raw[lo[0] + b[0][0] + z, lo[1] + b[1][0]:lo[1] + b[1][1], lo[2] + b[2][0]:lo[2] + b[2][1]], np.float32)
    return g[:ny, :nx]

# sample grey levels: crystal, resin (labelled resin 300-1000 nm from the crystal)
rng = np.random.default_rng(0); Gc, Gr = [], []
for z in range(0, nz, max(1, nz // 40)):
    cr = occ[z].astype(np.float32) > 0.5
    if cr.sum() < 1000:
        continue
    g = ndi.gaussian_filter(grey(z), 1.0); l = lab_slice(z); d = ndi.distance_transform_edt(~cr)
    for m, X in ((ndi.binary_erosion(cr, iterations=5), Gc), ((l == 1) & (d > 30) & (d < 100) & (g > 40) & (g < 235), Gr)):
        v = g[m]
        if v.size:
            X.append(rng.choice(v, min(20000, v.size), replace=False))
c_med, r_med = float(np.median(np.concatenate(Gc))), float(np.median(np.concatenate(Gr)))
T_RES = r_med - 0.15 * (r_med - c_med); T_BAND = c_med + 0.3 * (r_med - c_med)
print(f"{run}: crystal {c_med:.0f}, resin {r_med:.0f} -> resin from {T_RES:.0f}, band >= {T_BAND:.0f}, dip >= {DIP}", flush=True)

S = np.arange(1, R_MAX + 1)
add_sac = np.zeros(occ.shape, bool); add_mem = np.zeros(occ.shape, np.uint8)     # membrane: cell id (or 255 = sac)
stats = dict(edge=0, covered=0, accepted=0)
for z in range(nz):
    cr = occ[z].astype(np.float32) > 0.5
    if cr.sum() < 200:
        continue
    g = ndi.gaussian_filter(grey(z), 1.0); l = lab_slice(z); s0 = sac0[z].astype(np.float32) > 0.5
    sd = ndi.distance_transform_edt(~cr) - ndi.distance_transform_edt(cr)
    gy, gx = np.gradient(ndi.gaussian_filter(sd, 4))
    ey, ex = np.nonzero(cr & ~ndi.binary_erosion(cr))
    nn = np.hypot(gy[ey, ex], gx[ey, ex]) + 1e-9; uy, ux = gy[ey, ex] / nn, gx[ey, ex] / nn
    PY = ey[:, None] + S[None] * uy[:, None]; PX = ex[:, None] + S[None] * ux[:, None]
    iy = np.clip(np.rint(PY).astype(int), 0, ny - 1); ix = np.clip(np.rint(PX).astype(int), 0, nx - 1)
    prof = ndi.map_coordinates(g, [PY, PX], order=1, mode="nearest")
    lab = l[iy, ix]; incr = cr[iy, ix]
    stats["edge"] += len(ey)
    cellhit = (lab >= 10)
    res = prof >= T_RES
    # first step of a run of RUN_RES resin steps
    rr = np.ones_like(res)
    for k in range(RUN_RES):
        rr[:, :R_MAX - k] &= res[:, k:]
    rr[:, R_MAX - RUN_RES + 1:] = False
    bound = (prof > 235) | (prof < 40)
    stopres = np.where((rr | bound).any(1), np.argmax(rr | bound, 1), R_MAX)
    stopcell = np.where(cellhit.any(1), np.argmax(cellhit, 1), R_MAX)
    covered = stopcell < stopres          # a cell label before the resin (lines hitting nothing are not covered)
    stats["covered"] += int(covered.sum())
    cand = np.nonzero(~covered & (stopres >= 3) & (stopres < R_MAX))[0]
    if cand.size:
        ids = np.unique(l[l >= 10][(l[l >= 10] < 30)]) if (l >= 10).any() else []
        if len(ids):
            cl = np.where((l >= 10) & (l < 30), l, 0); cl[(l >= 30)] = l[l >= 30] - 20
            di, (ny_, nx_) = ndi.distance_transform_edt(cl == 0, return_indices=True)
    for e in cand:
        r = stopres[e]
        f = int(np.argmax(~incr[e]))                 # first step outside the crystal (rounding near the edge)
        if r - f < 3 or incr[e, f:r].any():
            continue
        p = prof[e, :r].copy(); p[:f] = p[f]
        above = np.nonzero(p[f:] >= T_BAND)[0]
        if not above.size:
            continue
        k_in = f + int(above[0])                      # band starts: first step clearly above crystal grey
        km = k_in + int(np.argmin(p[k_in:]))          # deepest point after it = membrane
        kb = f + int(np.argmax(p[f:km + 1])); bmax, pmin = p[kb], p[km]
        after = max(p[km:].max(), prof[e, min(r, R_MAX - 1)] if r < R_MAX else T_RES)
        if km == kb or bmax - pmin < DIP or after - pmin < DIP:
            continue
        # membrane = where the profile is below half-way between band max and dip min / dip min and what follows
        half1 = (bmax + pmin) / 2; half2 = (pmin + max(after, T_RES)) / 2
        k0 = km
        while k0 > kb and p[k0 - 1] < half1:
            k0 -= 1
        k1 = km
        while k1 + 1 < R_MAX and prof[e, k1 + 1] < half2 and k1 + 1 < r + 3:
            k1 += 1
        stats["accepted"] += 1
        yy, xx = iy[e, :k0], ix[e, :k0]; add_sac[z, yy, xx] = True
        my, mx = iy[e, k0:k1 + 1], ix[e, k0:k1 + 1]
        cid = 255
        if len(ids):
            dd = di[my[0], mx[0]]
            if dd < 300:                                  # nearest cell within 3 um in this slice
                cid = int(cl[ny_[my[0], mx[0]], nx_[my[0], mx[0]]])
        add_mem[z, my, mx] = cid
    # gaps between neighbouring normals; never on crystal / existing labels
    free = ~cr & ~s0 & (l < 10)
    a = ndi.binary_closing(add_sac[z] | (add_mem[z] > 0), np.ones((5, 5), bool)) | add_sac[z] | (add_mem[z] > 0)
    a = ndi.binary_fill_holes(a | cr) & ~cr
    newpix = a & ~add_sac[z] & (add_mem[z] == 0) & free
    add_sac[z] |= newpix & (ndi.distance_transform_edt(~cr) <= 12)   # gap pixels next to the crystal: sac band
    add_sac[z] &= free; add_mem[z][~free] = 0
    if z % 200 == 0:
        print(f"  z {z}/{nz}: edge points {stats['edge']}, covered by a cell {stats['covered']}, accepted {stats['accepted']}", flush=True)
# z-consistency: keep a voxel if present in >= 3 of 5 slices around it
k5 = np.ones((5, 1, 1)) / 5
add_sac = ndi.convolve(add_sac.astype(np.float32), k5, mode="nearest") >= 0.55
memb = ndi.convolve((add_mem > 0).astype(np.float32), k5, mode="nearest") >= 0.55
mid = ndi.grey_dilation(add_mem, size=(5, 1, 1)); add_mem = np.where(memb, mid, 0).astype(np.uint8)
add_sac &= add_mem == 0
print(run, f"accepted {stats['accepted']} of {stats['edge']} edge points ({stats['covered']} already covered by a cell); "
      f"sac +{add_sac.sum() * 1e-6:.2f} um3, membrane +{(add_mem > 0).sum() * 1e-6:.2f} um3", flush=True)
np.savez_compressed(D / "envelope31.npz", sac=add_sac, mem=add_mem, bbox10=b)

# QC: raw | overlay at the requested z + 6 through the crystal
zz = np.nonzero([occ[z].max() > 0.5 for z in range(nz)])[0]
zs = [int(round(z / 0.01)) - b[0][0] for z in zextra] + list(np.linspace(zz.min(), zz.max(), 8).astype(int)[1:-1])
tiles = []
for z in zs:
    if not 0 <= z < nz:
        continue
    g = grey(z).clip(0, 255).astype(np.uint8); cr = occ[z] > 0.5; s0 = sac0[z] > 0.5; l = lab_slice(z)
    ov = np.stack([g] * 3, -1).astype(np.float32)
    ov[add_sac[z]] = ov[add_sac[z]] * 0.4 + np.array([240, 228, 66]) * 0.6
    mm = add_mem[z] > 0; ov[mm] = ov[mm] * 0.3 + np.array([255, 255, 255]) * 0.7
    for m, col in ((cr, (86, 180, 233)), (s0, (230, 159, 0)), ((l >= 10) & (l < 30), (204, 121, 167))):
        ov[m & ~ndi.binary_erosion(m)] = col
    ys, xs = np.nonzero(cr)
    if not ys.size:
        continue
    sl = (slice(max(ys.min() - 60, 0), ys.max() + 60), slice(max(xs.min() - 60, 0), xs.max() + 60))
    a_ = np.stack([g[sl]] * 3, -1); b_ = ov[sl].astype(np.uint8)
    t = np.concatenate([a_, np.full((a_.shape[0], 6, 3), 20, np.uint8), b_], 1)
    im = Image.fromarray(t); s = min(1.0, 1800 / im.width); im = im.resize((int(im.width * s), int(im.height * s)))
    ImageDraw.Draw(im).text((6, 4), f"z {(z + b[0][0]) * 0.01:.2f} um", fill=(255, 0, 0)); tiles.append(im)
W = max(t.width for t in tiles); M = Image.new("RGB", (W, sum(t.height + 6 for t in tiles)), (20, 20, 20)); y = 0
for t in tiles:
    M.paste(t, (0, y)); y += t.height + 6
M.save(Q / "envelope31_montage.png"); print("montage", Q / "envelope31_montage.png", flush=True)
