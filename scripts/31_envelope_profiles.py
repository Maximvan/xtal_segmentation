"""31 - Sac band + membrane on the crystal sides that face resin, from grey profiles along the crystal surface normal.

Why: the user (2026-12-04) pointed at cM z 7.64 and run0910 z 3.93: the sac and its membrane go all the way around the
crystal and the cell covers it, but the labels stop and leave the crystal bare. Profiles (diag/radial_profiles.py)
show, where the labels stop, going outward from the crystal edge:
    crystal (dark) -> sac band (lighter, 30-100 nm) -> dark dip = membrane -> resin / protective layer
while a missed crystal edge stays at crystal grey (no band) and a plain blurred edge rises to resin without a dip.
Rule, per slice, per crystal edge pixel, walking outward along the smoothed normal (max R_MAX):
  * stop at an existing cell / nucleus label (that side is covered) -> nothing added
  * stop at resin: grey >= T_RES for >= RUN_RES consecutive steps, or at the canvas / protective layer (>235 / <40)
  * layer = from the first step clearly lighter than the crystal (>= c_med + 0.2 (r_med - c_med)) to the resin;
    accepted if >= MIN_LAYER (30 nm) thick (a blurred edge is thinner; a missed crystal edge is not lighter)
  * a dark dip after the band (>= DIP below the band maximum) = membrane, up to the resin -> nearest cell (else sac);
    the rest of the layer -> sac. The sac never touches resin (user 2026-12-04: "the sac can't exist without membrane
    around it"): the outer MEM_MIN px (20 nm) of every added layer is membrane even where the dip is not resolved
Decided per stretch of crystal edge (~300 nm): if >= 35 % of its open lines show band + dip, every pixel whose nearest
edge point lies in that stretch gets band / membrane at the stretch's measured thickness (continuous layer, no comb);
z-consistency (majority over 5 slices). Existing labels are never overwritten. Nothing is applied here: the result goes to
02_Processed/<run>/envelope31.npz + QC 03_Output/<run>/qc/envelope31_montage.png for review.
usage: python 31_envelope_profiles.py <run> [z_um ...]
"""
import sys, json
import numpy as np, tifffile
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from xtal_lib import RUNS, ROOT, load, proc_dir

R_MAX, RUN_RES, DIP = 30, 6, 12            # 10 nm steps / grey levels
R_TIP, TIP_FRAC = 100, 0.5                 # user 2026-12-04 (cM end, z 10.0: sac cap 0.5-1 um thick): reach 1 um in slices
                                           # where the crystal is < 50 % of its largest cross-section (the ends)
STRETCH, FRAC, MIN_LAYER, MEM_FRAC, MEM_MIN = 31, 0.5, 3, 0.3, 2                  # px (~300 nm) of crystal edge per decision; share of its open lines with band + dip
run = sys.argv[1]; zextra = [float(z) for z in sys.argv[2:]]
D = proc_dir(run); Q = ROOT / f"03_Output/{run}/qc"
SRC = "_before35" if (D / "native_occ10_before35.npz").exists() else ""      # 35 applies on top of this state
n = np.load(D / f"native_occ10{SRC}.npz"); b = n["bbox10"]; lo = json.load(open(D / "crop10.json"))["lo10"]
occ, sac0 = n["crystal"], n["sac"]
L = load(D / f"lab10{SRC}"); raw = tifffile.memmap(RUNS[run]["bin2"])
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
T_RES = r_med - 0.15 * (r_med - c_med); T_BAND = c_med + 0.2 * (r_med - c_med); T_SACMAX = c_med + 0.5 * (r_med - c_med)
print(f"{run}: crystal {c_med:.0f}, resin {r_med:.0f} -> resin from {T_RES:.0f}, band >= {T_BAND:.0f}, dip >= {DIP}", flush=True)

S = np.arange(1, R_MAX + 1)
stats = dict(edge=0, covered=0, accepted=0)
G3 = np.asarray(raw[lo[0] + b[0][0]:lo[0] + b[0][0] + nz, lo[1] + b[1][0]:lo[1] + b[1][1], lo[2] + b[2][0]:lo[2] + b[2][1]])[:, :ny, :nx]
L3 = L[b[0][0]:b[0][0] + nz, b[1][0]:b[1][1], b[2][0]:b[2][1]][:, :ny, :nx]
OC3 = occ.astype(np.float32) > 0.5 if occ.dtype != bool else occ
S03 = sac0.astype(np.float32) > 0.5 if sac0.dtype != bool else sac0


def envelope(G, OC, S0, LB, tag, reach):
    """the per-slice rule on 3D arrays, slices along axis 0, search reach[z] px; returns (sac, mem) in the same orientation"""
    nz, ny, nx = OC.shape
    add_sac = np.zeros(OC.shape, bool); add_mem = np.zeros(OC.shape, np.uint8)
    for z in range(nz):
        cr = np.ascontiguousarray(OC[z])
        if cr.sum() < 200:
            continue
        g = ndi.gaussian_filter(np.ascontiguousarray(G[z]).astype(np.float32), 1.0); l = np.ascontiguousarray(LB[z])
        s0 = np.ascontiguousarray(S0[z]); R_MAX = int(reach[z]); S = np.arange(1, R_MAX + 1)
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
        TIP = R_MAX > 30
        if TIP:   # crystal end (cM z 10.0, profiles_z10.00.png): the sac cap (grey ~120-135, then the membrane dip, then
                  # resin) is LABELLED AS CELL there; cell labels do not stop the line, only a nucleus does; the band
                  # must be sac-grey (not brighter cytoplasm) -> the band becomes sac, the membrane stays with the cell
            nuchit = lab >= 30
            stopnuc = np.where(nuchit.any(1), np.argmax(nuchit, 1), R_MAX)
            covered = stopnuc < stopres
        else:
            covered = stopcell < stopres      # a cell label before the resin (lines hitting nothing are not covered)
        stats["covered"] += int(covered.sum())
        cand = np.nonzero(~covered & (stopres >= 3) & (stopres < R_MAX))[0]
        DP = np.zeros(len(ey), bool)
        acc = np.zeros(len(ey), bool); K0 = np.zeros(len(ey), np.float32); K1 = np.zeros(len(ey), np.float32)
        for e in cand:
            r = stopres[e]
            f = int(np.argmax(~incr[e]))                 # first step outside the crystal (rounding near the edge)
            if r - f < 3 or incr[e, f:r].any():
                continue
            p = prof[e, :r].copy(); p[:f] = p[f]
            above = np.nonzero(p[f:] >= T_BAND)[0]
            if not above.size:
                continue
            k_in = f + int(above[0])                      # layer starts: first step clearly lighter than the crystal
            if r - k_in < MIN_LAYER:                      # thinner than a blurred edge -> nothing
                continue
            if TIP and np.median(p[k_in:r]) > T_SACMAX:   # brighter than sac: cytoplasm, not a sac cap
                continue
            km = k_in + int(np.argmin(p[k_in:r])); kb = k_in + int(np.argmax(p[k_in:km + 1]))   # dip first, band max before it
            k0 = r                                         # membrane start (default: none)
            if km > kb and p[kb] - p[km] >= DIP:           # a dark dip after the band = membrane, up to the resin
                half = (p[kb] + p[km]) / 2; k0 = km
                while k0 > kb and p[k0 - 1] < half:
                    k0 -= 1
                DP[e] = True
            acc[e] = True; K0[e] = S[k0 - 1] if k0 > 0 else 0; K1[e] = S[r - 1]   # distances (px) from the crystal edge
        stats["accepted"] += int(acc.sum())
        # decide per STRETCH of edge (~300 nm): accepted if >= FRAC of its open (uncovered) lines show band + dip;
        # band / membrane thickness = local mean of the accepted lines
        if acc.any():
            isc = np.zeros(len(ey), bool); isc[cand] = True
            def box(v):
                im = np.zeros((ny, nx), np.float32); im[ey, ex] = v
                return ndi.uniform_filter(im, STRETCH)[ey, ex]
            nc, na = box(isc), box(acc)
            ok = isc & (na >= FRAC * np.maximum(nc, 1e-6)) & (nc * STRETCH ** 2 >= 5)
            k1l = box(acc * K1) / np.maximum(na, 1e-6)
            nd = box(DP); okm = nd >= MEM_FRAC * np.maximum(na, 1e-6)       # stretch has a membrane
            k0l = np.where(okm, box(DP * K0) / np.maximum(nd, 1e-6), k1l)    # membrane start: mean over lines WITH a dip
            k0l = np.minimum(k0l, k1l - MEM_MIN)          # the sac never touches resin: always >= MEM_MIN px membrane outside it
            stl = stopres.astype(np.float32)
            # every pixel near the crystal takes the decision of its nearest crystal-edge point
            d, (jy, jx) = ndi.distance_transform_edt(~cr, return_indices=True)
            EI = np.full((ny, nx), -1, np.int64); EI[ey, ex] = np.arange(len(ey))
            near = (d > 0) & (d <= R_MAX)
            pe = np.where(near, EI[jy, jx], -1); v = pe >= 0
            pe_ = np.where(v, pe, 0)
            okp = v & ok[pe_] & (d <= stl[pe_])          # never past the start of the resin
            band = okp & (d <= k0l[pe_]); mem = okp & (d > k0l[pe_]) & (d <= k1l[pe_])
            free = ~cr & ~s0 & ((l < 30) if TIP else (l < 10))   # TIP: the sac cap may be taken back from the cell
            band &= free; mem &= free
            add_sac[z] = band
            if mem.any():
                cid = np.full((ny, nx), 255, np.uint8)
                if ((l >= 10)).any():
                    cl = np.where((l >= 10) & (l < 30), l, 0); cl[l >= 30] = l[l >= 30] - 20
                    di, (cy_, cx_) = ndi.distance_transform_edt(cl == 0, return_indices=True)
                    nearc = cl[cy_, cx_].astype(np.uint8); cid = np.where(di < 300, nearc, 255).astype(np.uint8)
                add_mem[z][mem] = cid[mem]
    k5 = np.ones((5, 1, 1)) / 5          # consistency over 5 neighbouring slices
    add_sac = ndi.convolve(add_sac.astype(np.float32), k5, mode="nearest") >= 0.55
    memb = ndi.convolve((add_mem > 0).astype(np.float32), k5, mode="nearest") >= 0.55
    mid = ndi.grey_dilation(add_mem, size=(5, 1, 1)); add_mem = np.where(memb, mid, 0).astype(np.uint8)
    add_sac &= add_mem == 0
    print(f"  {tag}: sac +{add_sac.sum() * 1e-6:.2f} um3, membrane +{(add_mem > 0).sum() * 1e-6:.2f} um3; {stats}", flush=True)
    return add_sac, add_mem


area = OC3.sum((1, 2)); rz = np.where(area < TIP_FRAC * area.max(), R_TIP, R_MAX)
print(f"crystal ends (reach {R_TIP * 10} nm): z slices {np.nonzero(rz == R_TIP)[0].tolist()[:3]}...{np.nonzero(rz == R_TIP)[0].tolist()[-3:]}", flush=True)
add_sac, add_mem = envelope(G3, OC3, S03, L3, "z slices", rz)
# side-slice results are used only where the z-slice search cannot reach: beyond R_MAX in-plane from the crystal of
# that z slice (above / below the crystal ends); the sides already decided in z slices stay as the user approved them
cap = np.ones(OC3.shape, bool)
for z in range(nz):
    if OC3[z].any():
        cap[z] = ndi.distance_transform_edt(~OC3[z]) > rz[z]
# ... and only at the ends: the end slices themselves and the slices beyond the crystal (review 2026-12-04: side-slice
# results in the middle of the crystal landed as speckles in the cytoplasm)
zc = np.nonzero(area > 0)[0]; endz = (rz == R_TIP); endz[:zc.min()] = True; endz[zc.max() + 1:] = True
cap &= endz[:, None, None]
for ax in (1, 2):                         # side slices: the crystal ends
    t = lambda A: np.moveaxis(A, ax, 0)
    s_, m_ = envelope(t(G3), t(OC3), t(S03), t(L3), "y slices" if ax == 1 else "x slices", np.full(OC3.shape[ax], R_TIP))
    s_, m_ = np.moveaxis(s_, 0, ax) & cap, np.where(cap, np.moveaxis(m_, 0, ax), 0)
    print(f"    used at the crystal ends: sac +{s_.sum() * 1e-6:.2f} um3, membrane +{(m_ > 0).sum() * 1e-6:.2f} um3", flush=True)
    add_mem = np.where(add_mem > 0, add_mem, m_); add_sac |= s_
    del s_, m_
add_sac &= add_mem == 0
# closure (user: "the sac can't exist without membrane around it"): wherever any sac (current or added) would still
# touch resin / unlabelled space, the MEM_MIN px ring just outside it becomes membrane (nearest cell, else 255)
ring_tot = 0
for z in range(nz):
    sa = (sac0[z].astype(np.float32) > 0.5) | add_sac[z]
    if not sa.any():
        continue
    cr = occ[z].astype(np.float32) > 0.5; l = lab_slice(z)
    ring = (ndi.distance_transform_edt(~sa) <= MEM_MIN) & ~sa & ~cr & (l < 10) & (add_mem[z] == 0)
    if not ring.any():
        continue
    cid = np.full((ny, nx), 255, np.uint8); cl = np.where((l >= 10) & (l < 30), l, 0); cl[l >= 30] = l[l >= 30] - 20
    if cl.any():
        di, (cy_, cx_) = ndi.distance_transform_edt(cl == 0, return_indices=True)
        cid = np.where(di < 300, cl[cy_, cx_], 255).astype(np.uint8)
    add_mem[z][ring] = cid[ring]; ring_tot += int(ring.sum())
print(f"closure: {ring_tot * 1e-6:.2f} um3 membrane added outside sac that touched resin", flush=True)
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
