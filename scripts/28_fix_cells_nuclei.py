"""28 - Complete cells and nuclei in the 10 nm labels (07: 1 resin, 2 crystal, 3 other tissue, 10+i cell, 30+i nucleus).

27 showed: (a) "other tissue" pieces attached to a selected cell are part of that cell (user, 2026-12-03: "it belongs
to the cell it is attached to"), (b) nuclei miss large lobes (run0110 cell 1: ~85 %) and light-chromatin patches
are cut out as holes. Fix:
  cells  : every other-tissue piece (20 nm, 6-connected) that touches a selected cell with >= MIN_CONTACT faces goes
           to the cell with the largest contact.
  nuclei : nucleus-like texture (linear classifier on smoothed grey + local std, trained on this sample's labelled
           nucleus vs cytoplasm) inside the cell, >= 150 nm from the crystal (sac band looks nucleus-like) and not
           sac; pieces connected (26) to the labelled nucleus, or >= LOBE_UM3 on their own, are added. Then holes
           (light chromatin) enclosed in 3D or in the XY section are filled, and the outline is smoothed
           at 10 nm. Nucleus stays inside its cell.
lab10.npz is updated (first original kept as lab10_before28.npz). QC: 03_Output/<run>/qc/fix28_montage.png
  (orange = nucleus before, blue = nucleus after, white = cell outline after, yellow fill = tissue added to a cell)
usage: python 28_fix_cells_nuclei.py <run> [z_um ...]
"""
import sys, json, shutil
import numpy as np, tifffile, cc3d, edt
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from xtal_lib import ROOT, load, save, proc_dir, NT

MIN_CONTACT = 500          # 20 nm voxel faces
LOBE_UM3 = 1.5             # separate nucleus-like piece inside the cell counted as a lobe
CR_GAP = 8                 # 20 nm voxels (160 nm) kept free of new nucleus around the crystal (sac band)
run = sys.argv[1]; zextra = [float(z) for z in sys.argv[2:] if not z.startswith("th=")]
D = proc_dir(run); Q = ROOT / f"03_Output/{run}/qc"; Q.mkdir(parents=True, exist_ok=True)
V = 0.02 ** 3
c = json.load(open(D / "crop10.json")); lo, hi = c["lo20"], c["hi20"]
if not (D / "lab10_before28.npz").exists():
    shutil.copy(D / "lab10.npz", D / "lab10_before28.npz")
L = load(D / "lab10_before28")                                  # always start from the original labels
L20 = L[::2, ::2, ::2]
img = tifffile.memmap(D / "img20.tif")
sh = tuple(min(a, h - l) for a, l, h in zip(L20.shape, lo, hi))
L20 = L20[:sh[0], :sh[1], :sh[2]].copy()
ids = sorted(int(i) - 10 for i in np.unique(L20) if 10 <= i < 30)
vol0 = {i: dict(cell=float(((L20 == 10 + i) | (L20 == 30 + i)).sum()) * V, nuc=float((L20 == 30 + i).sum()) * V) for i in ids}
print(run, "cells", ids, flush=True)

# ---------------- cells: attached other-tissue pieces
comp = cc3d.connected_components(L20 == 3, connectivity=6)
own = np.where(L20 >= 30, L20 - 30, np.where(L20 >= 10, L20 - 10, 0)).astype(np.uint8)
contact = {}
for ax in range(3):
    n = comp.shape[ax]
    for sa, sb in ((slice(1, None), slice(None, n - 1)), (slice(None, n - 1), slice(1, None))):
        ia = [slice(None)] * 3; ib = [slice(None)] * 3; ia[ax] = sa; ib[ax] = sb
        a, o = comp[tuple(ia)], own[tuple(ib)]
        m = (a > 0) & (o > 0)
        if m.any():
            pr, cn = np.unique(np.stack([a[m].astype(np.int64), o[m].astype(np.int64)]), axis=1, return_counts=True)
            for (k, cid), nn in zip(pr.T, cn):
                contact.setdefault(int(k), {}).setdefault(int(cid), 0); contact[int(k)][int(cid)] += int(nn)
        del a, o, m
lut = np.zeros(int(comp.max()) + 1, np.uint8)
for k, cc in contact.items():
    best = max(cc, key=cc.get)
    if cc[best] >= MIN_CONTACT and best in ids:
        lut[k] = best
        print(f"  other-tissue piece {k}: {float((comp == k).sum()) * V:.1f} um3 -> cell {best} (contact {cc[best]})", flush=True)
add20 = lut[comp]; del comp, own                                # cell id for attached pieces (20 nm)
L20[add20 > 0] = 10 + add20[add20 > 0]
rem20 = np.zeros(L20.shape, bool)                                 # loose cell pieces (debris) -> other tissue
for i in ids:
    lab = cc3d.connected_components((L20 == 10 + i) | (L20 == 30 + i), connectivity=26)
    cnt = np.bincount(lab.ravel()); cnt[0] = 0
    loose = (lab > 0) & (lab != cnt.argmax())
    if loose.any():
        print(f"  cell {i}: {float(loose.sum()) * V:.2f} um3 not connected to the cell body -> other tissue", flush=True)
        rem20 |= loose; L20[loose] = 3
    del lab, loose

# ---------------- nucleus-like texture (as 27)
G = np.zeros(L20.shape, np.float16); S = np.zeros(L20.shape, np.float16)
for z0 in range(0, sh[0], 96):
    z1 = min(z0 + 96, sh[0]); a0, a1 = max(z0 - 8, 0), min(z1 + 8, sh[0])
    a = np.asarray(img[lo[0] + a0:lo[0] + a1, lo[1]:lo[1] + sh[1], lo[2]:lo[2] + sh[2]], np.float32)
    a = ndi.gaussian_filter(a, 1); m = ndi.gaussian_filter(a, 2)
    s = np.sqrt(np.maximum(ndi.gaussian_filter(a * a, 2) - m * m, 0))
    G[z0:z1] = m[z0 - a0:z1 - a0]; S[z0:z1] = s[z0 - a0:z1 - a0]
    del a, m, s
rng = np.random.default_rng(0)
def sample(m, k=300000):
    idx = np.flatnonzero(ndi.binary_erosion(m, iterations=2)); idx = rng.choice(idx, min(k, idx.size), replace=False)
    return np.stack([G.ravel()[idx], S.ravel()[idx]], 1).astype(np.float64)
Xn, Xc = sample(L20 >= 30), sample((L20 >= 10) & (L20 < 30))
mn, mc = Xn.mean(0), Xc.mean(0)
W = np.linalg.solve(np.cov(np.vstack([Xn - mn, Xc - mc]).T), mn - mc); b = -W @ (mn + mc) / 2
# much darker than chromatin = granules / debris. -15 grey: run0110 cell 1 chromatin is darker (median ~147) than the
# other nuclei (~160) the percentile comes from; granules ~117, debris ~97 (scripts/diag/nuc_grey_0110.py)
GLO = float(np.percentile(Xn[:, 0], 1)) - 15
# strict: more chromatin-like than 97 % of the labelled cytoplasm (classifier error ~10-16 % at 0) ...
# ... but the "cytoplasm" labels contain the missed nucleus (run0110 cell 1), so also cap it where 70 % of the
# labelled nucleus passes
TH = float(next((x[3:] for x in sys.argv[2:] if x.startswith("th=")), 0.0))   # 0 = equal-prior decision boundary
print(f"dark cut-off {GLO:.0f}; nucleus-like threshold {TH:.2f}; labelled nucleus above it: {float(((Xn @ W + b) > TH).mean()):.2f}", flush=True)
NL = np.zeros(L20.shape, bool)
for z0 in range(0, sh[0], 128):
    z1 = min(z0 + 128, sh[0]); g = G[z0:z1].astype(np.float32)
    NL[z0:z1] = ((g * W[0] + S[z0:z1].astype(np.float32) * W[1] + b) > TH) & (g > GLO)
del G, S
cr = L20 == 2
NL &= edt.edt(~cr, parallel=NT) > CR_GAP
del cr
vac = load(D / "vac10")[::2, ::2, ::2][:sh[0], :sh[1], :sh[2]]
NL &= ~vac; del vac
NL = ndi.binary_opening(NL, iterations=2)                         # no thin strands (< ~100 nm)

# ---------------- per cell: grow nucleus, fill holes
st = {}
for i in ids:
    cm = (L20 == 10 + i) | (L20 == 30 + i)
    zz, yy, xx = [np.nonzero(cm.any(axis=ax))[0] for ax in ((1, 2), (0, 2), (0, 1))]
    bb = np.s_[zz.min():zz.max() + 1, yy.min():yy.max() + 1, xx.min():xx.max() + 1]
    cmb, nb = cm[bb], L20[bb] == 30 + i
    cand = (NL[bb] & cmb) | nb
    lab = cc3d.connected_components(cand, connectivity=6)
    cnt = np.bincount(lab.ravel())
    hasn = np.unique(lab[nb]); hasn = hasn[hasn > 0]
    keep = np.zeros(len(cnt), bool); keep[hasn] = True
    keep[np.nonzero(cnt >= LOBE_UM3 / V)[0]] = True; keep[0] = False
    nn = keep[lab]
    # additions: no specks < 0.05 um3 (lobes >= LOBE_UM3 are kept anyway)
    ad = nn & ~nb
    if ad.any():
        la = cc3d.connected_components(ad, connectivity=6); ca = np.bincount(la.ravel()); ca[0] = 0
        nn = nb | (ad & (ca >= 0.05 / V)[la])
    nn = ndi.binary_closing(nn, iterations=1) & cmb
    # streak slits (vertical in the image): bridge sideways, but keep only bridges that are tall and narrow like a
    # streak (>= 500 nm high, >= 2x higher than wide) - not short rectangular bridges to nearby specks
    br = ndi.binary_closing(np.pad(nn, ((0, 0), (0, 0), (17, 17))), structure=np.ones((1, 1, 31), bool))[:, :, 17:-17] & cmb & ~nn
    for z in np.nonzero(br.any((1, 2)))[0]:
        lb, k = ndi.label(br[z])
        for j, sl in enumerate(ndi.find_objects(lb), 1):
            hgt, wid = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if hgt >= 25 and hgt >= 2 * wid:
                nn[z][sl] |= lb[sl] == j
    del br
    nn = ndi.binary_fill_holes(nn)
    # light chromatin enclosed in the XY section (image plane). XZ / YZ fills are NOT used: gaps between lobes that
    # curve in z look enclosed there and became rectangular strips in XY
    nn = np.stack([ndi.binary_fill_holes(ndi.binary_closing(s_, iterations=2)) | s_ for s_ in nn])
    nn &= cmb
    sub = L20[bb]; sub[cmb] = np.where(nn[cmb], 30 + i, 10 + i)
    st[i] = bb
    print(f"  cell {i}: nucleus {vol0[i]['nuc']:.1f} -> {float(nn.sum()) * V:.1f} um3", flush=True)

# ---------------- back to 10 nm: only ADD (attached tissue -> cell, nucleus additions); 07's 10 nm edges stay
up = lambda a, z0, z1: a[z0 // 2:(z1 + 1) // 2].repeat(2, 0).repeat(2, 1).repeat(2, 2)[(z0 % 2):(z0 % 2) + (z1 - z0)]
n10 = L.shape
b10s = {i: tuple(slice(s_.start * 2, min(s_.stop * 2, n)) for s_, n in zip(st[i], n10)) for i in ids}
orig = {i: L[b10s[i]] == 30 + i for i in ids}                    # nucleus before (10 nm)
for z0 in range(0, min(n10[0], 2 * sh[0]), 128):
    z1 = min(z0 + 128, n10[0], 2 * sh[0])
    a = up(L20, z0, z1)[:, :n10[1], :n10[2]]; ad = up(add20, z0, z1)[:, :n10[1], :n10[2]]
    blk = L[z0:z1, :a.shape[1], :a.shape[2]]
    m = up(rem20, z0, z1)[:, :n10[1], :n10[2]] & (blk >= 10); blk[m] = 3
    m = (blk == 3) & (ad > 0); blk[m] = 10 + ad[m]
    m = (blk >= 10) & (blk < 30) & (a >= 30) & (a.astype(np.int16) - 20 == blk); blk[m] = a[m]
    del a, ad, m
for i in ids:                                                  # smooth the ADDED nucleus surface (sigma 20 nm)
    sub = L[b10s[i]]; cm = (sub == 10 + i) | (sub == 30 + i)
    nu = (ndi.gaussian_filter((sub == 30 + i).astype(np.float32), 2) > 0.5) | orig[i]
    sub[cm] = np.where(nu[cm], 30 + i, 10 + i)
save(D / "lab10", L)

res = {}
for i in ids:
    c1 = float(((L == 10 + i) | (L == 30 + i)).sum()) * 1e-6; n1 = float((L == 30 + i).sum()) * 1e-6
    res[i] = dict(cell_um3_before=round(vol0[i]["cell"], 1), cell_um3_after=round(c1, 1),
                  nucleus_um3_before=round(vol0[i]["nuc"], 1), nucleus_um3_after=round(n1, 1),
                  nucleus_pct_of_cell=round(100 * n1 / max(c1, 1e-6), 1))
json.dump(dict(run=run, cells=res), open(Q / "fix28.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)

# ---------------- QC montage (20 nm): before / after
B0 = load(D / "lab10_before28")[::2, ::2, ::2][:sh[0], :sh[1], :sh[2]]
L2 = L[::2, ::2, ::2][:sh[0], :sh[1], :sh[2]]
zz = np.nonzero((L2 >= 10).any((1, 2)))[0]
zs = list(np.linspace(zz.min(), zz.max(), 10).astype(int)[1:-1]) + [int(round(z / 0.02)) for z in zextra]
tiles = []
for z in zs:
    g = np.asarray(img[lo[0] + z, lo[1]:lo[1] + sh[1], lo[2]:lo[2] + sh[2]]).astype(np.float32)
    rgb = np.stack([g] * 3, -1)
    addm = (B0[z] == 3) & (L2[z] >= 10)
    rgb[addm] = 0.55 * rgb[addm] + 0.45 * np.array((240, 228, 66))
    for m, col in (((L2[z] >= 10), (255, 255, 255)), ((B0[z] >= 30), (230, 159, 0)), ((L2[z] >= 30), (0, 114, 178))):
        rgb[m & ~ndi.binary_erosion(m)] = col
    tiles.append((z, Image.fromarray(rgb.astype(np.uint8))))
w, hh = tiles[0][1].size; sc = min(1.0, 900 / w); tw, th = int(w * sc), int(hh * sc)
cols = 2; rows = (len(tiles) + 1) // 2
M = Image.new("RGB", (cols * tw, rows * (th + 18)), (20, 20, 20)); d = ImageDraw.Draw(M)
for k, (z, t) in enumerate(tiles):
    x, y = (k % cols) * tw, (k // cols) * (th + 18)
    M.paste(t.resize((tw, th)), (x, y + 18)); d.text((x + 4, y + 3), f"z {z * 0.02:.2f} um", fill=(230, 230, 230))
M.save(Q / "fix28_montage.png")
print("montage", Q / "fix28_montage.png", flush=True)
