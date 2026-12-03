"""27 - How much cell / nucleus does the segmentation miss? (check, changes nothing)

At 20 nm, from the final 10 nm labels (07: 1 resin, 2 crystal, 3 other tissue, 10+i cell i, 30+i nucleus i):
  * nucleus-like texture: a 2-feature linear classifier (smoothed grey, local std) trained on the labelled nucleus
    vs cytoplasm voxels of this sample (eroded, held-out accuracy reported). Chromatin is smooth and darker.
  * "other tissue" (label 3) pieces that touch a selected cell:
       A  no nucleus-like core >= 0.5 um3 -> cytoplasm the cell segmentation missed (given to the touching cell
          with the largest contact)
       B  with a nucleus-like core -> a missed nucleus lobe + its cytoplasm, or a separate neighbouring cell
  * nucleus-like texture inside a selected cell's cytoplasm (label 10+i, not 30+i) -> missed nucleus
Outputs 03_Output/<run>/qc/missed_cells_nuclei.json + missed_montage.png
  (white = cell outline, pink = nucleus outline, yellow = A, orange = B, blue = nucleus-like inside the cell)
usage: python 27_missed_cells_nuclei.py <run> [z_um ...]   (extra z positions are added to the montage)
"""
import sys, json
import numpy as np, tifffile, cc3d
from scipy import ndimage as ndi
from PIL import Image
from xtal_lib import ROOT, load, proc_dir

run = sys.argv[1]; zextra = [float(z) for z in sys.argv[2:]]
D = proc_dir(run); Q = ROOT / f"03_Output/{run}/qc"; Q.mkdir(parents=True, exist_ok=True)
c = json.load(open(D / "crop10.json")); lo, hi = c["lo20"], c["hi20"]
V = 0.02 ** 3                                                     # um3 per 20 nm voxel
L = load(D / "lab10")[::2, ::2, ::2].copy()
img = tifffile.memmap(D / "img20.tif")
sh = tuple(min(a, h - l) for a, l, h in zip(L.shape, lo, hi))
L = L[:sh[0], :sh[1], :sh[2]]
ids = sorted(int(i) - 10 for i in np.unique(L) if 10 <= i < 30)
print(run, "cells", ids, "grid", L.shape, flush=True)

# ---- features slab-wise: smoothed grey + local std (40 nm), as in the nucleus detection of 02
G = np.zeros(L.shape, np.float16); S = np.zeros(L.shape, np.float16)
for z0 in range(0, sh[0], 96):
    z1 = min(z0 + 96, sh[0]); a0, a1 = max(z0 - 8, 0), min(z1 + 8, sh[0])
    a = np.asarray(img[lo[0] + a0:lo[0] + a1, lo[1]:lo[1] + sh[1], lo[2]:lo[2] + sh[2]], np.float32)
    a = ndi.gaussian_filter(a, 1); m = ndi.gaussian_filter(a, 2)
    s = np.sqrt(np.maximum(ndi.gaussian_filter(a * a, 2) - m * m, 0))
    G[z0:z1] = m[z0 - a0:z1 - a0]; S[z0:z1] = s[z0 - a0:z1 - a0]
    del a, m, s

# ---- classifier: labelled nucleus vs cytoplasm (eroded 2 vox), equal priors, LDA
nuc_l = L >= 30; cyt_l = (L >= 10) & (L < 30)
rng = np.random.default_rng(0)
def sample(m, k=400000):
    m = ndi.binary_erosion(m, iterations=2)
    idx = np.flatnonzero(m); idx = rng.choice(idx, min(k, idx.size), replace=False)
    return np.stack([G.ravel()[idx], S.ravel()[idx]], 1).astype(np.float64)
Xn, Xc = sample(nuc_l), sample(cyt_l)
h = lambda X: (X[: len(X) // 2], X[len(X) // 2:])
(Xn_tr, Xn_te), (Xc_tr, Xc_te) = h(Xn), h(Xc)
mn, mc = Xn_tr.mean(0), Xc_tr.mean(0)
W = np.linalg.solve(np.cov(np.vstack([Xn_tr - mn, Xc_tr - mc]).T), mn - mc); b = -W @ (mn + mc) / 2
score = lambda X: X @ W + b
acc_n = float((score(Xn_te) > 0).mean()); acc_c = float((score(Xc_te) <= 0).mean())
print(f"classifier held-out: nucleus {acc_n:.3f} cytoplasm {acc_c:.3f}", flush=True)
NL = np.zeros(L.shape, bool)
for z0 in range(0, sh[0], 128):
    z1 = min(z0 + 128, sh[0])
    NL[z0:z1] = (G[z0:z1].astype(np.float32) * W[0] + S[z0:z1].astype(np.float32) * W[1] + b) > 0
del G, S
NL &= (L == 3) | (L >= 10)                                       # tissue only
NL = ndi.binary_opening(NL, iterations=2)                        # drop texture noise (< ~100 nm)
NL = cc3d.dust(NL, threshold=int(0.05 / V), connectivity=6)      # pieces < 0.05 um3 dropped

# ---- A / B pieces of "other tissue" that touch selected cells
oth = L == 3
comp = cc3d.connected_components(oth, connectivity=6)
cellmask = (L >= 10)
own = np.where(L >= 30, L - 30, np.where(L >= 10, L - 10, 0)).astype(np.uint8)   # cell id incl. nucleus
contact = {}                                                      # comp -> {cell: contact voxels}
for ax in range(3):                                               # face neighbours: other-tissue piece | cell id
    n = comp.shape[ax]
    for sa, sb in ((slice(1, None), slice(None, n - 1)), (slice(None, n - 1), slice(1, None))):
        ia = [slice(None)] * 3; ib = [slice(None)] * 3; ia[ax] = sa; ib[ax] = sb
        a, o = comp[tuple(ia)], own[tuple(ib)]
        m = (a > 0) & (o > 0)
        if m.any():
            pairs, cnt = np.unique(np.stack([a[m].astype(np.int64), o[m].astype(np.int64)]), axis=1, return_counts=True)
            for (k, cid), nn in zip(pairs.T, cnt):
                contact.setdefault(int(k), {}).setdefault(int(cid), 0); contact[int(k)][int(cid)] += int(nn)
        del a, o, m
stats = cc3d.statistics(comp)
vox = stats["voxel_counts"]
nl_in = np.bincount(comp[NL & oth], minlength=len(vox))
A = np.zeros(L.shape, bool); B = np.zeros(L.shape, bool)
res = {i: dict(cell_um3=round(float(((L == 10 + i) | (L == 30 + i)).sum()) * V, 1),
               nucleus_um3=round(float((L == 30 + i).sum()) * V, 1),
               missed_cytoplasm_A_um3=0.0, attached_with_nucleus_like_B_um3=0.0, B_nucleus_like_um3=0.0,
               nucleus_like_inside_cell_um3=round(float((NL & (L == 10 + i)).sum()) * V, 2)) for i in ids}
pieces = []
for k, cc in contact.items():
    best = max(cc, key=cc.get)
    if best not in res:
        continue
    vol = float(vox[k]) * V; nlv = float(nl_in[k]) * V
    if nlv >= 0.5:
        res[best]["attached_with_nucleus_like_B_um3"] += vol; res[best]["B_nucleus_like_um3"] += nlv; B |= comp == k
        kind = "B"
    else:
        res[best]["missed_cytoplasm_A_um3"] += vol; A |= comp == k; kind = "A"
    if vol >= 1:
        pieces.append(dict(kind=kind, cell=best, um3=round(vol, 1), nucleus_like_um3=round(nlv, 1),
                           touches={str(a): b for a, b in cc.items()}))
for i in ids:
    r = res[i]
    for k in ("missed_cytoplasm_A_um3", "attached_with_nucleus_like_B_um3", "B_nucleus_like_um3"):
        r[k] = round(r[k], 1)
    r["A_pct_of_cell"] = round(100 * r["missed_cytoplasm_A_um3"] / max(r["cell_um3"], 1e-6), 1)
    r["inside_nucleus_like_pct_of_nucleus"] = round(100 * r["nucleus_like_inside_cell_um3"] / max(r["nucleus_um3"], 1e-6), 1)
out = dict(run=run, classifier_heldout=dict(nucleus=round(acc_n, 3), cytoplasm=round(acc_c, 3)),
           cells=res, pieces_ge_1um3=sorted(pieces, key=lambda p: -p["um3"]))
json.dump(out, open(Q / "missed_cells_nuclei.json", "w"), indent=1)
print(json.dumps(out, indent=1), flush=True)

# ---- montage: 8 evenly spaced slices through the cells + requested z positions
zz = np.nonzero(cellmask.any((1, 2)))[0]
zs = list(np.linspace(zz.min(), zz.max(), 8 + 2).astype(int)[1:-1]) + [int(round(z / 0.02)) for z in zextra]
tiles = []
for z in zs:
    g = np.asarray(img[lo[0] + z, lo[1]:lo[1] + sh[1], lo[2]:lo[2] + sh[2]])
    rgb = np.stack([g] * 3, -1).astype(np.float32)
    for m, col in ((A[z], (240, 228, 66)), (B[z], (230, 159, 0)), (NL[z] & (L[z] >= 10) & (L[z] < 30), (0, 114, 178))):
        rgb[m] = 0.55 * rgb[m] + 0.45 * np.array(col)
    for m, col in (((L[z] >= 10), (255, 255, 255)), ((L[z] >= 30), (204, 121, 167))):
        rgb[m & ~ndi.binary_erosion(m)] = col
    t = Image.fromarray(rgb.astype(np.uint8)); t.info["z"] = z
    tiles.append((z, t))
w, hh = tiles[0][1].size; sc = min(1.0, 900 / w); tw, th = int(w * sc), int(hh * sc)
cols = 2; rows = (len(tiles) + cols - 1) // cols
M = Image.new("RGB", (cols * tw, rows * (th + 18)), (20, 20, 20))
from PIL import ImageDraw
d = ImageDraw.Draw(M)
for n, (z, t) in enumerate(tiles):
    x, y = (n % cols) * tw, (n // cols) * (th + 18)
    M.paste(t.resize((tw, th)), (x, y + 18)); d.text((x + 4, y + 3), f"z {z * 0.02:.2f} um", fill=(230, 230, 230))
M.save(Q / "missed_montage.png")
print("montage", Q / "missed_montage.png", flush=True)
