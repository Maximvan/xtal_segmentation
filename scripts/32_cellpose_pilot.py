"""32 - Pilot: Cellpose-SAM (cpsam, no training, no annotation) for cells and nuclei, compared with the current labels.

Cellpose-SAM is a Segment-Anything-based cell model. It runs on XY, XZ and YZ planes and combines the flows in 3D
(do_3D). Objects are segmented at a grid where they are ~60-120 px across:
  cells   (neutrophils ~8 um)  at 80 nm
  nuclei  (lobes ~1.5-3 um)    at 40 nm
Two inputs per target: 'raw' (grey only) and 'tex' (grey + local std; resin is smooth, cytoplasm textured).
Reference = current labels (lab10: 1 resin, 2 crystal, 3 other, 10+i cell, 30+i nucleus) at 20 nm.
usage (SLURM, 1 GPU): python 32_cellpose_pilot.py <run>
Outputs: 02_Processed/cellpose_pilot/<run>_{cells,nuclei}_{raw,tex}.npz (uint16 masks on their own grid),
         03_Output/cellpose_pilot/<run>_metrics.json, <run>_{cells,nuclei}.png (blue = current, orange = Cellpose)
"""
import sys, json, time
import numpy as np, tifffile, cc3d
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from xtal_lib import ROOT, load, proc_dir

run = sys.argv[1]
D = proc_dir(run)
W = ROOT / "02_Processed/cellpose_pilot"; W.mkdir(parents=True, exist_ok=True)
O = ROOT / "03_Output/cellpose_pilot"; O.mkdir(parents=True, exist_ok=True)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

c = json.load(open(D / "crop10.json")); lo, hi = c["lo20"], c["hi20"]
img = tifffile.memmap(D / "img20.tif")
L = load(D / "lab10")[::2, ::2, ::2]
sh = tuple(min(a, h - l) for a, l, h in zip(L.shape, lo, hi))
L = L[:sh[0], :sh[1], :sh[2]]
G = np.asarray(img[lo[0]:lo[0] + sh[0], lo[1]:lo[1] + sh[1], lo[2]:lo[2] + sh[2]], np.float32)
log("grey", G.shape, "labels", np.unique(L).tolist())


def down(a, f):
    s = tuple(n // f * f for n in a.shape)
    a = a[:s[0], :s[1], :s[2]]
    return a.reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).mean((1, 3, 5))


def up(m, f, shape):
    m = m.repeat(f, 0).repeat(f, 1).repeat(f, 2)
    out = np.zeros(shape, m.dtype)
    s = tuple(min(a, b) for a, b in zip(m.shape, shape))
    out[:s[0], :s[1], :s[2]] = m[:s[0], :s[1], :s[2]]
    return out


def texture(g, size=5):
    m = ndi.uniform_filter(g, size)
    return np.sqrt(np.clip(ndi.uniform_filter(g * g, size) - m * m, 0, None))


from cellpose import models
model = models.CellposeModel(gpu=True, pretrained_model="cpsam")
log("model loaded")

SCALES = {"cells": 4, "nuclei": 2}       # factor from the 20 nm grid -> 80 nm / 40 nm
res, masks = {}, {}
for target, f in SCALES.items():
    g = down(G, f)
    for var in ("raw", "tex"):
        x = g if var == "raw" else np.stack([g, texture(g)], -1)
        t = time.time()
        m, flows, _ = model.eval(x, z_axis=0, channel_axis=None if var == "raw" else 3, do_3D=True,
                                 batch_size=32, min_size=200 if target == "cells" else 100,
                                 flow3D_smooth=1, cellprob_threshold=0.0)
        m = m.astype(np.uint16)
        np.savez_compressed(W / f"{run}_{target}_{var}.npz", a=m, f=f)
        masks[target, var] = up(m, f, L.shape)
        log(target, var, "grid", g.shape, "objects", int(m.max()), f"{time.time() - t:.0f}s")

# ---------------- metrics vs current labels ----------------
cell_ids = sorted(int(i) for i in np.unique(L) if 10 <= i < 30)
V = 0.02 ** 3
for (target, var), M in masks.items():
    r = {"n_objects": int(len(np.unique(M)) - 1), "per_cell": {}}
    tissue = L >= 10
    sizes = np.bincount(M.ravel())
    inres = np.bincount(M[L == 1].ravel(), minlength=len(sizes))
    big = (sizes * V > (1.0 if target == "cells" else 0.1)); big[0] = False
    r["n_objects_big"] = int(big.sum())
    r["n_objects_mostly_resin"] = int((big & (inres > 0.5 * sizes)).sum())
    for i in cell_ids:
        ref = (L == i) | (L == i + 20) if target == "cells" else (L == i + 20)
        if not ref.any():
            continue
        ov = np.bincount(M[ref].ravel(), minlength=len(sizes)); ov[0] = 0
        if target == "cells":
            j = int(ov.argmax()); pred = M == j
        else:   # nucleus lobes may be separate objects: take all objects mostly inside this cell
            cell = (L == i) | (L == i + 20)
            inc = np.bincount(M[cell].ravel(), minlength=len(sizes))
            keep = np.flatnonzero((inc > 0.5 * sizes) & (ov > 0)); keep = keep[keep > 0]
            pred = np.isin(M, keep)
        inter = (pred & ref).sum(); uni = (pred | ref).sum()
        r["per_cell"][str(i - 10)] = dict(iou=round(float(inter / max(uni, 1)), 3),
                                          ref_um3=round(float(ref.sum() * V), 2),
                                          pred_um3=round(float(pred.sum() * V), 2))
    res[f"{target}_{var}"] = r
    log(target, var, json.dumps(r["per_cell"]))
json.dump(res, open(O / f"{run}_metrics.json", "w"), indent=1)

# ---------------- overlays: 3 orthogonal planes through each cell centre ----------------
BLUE, ORANGE = (40, 110, 230), (240, 150, 20)


def edge(m):
    return m & ~ndi.binary_erosion(m)


def panel(g2, ref2, cp2):
    lo_, hi_ = np.percentile(g2, [1, 99.5])
    a = np.clip((g2 - lo_) / max(hi_ - lo_, 1) * 255, 0, 255).astype(np.uint8)
    rgb = np.stack([a] * 3, -1)
    e_cp = np.zeros(cp2.shape, bool)
    for j in np.unique(cp2):
        if j:
            e_cp |= edge(cp2 == j)
    e_ref = np.zeros(ref2.shape, bool)
    for j in np.unique(ref2):
        if j:
            e_ref |= edge(ref2 == j)
    rgb[ndi.binary_dilation(e_ref)] = BLUE
    rgb[e_cp] = ORANGE
    return rgb


for target in SCALES:
    rows = []
    for i in cell_ids:
        cell = (L == i) | (L == i + 20)
        if not cell.any():
            continue
        cz, cy, cx = [int(v) for v in ndi.center_of_mass(cell)]
        refL = np.where(cell, 1, 0) if target == "cells" else np.where(L == i + 20, 1, 0)
        row = []
        for var in ("raw", "tex"):
            M = masks[target, var]
            for sl in ((cz, slice(None), slice(None)), (slice(None), cy, slice(None)), (slice(None), slice(None), cx)):
                p = panel(G[sl], refL[sl], M[sl])
                im = Image.fromarray(p); im.thumbnail((420, 420))
                d = ImageDraw.Draw(im); d.text((4, 4), f"cell {i - 10} {var}", fill=(255, 255, 255))
                row.append(im)
        rows.append(row)
    if not rows:
        continue
    cw = max(im.width for r in rows for im in r); ch = max(im.height for r in rows for im in r)
    sheet = Image.new("RGB", (cw * 6 + 25, ch * len(rows) + 5 * len(rows)), (255, 255, 255))
    for r_, row in enumerate(rows):
        for k, im in enumerate(row):
            sheet.paste(im, (k * (cw + 4) + (8 if k >= 3 else 0), r_ * (ch + 5)))
    sheet.save(O / f"{run}_{target}.png", optimize=True)
log("done")
