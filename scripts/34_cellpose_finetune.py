"""34 - Fine-tune Cellpose-SAM (cpsam) on our accepted cell / nucleus labels, then segment in 3D and compare.

Zero-shot cpsam (32) failed (IoU mostly < 0.2). Here cpsam is fine-tuned on 2D slices (all three axes) of the
current labels (lab10 after 28/30, accepted by the user) of all three samples:
  cells  at 80 nm (one mask = cell incl. nucleus), nuclei at 40 nm (one mask = one nucleus piece in the slice)
Training uses only the first 80 % of axis 0 of every sample; the last 20 % is held out (same split as 33).
usage (SLURM, 1 GPU): python 34_cellpose_finetune.py train | eval <run>
Outputs: 02_Processed/cellpose_ft/models/{cells,nuclei}, 02_Processed/cellpose_ft/<run>_{cells,nuclei}.npz,
         03_Output/cellpose_ft/<run>_metrics.json, <run>_{cells,nuclei}.png (blue = current, orange = fine-tuned)
"""
import sys, json, time
import numpy as np, tifffile, cc3d
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from xtal_lib import ROOT, load, proc_dir

W = ROOT / "02_Processed/cellpose_ft"; (W / "models").mkdir(parents=True, exist_ok=True)
O = ROOT / "03_Output/cellpose_ft"; O.mkdir(parents=True, exist_ok=True)
SAMPLES = ["run0910", "run0110", "largeXtal_cM"]
SCALES = {"cells": 4, "nuclei": 2}       # factor from the 20 nm grid -> 80 nm / 40 nm
HOLD = 0.8
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load_sample(run):
    D = proc_dir(run)
    c = json.load(open(D / "crop10.json")); lo, hi = c["lo20"], c["hi20"]
    L = load(D / "lab10")[::2, ::2, ::2]
    sh = tuple(min(a, h - l) for a, l, h in zip(L.shape, lo, hi))
    L = np.ascontiguousarray(L[:sh[0], :sh[1], :sh[2]])
    G = np.asarray(tifffile.memmap(D / "img20.tif")[lo[0]:lo[0] + sh[0], lo[1]:lo[1] + sh[1], lo[2]:lo[2] + sh[2]],
                   np.float32)
    return G, L


def down(a, f):
    s = tuple(n // f * f for n in a.shape)
    return a[:s[0], :s[1], :s[2]].reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).mean((1, 3, 5))


def inst(L, target):
    """3D instance ids: cells = 10+i and 30+i merged -> i ; nuclei = 30+i -> i"""
    if target == "cells":
        return np.where((L >= 10) & (L < 30), L - 9, np.where(L >= 30, L - 29, 0)).astype(np.uint16)
    return np.where(L >= 30, L - 29, 0).astype(np.uint16)


def slice_masks(m2, min_px):
    """2D instance mask: each connected piece of each label separately, tiny pieces dropped"""
    out = np.zeros(m2.shape, np.uint16); n = 0
    lab = cc3d.connected_components(m2, connectivity=8)
    for j, s in enumerate(np.bincount(lab.ravel())):
        if j and s >= min_px:
            n += 1; out[lab == j] = n
    return out


def train():
    from cellpose import models, train as ctrain
    for target, f in SCALES.items():
        imgs, labs, timgs, tlabs = [], [], [], []
        step = 3 if target == "cells" else 6
        min_px = 150 if target == "cells" else 60
        for run in SAMPLES:
            G, L = load_sample(run)
            g = down(G, f); I = inst(L, target)[::f, ::f, ::f][:g.shape[0], :g.shape[1], :g.shape[2]]
            z1 = int(g.shape[0] * HOLD)
            for part, (gg, ii) in (("train", (g[:z1], I[:z1])), ("test", (g[z1:], I[z1:]))):
                for ax in range(3):
                    n = gg.shape[ax]
                    for k in range(0, n, step if part == "train" else step * 3):
                        x = np.take(gg, k, ax); y = slice_masks(np.take(ii, k, ax), min_px)
                        if y.max() == 0 or min(x.shape) < 64:
                            continue
                        (imgs if part == "train" else timgs).append(x)
                        (labs if part == "train" else tlabs).append(y)
            log(target, run, "train", len(imgs), "test", len(timgs))
        model = models.CellposeModel(gpu=True, pretrained_model="cpsam")
        path = ctrain.train_seg(model.net, train_data=imgs, train_labels=labs, test_data=timgs, test_labels=tlabs,
                                batch_size=3, learning_rate=1e-5, weight_decay=0.1, n_epochs=60,
                                nimg_per_epoch=300, nimg_test_per_epoch=100, min_train_masks=1,
                                save_path=str(W), model_name=target, save_every=20)
        log(target, "saved", path)


def edge(m):
    return m & ~ndi.binary_erosion(m)


def panel(g2, ref2, cp2):
    lo_, hi_ = np.percentile(g2, [1, 99.5])
    a = np.clip((g2 - lo_) / max(hi_ - lo_, 1) * 255, 0, 255).astype(np.uint8)
    rgb = np.stack([a] * 3, -1)
    e_cp = np.zeros(cp2.shape, bool); e_ref = np.zeros(ref2.shape, bool)
    for j in np.unique(cp2):
        if j:
            e_cp |= edge(cp2 == j)
    for j in np.unique(ref2):
        if j:
            e_ref |= edge(ref2 == j)
    rgb[ndi.binary_dilation(e_ref)] = (40, 110, 230)
    rgb[e_cp] = (240, 150, 20)
    return rgb


def evaluate(run):
    from cellpose import models
    G, L = load_sample(run)
    z1 = int(L.shape[0] * HOLD)
    res = {}
    V = 0.02 ** 3
    for target, f in SCALES.items():
        model = models.CellposeModel(gpu=True, pretrained_model=str(W / "models" / target))
        g = down(G, f)
        m, _, _ = model.eval(g, z_axis=0, do_3D=True, batch_size=32, flow3D_smooth=1,
                             min_size=200 if target == "cells" else 100)
        m = m.astype(np.uint16)
        np.savez_compressed(W / f"{run}_{target}.npz", a=m, f=f)
        M = np.zeros(L.shape, np.uint16)
        u = m.repeat(f, 0).repeat(f, 1).repeat(f, 2)
        s = tuple(min(a, b) for a, b in zip(u.shape, L.shape)); M[:s[0], :s[1], :s[2]] = u[:s[0], :s[1], :s[2]]
        I = inst(L, target)
        r = {"n_objects": int(m.max())}
        for part, zs in (("whole", slice(None)), ("held_out", slice(z1, None))):
            Mi, Ii = M[zs], I[zs]; Lc = inst(L, "cells")[zs]
            sizes = np.bincount(Mi.ravel()); pc = {}
            for i in np.unique(Ii[Ii > 0]):
                ref = Ii == i
                ov = np.bincount(Mi[ref].ravel(), minlength=len(sizes)); ov[0] = 0
                if target == "cells":
                    pred = Mi == int(ov.argmax())
                else:
                    inc = np.bincount(Mi[Lc == i].ravel(), minlength=len(sizes))
                    keep = np.flatnonzero((inc > 0.5 * sizes) & (ov > 0)); keep = keep[keep > 0]
                    pred = np.isin(Mi, keep)
                pc[str(int(i))] = dict(iou=round(float((pred & ref).sum() / max((pred | ref).sum(), 1)), 3),
                                       ref_um3=round(float(ref.sum() * V), 2), pred_um3=round(float(pred.sum() * V), 2))
            r[part] = pc
        res[target] = r
        log(run, target, json.dumps(r))
        # overlays through each cell centre, plus one plane in the held-out slab
        rows = []
        cells = inst(L, "cells")
        for i in np.unique(cells[cells > 0]):
            cz, cy, cx = [int(v) for v in ndi.center_of_mass(cells == i)]
            row = []
            for sl in ((cz, slice(None), slice(None)), (slice(None), cy, slice(None)), (slice(None), slice(None), cx)):
                refL = np.where(I[sl] == i, 1, 0) if target == "cells" else np.where(cells[sl] == i, I[sl], 0)
                im = Image.fromarray(panel(G[sl], refL, M[sl])); im.thumbnail((460, 460))
                ImageDraw.Draw(im).text((4, 4), f"cell {i}", fill=(255, 255, 255)); row.append(im)
            rows.append(row)
        cw = max(im.width for r_ in rows for im in r_); ch = max(im.height for r_ in rows for im in r_)
        sheet = Image.new("RGB", (cw * 3 + 8, (ch + 5) * len(rows)), (255, 255, 255))
        for a, row in enumerate(rows):
            for b, im in enumerate(row):
                sheet.paste(im, (b * (cw + 4), a * (ch + 5)))
        sheet.save(O / f"{run}_{target}.png", optimize=True)
    json.dump(res, open(O / f"{run}_metrics.json", "w"), indent=1)


if __name__ == "__main__":
    train() if sys.argv[1] == "train" else evaluate(sys.argv[2])
