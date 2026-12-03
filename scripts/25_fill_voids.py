"""25 - Fill machine-artefact voids in the crystal (bright slit-like holes / lines and vertical curtaining streaks from the FIB-SEM, not biology).

They are excluded from the crystal by every intensity rule and show up in 3D as notches and rings. Per slice:
voxels that lie inside a 150 nm closing of the crystal outline AND are brighter than resin (+20 grey; the voids
charge white) become crystal, then enclosed holes are filled. Real crystal outlines are convex (hexagonal), so
the closing does not change their shape.
Updates native_occ10.npz in place (original kept as key crystal_orig) -> rerun 10 for meshes.
usage: CUDA_VISIBLE_DEVICES=4 python 25_fill_voids.py <run> [<run> ...]
"""
import sys, json
import numpy as np, tifffile, cupy as cp
from cupyx.scipy import ndimage as cndi
from xtal_lib import RUNS, ROOT, load, proc_dir
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image

R = 15                                                      # closing radius, 10 nm px
HULL_MAX = 1.15                                             # convex-hull fill allowed if it adds <= 15 %
L = 61                                                      # streak bridge length along x, 10 nm px (610 nm)
DISK = cp.asarray((np.hypot(*np.mgrid[-R:R + 1, -R:R + 1]) <= R)[None])
for run in sys.argv[1:]:
    D = proc_dir(run)
    n = dict(np.load(D / "native_occ10.npz"))
    if "crystal_orig" in n:
        print(run, "already filled, redoing from crystal_orig", flush=True)
    occ0 = n.get("crystal_orig", n["crystal"])
    b = n["bbox10"]; lo = json.load(open(D / "crop10.json"))["lo10"]
    raw = tifffile.memmap(RUNS[run]["bin2"])
    occ = occ0.copy()
    added = 0; best = (0, 0); hull_skip = [0]
    for z0 in range(0, occ.shape[0], 48):
        z1 = min(z0 + 48, occ.shape[0])
        m = cp.asarray(occ0[z0:z1].astype(np.float32) > 0.5)
        if not bool(m.any()):
            continue
        a = cp.asarray(np.asarray(raw[lo[0] + b[0][0] + z0:lo[0] + b[0][0] + z1,
                                      lo[1] + b[1][0]:lo[1] + b[1][1], lo[2] + b[2][0]:lo[2] + b[2][1]]))
        a = a[:, :m.shape[1], :m.shape[2]]
        # resin level per slice = histogram mode of the bright half
        res = cp.stack([cp.argmax(cp.bincount(s[::3, ::3].ravel(), minlength=256)[150:]) + 150 for s in a])
        bright = cndi.binary_dilation(a > (res[:, None, None] + 20), structure=cp.ones((1, 7, 7), bool))
        cl = cndi.binary_closing(cp.pad(m, ((0, 0), (R + 1, R + 1), (R + 1, R + 1))), structure=DISK)[:, R + 1:-R - 1, R + 1:-R - 1]
        m2 = m | (cl & bright)
        # FIB curtaining streaks run along y (image columns) and split the crystal into two halves; the crystal
        # section is convex, so a horizontal line closing (along x) bridges the streak without changing the outline
        m2 = m2 | cndi.binary_closing(cp.pad(m2, ((0, 0), (0, 0), (L + 1, L + 1))),
                                      structure=cp.ones((1, 1, L), bool))[:, :, L + 1:-L - 1]
        m2 = cp.stack([cndi.binary_fill_holes(s) for s in m2])
        # notches where a streak leaves the crystal: each crystal section is convex (hexagon / round), so fill every
        # crystal piece to its convex hull - only if that adds <= HULL_MAX (otherwise the piece is not a clean section)
        m2 = cp.asnumpy(m2)
        for s2 in m2:
            lab, nl = ndi.label(s2)
            for k, sl in enumerate(ndi.find_objects(lab), 1):
                comp = lab[sl] == k
                na = int(comp.sum())
                if na < 500:
                    continue
                h = convex_hull_image(comp)
                if h.sum() <= HULL_MAX * na: s2[sl] |= h
                else: hull_skip[0] += 1
        new = m2 & ~cp.asnumpy(m)
        added += int(new.sum())
        ps = new.sum((1, 2))
        if ps.max() > best[0]: best = (int(ps.max()), z0 + int(ps.argmax()))
        blk = occ[z0:z1]; blk[new] = 1.0
    n["crystal_orig"] = occ0; n["crystal"] = occ          # occ is float16 already (no copy)
    np.savez_compressed(D / "native_occ10.npz", **n)
    E = json.load(open(D / "native_edges.json"))
    E["crystal_um3_native"] = sum(float(occ[z:z + 64].astype(np.float32).sum()) for z in range(0, occ.shape[0], 64)) * 1e-6; E["artefact_voids_filled_um3"] = added * 1e-6
    json.dump(E, open(D / "native_edges.json", "w"), indent=1)
    print(run, "voids filled %.2f um3 -> crystal %.1f um3 (convex hull skipped for %d pieces)"
          % (added * 1e-6, E["crystal_um3_native"], hull_skip[0]), flush=True)
    # QC: section through the crystal centre (every 10 nm slice), outline before (orange) / after (blue)
    zc = occ.shape[0] // 2; yy = np.nonzero((occ[zc] > 0.5).any(1))[0]
    y = int(yy.mean()) if yy.size else occ.shape[1] // 2
    img = np.stack([np.asarray(raw[lo[0] + b[0][0] + z, lo[1] + b[1][0] + y, lo[2] + b[2][0]:lo[2] + b[2][1]])
                    for z in range(occ.shape[0])])[:, :occ.shape[2]]
    rgb = np.stack([img] * 3, -1)
    for m_, col in ((occ0[:, y] > 0.5, (230, 159, 0)), (occ[:, y] > 0.5, (0, 114, 178))):
        rgb[m_ & ~ndi.binary_erosion(m_)] = col
    Q = ROOT / f"03_Output/{run}/qc"; Q.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(Q / f"voidfill_xz_y{y}.png")
    zq = best[1]                                          # xy section with the largest fill (streaks)
    img = np.asarray(raw[lo[0] + b[0][0] + zq, lo[1] + b[1][0]:lo[1] + b[1][1], lo[2] + b[2][0]:lo[2] + b[2][1]])
    img = img[:occ.shape[1], :occ.shape[2]]; rgb = np.stack([img] * 3, -1)
    for m_, col in ((occ0[zq] > 0.5, (230, 159, 0)), (occ[zq] > 0.5, (0, 114, 178))):
        rgb[m_ & ~ndi.binary_erosion(m_)] = col
    Image.fromarray(rgb).save(Q / f"voidfill_xy_z{zq}.png")
