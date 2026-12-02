"""26 - Export raw slices + segmentation outlines for the viewer's slice browser (check the 3D against the data).

Per sample: ~150 evenly spaced 10 nm slices (raw, destriped) over the segmentation crop, shown at 20 nm pixels.
Outlines are drawn from exactly what is meshed in 3D: crystal + sac = native_reg10 (10, regularised native
edges) when present, cells / nuclei = lab10. Outlines are computed at 10 nm and kept 1 px wide at 20 nm.
Colours (colour-blind safe on grey EM): crystal sky blue, sac orange, cell membrane white, nucleus reddish purple.
Files (03_Output/viewer/slices/<run>/): img_<g>.jpg (10 slices stacked vertically), ovl_<g>.png (RGBA outlines,
same layout), meta.json (slice positions in stack and 3D coordinates).
usage: python 26_slice_browser_export.py <run> [n_slices=150]
"""
import sys, json, math
import numpy as np, tifffile, cv2
from PIL import Image
from skimage.segmentation import find_boundaries
from xtal_lib import ROOT, RUNS, load, proc_dir

run = sys.argv[1]; NS = int(sys.argv[2]) if len(sys.argv) > 2 else 150
D = proc_dir(run); O = ROOT / f"03_Output/viewer/slices/{run}"; O.mkdir(parents=True, exist_ok=True)
c10 = json.load(open(D / "crop10.json")); lo, sh = c10["lo10"], c10["shape10"]
L = load(D / "lab10")
reg = np.load(D / "native_reg10.npz") if (D / "native_reg10.npz").exists() else None
if reg is not None:
    rb = reg["bbox10"]; RC, RS = reg["crystal"], reg["sac"]
else:
    vac = load(D / "vac10").astype(bool)
raw = tifffile.memmap(RUNS[run]["bin2"])
k = max(1, math.ceil(sh[0] / NS))
zs = list(range(k // 2, sh[0], k))
# display contrast: 0.5-99.5 percentile of a few slices inside the crop
smp = np.concatenate([np.asarray(raw[lo[0] + z, lo[1]:lo[1] + sh[1]:4, lo[2]:lo[2] + sh[2]:4]).ravel() for z in zs[::10]])
smp = smp[(smp > 0) & (smp < 255)]
p0, p1 = np.percentile(smp, [0.5, 99.5])
COL = {"crystal": (86, 180, 233), "sac": (230, 159, 0), "cell": (255, 255, 255), "nucleus": (204, 121, 167)}
H2, W2 = sh[1] // 2, sh[2] // 2
PER = 10
imgs, ovls = [], []
files = []


def thin(b):
    """10 nm outline -> 20 nm pixel grid (any of the 2x2 block)"""
    b = b[:H2 * 2, :W2 * 2]
    return b.reshape(H2, 2, W2, 2).any((1, 3))


def flush(g):
    a = np.concatenate(imgs, 0); o = np.concatenate(ovls, 0)
    Image.fromarray(a).save(O / f"img_{g}.jpg", quality=82, optimize=True)
    Image.fromarray(o, "RGBA").save(O / f"ovl_{g}.png", optimize=True)
    files.append(g); imgs.clear(); ovls.clear()


for i, z in enumerate(zs):
    a = np.asarray(raw[lo[0] + z, lo[1]:lo[1] + sh[1], lo[2]:lo[2] + sh[2]]).astype(np.float32)
    a = cv2.resize(a[:H2 * 2, :W2 * 2], (W2, H2), interpolation=cv2.INTER_AREA)
    imgs.append(np.clip((a - p0) / (p1 - p0) * 255, 0, 255).astype(np.uint8))
    l = L[z]
    cr = np.zeros(l.shape, bool); sa = np.zeros(l.shape, bool)
    if reg is not None:
        if rb[0][0] <= z < rb[0][1]:
            sl = np.s_[rb[1][0]:rb[1][1], rb[2][0]:rb[2][1]]
            cr[sl] = RC[z - rb[0][0]]; sa[sl] = RS[z - rb[0][0]]
    else:
        cr = l == 2; sa = vac[z] & ~cr
    cells = np.where(l >= 30, l - 30, np.where(l >= 10, l - 10, 0))
    o = np.zeros((H2, W2, 4), np.uint8)
    for name, b in (("cell", find_boundaries(cells, mode="inner")), ("nucleus", find_boundaries(l >= 30, mode="inner")),
                    ("sac", find_boundaries(sa | cr, mode="inner") & ~cr & sa.any()), ("crystal", find_boundaries(cr, mode="inner"))):
        t = thin(b)
        o[t] = (*COL[name], 255)
    ovls.append(o)
    if len(imgs) == PER:
        flush(len(files))
if imgs:
    flush(len(files))
meta = dict(run=run, k=k, per_file=PER, n=len(zs), files=files, w=W2, h=H2, px_um=0.02,
            z_index=[lo[0] + z for z in zs],                        # 10 nm slice index in the whole stack
            z_um=[round((lo[0] + z) * 0.01, 4) for z in zs],          # 3D viewer Z (meshes are in stack um)
            x0_um=lo[2] * 0.01, y0_um=lo[1] * 0.01, colors=COL)
json.dump(meta, open(O / "meta.json", "w"))
tot = sum(f.stat().st_size for f in O.iterdir()) / 1e6
print(run, len(zs), "slices, every", k, "x 10 nm;", len(files), "atlas files,", round(tot, 1), "MB", flush=True)
