"""diag - where does 29 add sac? Added voxels (sac & ~sac_orig) by label, and side-by-side crops
(left raw, right: added sac yellow fill, original sac orange outline, crystal blue outline) at the slices with most
additions. usage: python diag/sac_check.py <run>   -> 03_Output/<run>/qc/sac_check.png"""
import sys, json
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xtal_lib import RUNS, ROOT, load, proc_dir

run = sys.argv[1]; D = proc_dir(run); Q = ROOT / f"03_Output/{run}/qc"
n = np.load(D / "native_occ10.npz"); b = n["bbox10"]; lo = json.load(open(D / "crop10.json"))["lo10"]
occ, sac, s0 = n["crystal"], n["sac"], n["sac_orig"]
L = load(D / "lab10"); raw = tifffile.memmap(RUNS[run]["bin2"])
nz = occ.shape[0]; per = np.zeros(nz); cnt = {}
names = {1: "resin", 2: "crystal(lab)", 3: "other tissue"}
for z0 in range(0, nz, 64):
    z1 = min(z0 + 64, nz)
    add = (sac[z0:z1] > 0.5) & ~(s0[z0:z1] > 0.5)
    per[z0:z1] = add.sum((1, 2))
    lab = L[b[0][0] + z0:b[0][0] + z1, b[1][0]:b[1][1], b[2][0]:b[2][1]][:, :add.shape[1], :add.shape[2]]
    v, c = np.unique(lab[add[:, :lab.shape[1], :lab.shape[2]]], return_counts=True)
    for vi, ci in zip(v, c):
        k = names.get(int(vi), "cell" if 10 <= vi < 30 else "nucleus" if vi >= 30 else f"lab{vi}")
        cnt[k] = cnt.get(k, 0) + int(ci)
tot = sum(cnt.values())
print(run, "added", round(tot * 1e-6, 2), "um3 by label:", {k: f"{v / tot:.0%}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])}, flush=True)
# 6 slices: largest additions, at least 100 slices apart
zs = []
for z in np.argsort(-per):
    if per[z] == 0 or len(zs) == 6:
        break
    if all(abs(z - q) > 100 for q in zs):
        zs.append(int(z))
tiles = []
for z in sorted(zs):
    gi = np.asarray(raw[lo[0] + b[0][0] + z, lo[1] + b[1][0]:lo[1] + b[1][1], lo[2] + b[2][0]:lo[2] + b[2][1]])[:occ.shape[1], :occ.shape[2]]
    add = (sac[z] > 0.5) & ~(s0[z] > 0.5); add = add[:gi.shape[0], :gi.shape[1]]
    lb, nl = ndi.label(add); sz = ndi.sum(add, lb, range(1, nl + 1)); k = int(np.argmax(sz)) + 1
    ys, xs = np.nonzero(lb == k); cy, cx = int(ys.mean()), int(xs.mean()); h = 200
    sl = (slice(max(cy - h, 0), cy + h), slice(max(cx - h, 0), cx + h))
    g = gi[sl]; left = np.stack([g] * 3, -1).astype(np.float32); right = left.copy()
    a = add[sl]; right[a] = right[a] * 0.45 + np.array([240, 228, 66]) * 0.55
    for m, col in ((occ[z][sl] > 0.5, (86, 180, 233)), (s0[z][sl] > 0.5, (230, 159, 0))):
        right[m & ~ndi.binary_erosion(m)] = col
    t = np.concatenate([left, np.full((g.shape[0], 6, 3), 20), right], 1).astype(np.uint8)
    im = Image.fromarray(t); im = im.resize((im.width * 2, im.height * 2), Image.NEAREST)
    ImageDraw.Draw(im).text((6, 4), f"z {(z + b[0][0]) * 0.01:.2f} um  y {cy} x {cx}", fill=(255, 0, 0))
    tiles.append(im)
W = max(t.width for t in tiles); M = Image.new("RGB", (W, sum(t.height + 6 for t in tiles)), (20, 20, 20)); y = 0
for t in tiles:
    M.paste(t, (0, y)); y += t.height + 6
M.save(Q / "sac_check.png"); print("saved", Q / "sac_check.png", [round((z + b[0][0]) * 0.01, 2) for z in sorted(zs)])
