"""diag - slices where a cell's area jumps against its neighbours (plates = bad / streaky slices labelled as cell).
Prints the jumps and saves crops raw | labels at the 6 largest. usage: python diag/cell_area_jumps.py <run>
-> 03_Output/<run>/qc/cell_jumps.png"""
import sys, json
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xtal_lib import RUNS, ROOT, load, proc_dir

run = sys.argv[1]; D = proc_dir(run)
L = load(D / "lab10"); c = json.load(open(D / "crop10.json")); lo = c["lo10"]
raw = tifffile.memmap(RUNS[run]["bin2"])
ids = sorted(int(i) - 10 for i in np.unique(L[::4, ::4, ::4]) if 10 <= i < 30)
nz = L.shape[0]; area = np.zeros((len(ids), nz))
for z0 in range(0, nz, 64):
    blk = L[z0:z0 + 64]
    for k, i in enumerate(ids):
        area[k, z0:z0 + blk.shape[0]] = ((blk == 10 + i) | (blk == 30 + i)).sum((1, 2))
jumps = []
for k, i in enumerate(ids):
    a = area[k]; med = ndi.median_filter(a, 21)
    ex = a - med; rel = ex / np.maximum(med, 1)
    for z in np.nonzero((ex > 20000) & (rel > 0.08))[0]:
        jumps.append((ex[z], z, i))
jumps.sort(reverse=True)
print(run, "slices with a cell area jump (excess px, z, cell):", [(int(e), int(z), i) for e, z, i in jumps[:30]], flush=True)
# runs of consecutive jump slices
zs = sorted(set(int(z) for _, z, _ in jumps)); runs = []
for z in zs:
    if runs and z - runs[-1][1] <= 2:
        runs[-1][1] = z
    else:
        runs.append([z, z])
print("runs (z from-to, thickness nm):", [(a, b_, (b_ - a + 1) * 10) for a, b_ in runs], flush=True)
tiles = []
for e, z, i in jumps[:12]:
    if any(abs(z - t[0]) < 5 for t in tiles):
        continue
    l = L[z]; m = (l == 10 + i) | (l == 30 + i)
    med = (L[max(z - 10, 0)] == 10 + i) | (L[max(z - 10, 0)] == 30 + i)
    extra = m & ~ndi.binary_dilation(med, iterations=5)
    ys, xs = np.nonzero(extra if extra.any() else m)
    sl = (slice(max(ys.min() - 80, 0), ys.max() + 80), slice(max(xs.min() - 80, 0), xs.max() + 80))
    g = np.asarray(raw[lo[0] + z, lo[1]:lo[1] + l.shape[0], lo[2]:lo[2] + l.shape[1]])[sl]
    ov = np.stack([g] * 3, -1).astype(np.float32); ex_ = extra[sl]
    ov[ex_] = ov[ex_] * 0.4 + np.array([213, 94, 0]) * 0.6
    mm = m[sl]; ov[mm & ~ndi.binary_erosion(mm)] = (86, 180, 233)
    t = np.concatenate([np.stack([g] * 3, -1), np.full((g.shape[0], 6, 3), 20, np.uint8), ov.astype(np.uint8)], 1)
    im = Image.fromarray(t); s = min(1.0, 1600 / im.width); im = im.resize((int(im.width * s), max(1, int(im.height * s))))
    ImageDraw.Draw(im).text((6, 4), f"z {z} ({z * 0.01:.2f} um) cell {i}: +{int(e)} px vs neighbours", fill=(255, 0, 0))
    tiles.append((z, im))
    if len(tiles) == 6:
        break
W = max(t.width for _, t in tiles); M = Image.new("RGB", (W, sum(t.height + 6 for _, t in tiles)), (20, 20, 20)); y = 0
for _, t in tiles:
    M.paste(t, (0, y)); y += t.height + 6
M.save(ROOT / f"03_Output/{run}/qc/cell_jumps.png"); print("saved")
