"""diag - review picture for 31 (envelope31.npz, nothing applied yet): per slice three panels
  1 raw image | 2 current segmentation (outlines) | 3 current outlines + PROPOSED additions (filled)
with a legend on top. usage: python diag/envelope_montage.py <run> [z_um ...]  -> 03_Output/<run>/qc/envelope31_review.png"""
import sys, json
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xtal_lib import RUNS, ROOT, load, proc_dir

run = sys.argv[1]; ENDS = 'ends' in sys.argv; zextra = [float(z) for z in sys.argv[2:] if z != 'ends']
D = proc_dir(run); n = np.load(D / "native_occ10.npz"); b = n["bbox10"]; lo = json.load(open(D / "crop10.json"))["lo10"]
E = np.load(D / "envelope31.npz"); add_sac, add_mem = E["sac"], E["mem"]
occ, sac0 = n["crystal"], n["sac"]; L = load(D / "lab10"); raw = tifffile.memmap(RUNS[run]["bin2"])
nz, ny, nx = occ.shape
F = ImageFont.truetype("/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf", 20)
FB = ImageFont.truetype("/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf", 22)
BLUE, ORANGE, PINK, YEL, WHITE = (86, 180, 233), (230, 159, 0), (204, 121, 167), (240, 228, 66), (255, 255, 255)
zz = np.nonzero([occ[z].max() > 0.5 for z in range(0, nz)])[0]
zs = [int(round(z / 0.01)) - b[0][0] for z in zextra] + list(np.linspace(zz.min(), zz.max(), 6).astype(int)[1:-1])
if ENDS:   # slices close to both ends of the crystal (caps), instead of the evenly spaced ones
    zs = [int(round(z / 0.01)) - b[0][0] for z in zextra] + [zz.min() + k for k in (3, 10, 25, 50)] + [zz.max() - k for k in (50, 25, 10, 3)]
tiles = []
for z in zs:
    if not 0 <= z < nz:
        continue
    g = np.asarray(raw[lo[0] + b[0][0] + z, lo[1] + b[1][0]:lo[1] + b[1][1], lo[2] + b[2][0]:lo[2] + b[2][1]])[:ny, :nx]
    cr = occ[z] > 0.5; s0 = sac0[z] > 0.5
    l = L[b[0][0] + z, b[1][0]:b[1][1], b[2][0]:b[2][1]][:ny, :nx]; cell = (l >= 10) & (l < 30)
    base = np.stack([g] * 3, -1).astype(np.float32)
    p2 = base.copy()
    for m, col in ((cell, PINK), (s0, ORANGE), (cr, BLUE)):
        e = m & ~ndi.binary_erosion(m, iterations=2); p2[e] = col
    p3 = p2.copy(); a = add_sac[z]; mm = add_mem[z] > 0
    p3[a] = p3[a] * 0.35 + np.array(YEL) * 0.65; p3[mm] = p3[mm] * 0.25 + np.array(WHITE) * 0.75
    ys, xs = np.nonzero(cr)
    if not ys.size:
        continue
    sl = (slice(max(ys.min() - 50, 0), ys.max() + 50), slice(max(xs.min() - 50, 0), xs.max() + 50))
    pans = [base[sl], p2[sl], p3[sl]]
    gap = np.full((pans[0].shape[0], 8, 3), 20)
    t = np.concatenate([pans[0], gap, pans[1], gap, pans[2]], 1).astype(np.uint8)
    im = Image.fromarray(t); s = min(1.0, 2400 / im.width); im = im.resize((int(im.width * s), int(im.height * s)))
    head = Image.new("RGB", (im.width, 30), (20, 20, 20)); d = ImageDraw.Draw(head); w3 = im.width // 3
    d.text((6, 4), f"z {(z + b[0][0]) * 0.01:.2f} um", fill=(255, 80, 80), font=FB)
    for k, tt in enumerate(["1  raw image", "2  current segmentation", "3  current + PROPOSED additions (filled)"]):
        d.text((k * w3 + 150 * (k == 0), 4), tt, fill=(230, 230, 230), font=F)
    T = Image.new("RGB", (im.width, im.height + 30)); T.paste(head, (0, 0)); T.paste(im, (0, 30)); tiles.append(T)
W = max(t.width for t in tiles)
leg = Image.new("RGB", (W, 64), (255, 255, 255)); d = ImageDraw.Draw(leg); x = 10
d.text((10, 4), f"{run} - proposal from step 31 (not applied). Outlines = what is segmented now; filled = what would be added:", fill=(0, 0, 0), font=FB)
for col, txt, fill in ((BLUE, "crystal", False), (ORANGE, "sac (current)", False), (PINK, "cell (current)", False),
                       (YEL, "NEW sac", True), ((200, 200, 200), "NEW membrane -> cell", True)):
    if fill:
        d.rectangle([x, 38, x + 30, 58], fill=col, outline=(0, 0, 0))
    else:
        d.rectangle([x, 46, x + 30, 50], fill=col)
    d.text((x + 38, 36), txt, fill=(0, 0, 0), font=F); x += 60 + int(d.textlength(txt, font=F)) + 30
M = Image.new("RGB", (W, 64 + sum(t.height + 6 for t in tiles)), (20, 20, 20)); M.paste(leg, (0, 0)); y = 64
for t in tiles:
    M.paste(t, (0, y)); y += t.height + 6
M.save(ROOT / f"03_Output/{run}/qc/envelope31_review{'_ends' if ENDS else ''}.png"); print("saved", M.size)
