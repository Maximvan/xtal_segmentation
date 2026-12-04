"""diag - grey profiles along the outward normal of the crystal surface in one slice, with the labels along them,
to see the real layer sequence (crystal -> sac -> membrane -> thin cytoplasm -> resin) where the user says the sac /
cell layer is missed. usage: python diag/radial_profiles.py <run> <z_um> [n_points]
-> 03_Output/<run>/qc/profiles_z<z>.png (left: slice with numbered normals; right: profiles, label colour strip)"""
import sys, json
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xtal_lib import RUNS, ROOT, load, proc_dir

run, zum = sys.argv[1], float(sys.argv[2]); NP = int(sys.argv[3]) if len(sys.argv) > 3 else 16
D = proc_dir(run); n = np.load(D / "native_occ10.npz"); b = n["bbox10"]; lo = json.load(open(D / "crop10.json"))["lo10"]
z = int(round(zum / 0.01)) - b[0][0]
cr = n["crystal"][z].astype(np.float32) > 0.5; sac = n["sac"][z].astype(np.float32) > 0.5
raw = tifffile.memmap(RUNS[run]["bin2"])
g = np.asarray(raw[lo[0] + b[0][0] + z, lo[1] + b[1][0]:lo[1] + b[1][1], lo[2] + b[2][0]:lo[2] + b[2][1]], np.float32)[:cr.shape[0], :cr.shape[1]]
L = load(D / "lab10")[b[0][0] + z, b[1][0]:b[1][1], b[2][0]:b[2][1]][:cr.shape[0], :cr.shape[1]]
gs = ndi.gaussian_filter(g, 1.0)
# signed distance -> smooth outward normal
sd = ndi.distance_transform_edt(~cr) - ndi.distance_transform_edt(cr)
sds = ndi.gaussian_filter(sd, 6); gy, gx = np.gradient(sds)
edge = cr & ~ndi.binary_erosion(cr)
ys, xs = np.nonzero(edge); cy, cx = ys.mean(), xs.mean()
ang = np.arctan2(ys - cy, xs - cx); order = np.argsort(ang)
pick = order[np.linspace(0, len(order) - 1, NP, endpoint=False).astype(int)]
T = np.arange(-10, 61)                                         # -100 nm (inside crystal) .. +600 nm
cols = {"crystal": (0.34, 0.71, 0.91), "sac": (0.90, 0.62, 0.0), "cell": (0.6, 0.6, 0.6), "nucleus": (0.8, 0.47, 0.65),
        "other": (0.4, 0.3, 0.2), "resin": (1, 1, 1)}
def cls(yy, xx):
    if cr[yy, xx]: return "crystal"
    if sac[yy, xx]: return "sac"
    l = L[yy, xx]
    return "nucleus" if l >= 30 else "cell" if l >= 10 else "other" if l == 3 else "resin" if l == 1 else "crystal"
fig = plt.figure(figsize=(22, 2.2 * ((NP + 1) // 2) + 2)); gsp = fig.add_gridspec((NP + 1) // 2, 3, width_ratios=[2.2, 1, 1])
ax0 = fig.add_subplot(gsp[:, 0]); ax0.imshow(g, cmap="gray", vmin=0, vmax=255)
ax0.contour(cr, [0.5], colors=[cols["crystal"]], linewidths=0.6); ax0.contour(sac, [0.5], colors=[cols["sac"]], linewidths=0.6)
ax0.contour((L >= 10) & (L < 30), [0.5], colors=["w"], linewidths=0.5)
rows = []
for k, i in enumerate(pick):
    y0, x0 = ys[i], xs[i]; ny, nx = gy[y0, x0], gx[y0, x0]; nn = np.hypot(ny, nx) + 1e-9; ny, nx = ny / nn, nx / nn
    py = np.clip(np.rint(y0 + T * ny).astype(int), 0, cr.shape[0] - 1); px = np.clip(np.rint(x0 + T * nx).astype(int), 0, cr.shape[1] - 1)
    prof = ndi.map_coordinates(gs, [y0 + T * ny, x0 + T * nx], order=1)
    lab = [cls(a, c) for a, c in zip(py, px)]
    ax0.plot(px, py, "y-", lw=0.8); ax0.text(px[-1], py[-1], str(k), color="yellow", fontsize=9)
    ax = fig.add_subplot(gsp[k % ((NP + 1) // 2), 1 + k // ((NP + 1) // 2)])
    ax.plot(T * 10, prof, "k-", lw=1)
    for t, l in zip(T, lab):
        ax.axvspan(t * 10 - 5, t * 10 + 5, ymin=0, ymax=0.08, color=cols[l], lw=0)
    ax.set_ylim(40, 240); ax.set_xlim(T[0] * 10, T[-1] * 10); ax.axvline(0, color="b", lw=0.5)
    ax.set_title(f"{k}", fontsize=8, loc="left"); ax.tick_params(labelsize=7)
    rows.append(prof)
ax0.set_title(f"{run} z {zum} um: normals (yellow); crystal blue, sac orange, cell white")
fig.suptitle("grey along the outward normal (nm from the crystal edge); strip = current label (blue crystal, orange sac, grey cell, pink nucleus, brown other, white resin)")
fig.tight_layout(); out = ROOT / f"03_Output/{run}/qc/profiles_z{zum:.2f}.png"; fig.savefig(out, dpi=80)
R = np.array(rows); print("median profile (every 50 nm from -100):", np.round(np.median(R, 0)[::5]).astype(int).tolist())
print("saved", out)
