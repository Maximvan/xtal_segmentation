"""35 - 3D meshes of the network results next to the current labels, for the comparison viewer (03_Output/net_viewer).

Methods (all on the 20 nm crop grid of 33/34):
  current  : lab10 (cells/nuclei after 28/30) + native_reg10 crystal / sac
  unet     : 33 3D U-Net v2 classes (cells = cytoplasm + nucleus, split into connected pieces; no instances)
  cellpose : 34 fine-tuned Cellpose-SAM instances (cells at 80 nm incl. nucleus, nuclei at 40 nm); crystal / sac
             are not Cellpose classes, so they are not drawn for it
Each mask is meshed at 40 nm (mean-pooled, light Gaussian, marching cubes at 0.5), small pieces dropped, Taubin
smoothed and simplified. Node names: "<method>|<layer>|<id>". Units: um.
usage (SLURM, CPU): python 35_mesh_networks.py <run>
Output: 03_Output/net_viewer/scene_<run>.glb.txt (base64 GLB), data_<run>.json (volumes per object)
"""
import sys, json, base64, time
import numpy as np, trimesh, cc3d
import fast_simplification as fs
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from xtal_lib import ROOT, load, proc_dir

run = sys.argv[1]
D = proc_dir(run)
O = ROOT / "03_Output/net_viewer"; O.mkdir(parents=True, exist_ok=True)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
VX = 0.04          # um, meshing grid
V20 = 0.02 ** 3
BUDGET = {"crystal": 40000, "sac": 40000, "cell": 22000, "nucleus": 15000}
COL = {"crystal": (0, 114, 178, 255), "sac": (230, 159, 0, 255), "nucleus": (204, 121, 167, 255)}
CELL_COLS = [(240, 228, 66), (86, 180, 233), (220, 220, 220), (215, 190, 120), (150, 200, 230), (245, 245, 180)]

# ---------------- masks on the 20 nm crop grid ----------------
c = json.load(open(D / "crop10.json")); lo, hi = c["lo20"], c["hi20"]
L = load(D / "lab10")[::2, ::2, ::2]
sh = tuple(min(a, h - l) for a, l, h in zip(L.shape, lo, hi))
L = np.ascontiguousarray(L[:sh[0], :sh[1], :sh[2]])
n = np.load(D / "native_reg10.npz"); b = n["bbox10"] // 2


def place(m):
    out = np.zeros(sh, bool)
    s = tuple(min(m.shape[i], sh[i] - b[i, 0]) for i in range(3))
    out[b[0, 0]:b[0, 0] + s[0], b[1, 0]:b[1, 0] + s[1], b[2, 0]:b[2, 0] + s[2]] = m[:s[0], :s[1], :s[2]]
    return out


cur_cr = place(n["crystal"][::2, ::2, ::2]); cur_sac = place(n["sac"][::2, ::2, ::2]) & ~cur_cr
del n
P = np.load(ROOT / f"02_Processed/unet3d_all/{run}_pred20v2.npz")["cls"]
log("loaded", sh, P.shape)


def upgrid(m, f):
    u = m.repeat(f, 0).repeat(f, 1).repeat(f, 2)
    out = np.zeros(sh, m.dtype); s = tuple(min(a, q) for a, q in zip(u.shape, sh))
    out[:s[0], :s[1], :s[2]] = u[:s[0], :s[1], :s[2]]
    return out


CPc = np.load(ROOT / f"02_Processed/cellpose_ft/{run}_cells.npz"); CPc = upgrid(CPc["a"], int(CPc["f"]))
CPn = np.load(ROOT / f"02_Processed/cellpose_ft/{run}_nuclei.npz"); CPn = upgrid(CPn["a"], int(CPn["f"]))


# ---------------- meshing ----------------
def pool(m):
    s = tuple(k // 2 * 2 for k in m.shape)
    return m[:s[0], :s[1], :s[2]].reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2).mean((1, 3, 5), dtype=np.float32)


def mesh(m, target, min_um3):
    if m.sum() * V20 < min_um3:
        return None
    zz, yy, xx = [np.flatnonzero(m.any(axis=a)) for a in ((1, 2), (0, 2), (0, 1))]
    z0, y0, x0 = [max(int(a[0]) - 4, 0) // 2 * 2 for a in (zz, yy, xx)]
    sub = m[z0:zz[-1] + 5, y0:yy[-1] + 5, x0:xx[-1] + 5]
    f = ndi.gaussian_filter(pool(sub), 0.8)
    f = np.pad(f, 1)
    if f.max() < 0.5:
        return None
    v, fc, _, _ = marching_cubes(f, 0.5)
    v = (v - 1 + 0.5) * VX + np.array([z0, y0, x0]) * 0.02
    me = trimesh.Trimesh(v[:, ::-1], fc[:, ::-1], process=True)       # x, y, z order for the viewer
    parts = me.split(only_watertight=False)
    if len(parts) > 1:
        sz = np.array([len(p.faces) for p in parts])
        parts = [p for p, k in zip(parts, sz) if k >= max(300, 0.02 * sz.max())]
        if not parts:
            return None
        me = trimesh.util.concatenate(parts)
    trimesh.smoothing.filter_taubin(me, iterations=6)
    if len(me.faces) > target:
        vv, ff = fs.simplify(me.vertices.astype(np.float32), me.faces.astype(np.int32),
                             target_reduction=1 - target / len(me.faces))
        me = trimesh.Trimesh(vv, ff, process=True)
    return me


scene = trimesh.Scene(); info = {}


def add(method, layer, i, m, col=None, min_um3=0.05):
    me = mesh(m, BUDGET[layer], min_um3)
    if me is None:
        return
    rgba = col or COL[layer]
    me.visual = trimesh.visual.ColorVisuals(me, face_colors=np.tile(np.array(rgba, np.uint8), (len(me.faces), 1)))
    name = f"{method}|{layer}|{i}"
    scene.add_geometry(me, node_name=name, geom_name=name)
    info.setdefault(method, {}).setdefault(layer, {})[str(i)] = round(float(m.sum() * V20), 2)
    log(name, len(me.faces), "faces", info[method][layer][str(i)], "um3")


# current labels
add("current", "crystal", 1, cur_cr, min_um3=0.5)
add("current", "sac", 1, cur_sac, min_um3=0.05)
for k, i in enumerate(sorted(int(x) for x in np.unique(L) if 10 <= x < 30)):
    add("current", "cell", k + 1, (L == i) | (L == i + 20), CELL_COLS[k % 6] + (255,), min_um3=2)
    add("current", "nucleus", k + 1, L == i + 20, min_um3=0.5)
# 3D U-Net v2
add("unet", "crystal", 1, P == 1, min_um3=0.5)
add("unet", "sac", 1, P == 2, min_um3=0.05)
cells = cc3d.connected_components((P == 3) | (P == 4), connectivity=6)
sz = np.bincount(cells.ravel()); sz[0] = 0
for k, j in enumerate([j for j in np.argsort(-sz) if sz[j] * V20 >= 5][:12]):
    cm = cells == j
    add("unet", "cell", k + 1, cm, CELL_COLS[k % 6] + (255,), min_um3=5)
    add("unet", "nucleus", k + 1, cm & (P == 4), min_um3=0.5)
# fine-tuned Cellpose
sz = np.bincount(CPc.ravel()); sz[0] = 0
keep = [j for j in np.argsort(-sz) if sz[j] * V20 >= 5]
for k, j in enumerate(keep[:12]):
    cm = CPc == j
    add("cellpose", "cell", k + 1, cm, CELL_COLS[k % 6] + (255,), min_um3=5)
    inside = np.bincount(CPn[cm].ravel(), minlength=CPn.max() + 1); tot = np.bincount(CPn.ravel(), minlength=CPn.max() + 1)
    nid = np.flatnonzero((inside > 0.5 * tot) & (tot * V20 >= 0.05)); nid = nid[nid > 0]
    add("cellpose", "nucleus", k + 1, np.isin(CPn, nid), min_um3=0.5)

glb = scene.export(file_type="glb")
(O / f"scene_{run}.glb.txt").write_bytes(base64.b64encode(glb))
json.dump(dict(run=run, extent_um=[round(s * 0.02, 2) for s in sh[::-1]], volumes_um3=info),
          open(O / f"data_{run}.json", "w"), indent=1)
log("scene MB (base64)", round((O / f"scene_{run}.glb.txt").stat().st_size / 1e6, 1))
