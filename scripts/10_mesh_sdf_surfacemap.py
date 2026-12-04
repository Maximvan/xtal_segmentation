"""10 - (a) smoother meshes from signed-distance maps, (b) flat map of the crystal surface.

(a) Each 10 nm mask -> signed distance (inside +, outside -), light Gaussian, marching cubes at 0. Sub-voxel
    accurate surfaces without the shrinkage/stair-steps of blurred binary masks. Writes a second scene
    (scene_hq.glb, viewer/scene_<run>_hq.glb.txt) for side-by-side comparison; not published automatically.
(b) Crystal surface voxels are mapped to (position along the crystal axis, angle around it). Per surface point:
    covering cell (within 60 nm) and vacuole (sac) thickness. Saved as PNG maps.
usage: python 10_mesh_sdf_surfacemap.py run0910
"""
import sys, json, base64, os
TEST = os.environ.get("TEST", "")     # test build: written as scene_<run>_<TEST>.glb.txt only, nothing else overwritten
CRYS_TARGET = int(os.environ.get("CRYS_TARGET", 50000))   # crystal triangle budget; 0 = not simplified
PUB = bool(os.environ.get("PUB"))   # publication meshes: 4x triangle budget, scene_pub.glb only, no viewer file
MUL = 4 if PUB else 1
import numpy as np, edt, trimesh
import fast_simplification as fs
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from xtal_lib import load, proc_dir, out_dir, ROOT, VX, NT, clean_mesh

run = sys.argv[1]
D, O = proc_dir(run), out_dir(run)
E = O / "explore"; E.mkdir(exist_ok=True)
c10 = json.load(open(D / "crop10.json"))
OFF, V10 = np.array(c10["lo10"]), VX / 2
L = load(D / "lab10")
cells = L.copy()                          # in place (no int temporaries): 10+i cell, 30+i nucleus -> i
cells[L < 10] = 0; cells[(L >= 10) & (L < 30)] -= 10; cells[L >= 30] -= 30
NATIVE = (D / "native_occ10.npz").exists()
MAP = not os.environ.get("NOMAP")
cr = (L == 2) if (MAP or not NATIVE) else None          # only for the surface map / 10 nm fallback
vac = load(D / "vac10").astype(bool) if (MAP or not NATIVE) else None


def sdf_mesh(mask, step=1, target=None, sigma=0.7):
    if mask.sum() < 50:
        return None
    zz, yy, xx = np.where(mask)
    lo = np.maximum([zz.min() - 4, yy.min() - 4, xx.min() - 4], 0)
    hi = [zz.max() + 5, yy.max() + 5, xx.max() + 5]
    m = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    s = edt.edt(m, parallel=NT) - edt.edt(~m, parallel=NT)
    s = ndi.gaussian_filter(s.astype(np.float32), sigma)[::step, ::step, ::step]
    # open (no flat cap) where the object is cut by the edge of the volume: caps decimate into needles
    opn = [(lo[a] == 0, hi[a] >= mask.shape[a]) for a in range(3)]
    s = np.pad(s, 1, constant_values=-5)
    for a, (o0, o1) in enumerate(opn):
        if o0: s[(slice(None),) * a + (0,)] = s[(slice(None),) * a + (1,)]
        if o1: s[(slice(None),) * a + (-1,)] = s[(slice(None),) * a + (-2,)]
    v, f, _, _ = marching_cubes(s, 0.0)
    v = ((v - 1) * step + lo + OFF)[:, ::-1] * V10
    v[:, 1] *= -1
    if target and len(f) > target:
        v, f = fs.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - target / len(f))
    me = trimesh.Trimesh(v, f, process=True)
    trimesh.smoothing.filter_taubin(me, iterations=3)
    return me


C = dict(crystal=(86, 180, 233), vacuole=(240, 228, 66), nucleus=(0, 114, 178), mito=(213, 94, 0),
         )
CELLC = [(230, 159, 0), (200, 200, 200), (170, 150, 120), (150, 170, 190)]
scene = trimesh.Scene()
areas = {}


def add(name, me, rgb):
    if me is None:
        return
    me = clean_mesh(me)
    me.visual.face_colors = [*rgb, 255]
    scene.add_geometry(me, node_name=name, geom_name=name)
    areas[name] = round(float(me.area), 2)
    print(name, len(me.faces), "faces, area", areas[name], flush=True)


ids = [int(i) for i in np.unique(cells) if i > 0]
SLAB = 64   # slices per slab: all full-volume float work is done slab-wise (6M: 6.8 Gvox -> 27 GB per float32 copy)


def slab_gauss(fn, n, sigma, out=None):
    """out[z] = gaussian(fn(z0h, z1h), sigma) slab-wise with a Z halo; fn returns float32 for a slice range"""
    h = int(np.ceil(4 * sigma[0])) + 1
    out = np.empty(n, np.float16) if out is None else out
    for z0 in range(0, n[0], SLAB):
        z1 = min(z0 + SLAB, n[0]); a0, a1 = max(z0 - h, 0), min(z1 + h, n[0])
        out[z0:z1] = ndi.gaussian_filter(fn(a0, a1), sigma)[z0 - a0:z0 - a0 + z1 - z0]
    return out


def coarse_keep(m, min_frac, min_vox, fill=False):
    """connected components on a 2x max-pooled grid (memory: labels of 1/8 the voxels). Returns a function
    giving, for a slab, the full-res mask of kept components (and their filled holes if fill)."""
    import cc3d
    n = m.shape
    pad = [(0, k % 2) for k in n]
    m2 = np.zeros([(k + 1) // 2 for k in n], bool)
    for z0 in range(0, n[0], SLAB):
        z1 = min(z0 + SLAB, n[0]); blk = np.pad(m[z0:z1], [(0, (z1 - z0) % 2)] + pad[1:])
        m2[z0 // 2:z0 // 2 + blk.shape[0] // 2] = blk.reshape(blk.shape[0] // 2, 2, blk.shape[1] // 2, 2, blk.shape[2] // 2, 2).any((1, 3, 5))
    lab, k = cc3d.connected_components(m2, return_N=True, connectivity=26)
    sz = np.bincount(lab.ravel()); sz[0] = 0
    keep = (sz >= max(min_vox / 8, min_frac * sz.max())); keep[0] = False
    K2 = keep[lab]; del lab
    if fill:
        K2 = ndi.binary_fill_holes(K2)
    def up(z0, z1):
        zi = np.arange(z0, z1) // 2; yi = np.arange(n[1]) // 2; xi = np.arange(n[2]) // 2
        return K2[zi][:, yi][:, :, xi]
    return up, k


def regularise(oc, osac):
    """3D consistency for the slice-wise native edges (22 refines every slice on its own -> the edge position
    jitters between slices -> ridges / flakes in 3D). Occupancy is averaged over ~3-5 slices in Z (sub-10 nm XY
    edge is kept), crystal islands removed and holes filled in 3D; the sac is the smoothed crystal+sac envelope
    minus the crystal (a closed shell instead of per-slice strips), small loose pieces removed.
    Memory-light: float16 results, slab-wise filters, components on a 2x max-pooled grid."""
    n = oc.shape
    c = slab_gauss(lambda a, b: oc[a:b].astype(np.float32), n, (1.5, 0.6, 0.6))
    m = c > 0.5
    # crystal pieces < CRYS_FRAC of the main crystal dropped (run0910 edge fragments); run0910 uses 0.01 since
    # 2026-12-04 so the real crystal piece at the tip (z 0.9-1.2 um, ~1.5 %) stays
    up, k = coarse_keep(m, float(os.environ.get("CRYS_FRAC", 0.10)), 1)
    isl = np.zeros(n, bool)                   # dropped islands: never turned into sac below
    for z0 in range(0, n[0], SLAB):
        z1 = min(z0 + SLAB, n[0]); cz = c[z0:z1]; mz = m[z0:z1]
        u = up(z0, z1); isl[z0:z1] = mz & ~u; mz &= u
        cz[m[z0:z1] != (c[z0:z1] > 0.5)] = 0    # islands (not in a kept component)
        for i in range(z1 - z0):                # enclosed holes: per slice, full resolution
            h = ndi.binary_fill_holes(mz[i]) & ~mz[i]
            if h.any():
                cz[i][h] = 1
    del m
    s = slab_gauss(lambda a, b: np.minimum(oc[a:b].astype(np.float32) + osac[a:b].astype(np.float32), 1), n, (2.0, 0.8, 0.8))
    for z0 in range(0, n[0], SLAB):
        z1 = min(z0 + SLAB, n[0]); np.minimum(s[z0:z1], 1 - c[z0:z1], out=s[z0:z1]); s[z0:z1][isl[z0:z1]] = 0
    del isl
    ms = s > 0.5
    up, k = coarse_keep(ms, 0.0, 20000)                        # drop loose pieces < 0.02 um3
    for z0 in range(0, n[0], SLAB):
        z1 = min(z0 + SLAB, n[0]); sz = s[z0:z1]; sz[ms[z0:z1] & ~up(z0, z1)] = 0
    del ms
    print("regularised: crystal %.1f um3, sac %.1f um3 (before %.1f / %.1f)" % (
        np.count_nonzero(c > 0.5) * 1e-6, np.count_nonzero(s > 0.5) * 1e-6,
        sum(float(oc[z:z + SLAB].astype(np.float32).sum()) for z in range(0, n[0], SLAB)) * 1e-6,
        sum(float(osac[z:z + SLAB].astype(np.float32).sum()) for z in range(0, n[0], SLAB)) * 1e-6), flush=True)
    return c, s


def occ_mesh(occ, b10, target, near=None):
    """surface at 50 % occupancy of the (regularised) native-resolution masks. Averaged to a 20 nm grid (the
    occupancy average keeps the sub-voxel edge position), edge-padded so the surface stays OPEN where the object
    leaves the imaged volume (flat caps there decimated into long needle triangles = stripes), small noise
    fragments removed (thousands of them collapsed into garbage triangles), smoothed, then simplified.
    near: crystal field -> faces lying on the crystal surface are dropped (sac inner wall coincided with the
    crystal surface -> yellow/blue flicker). Slab-wise smoothing + 2x block mean (memory-light)."""
    n = occ.shape; sh = [(k // 2) * 2 for k in n]
    o = np.empty([k // 2 for k in sh], np.float32)
    for z0 in range(0, sh[0], SLAB):
        z1 = min(z0 + SLAB, sh[0]); a0, a1 = max(z0 - 4, 0), min(z1 + 4, n[0])
        g = ndi.gaussian_filter(occ[a0:a1].astype(np.float32), 0.7)[z0 - a0:z0 - a0 + z1 - z0, :sh[1], :sh[2]]
        o[z0 // 2:z1 // 2] = g.reshape((z1 - z0) // 2, 2, sh[1] // 2, 2, sh[2] // 2, 2).mean((1, 3, 5))
    o = np.pad(o, 1, mode="edge")
    if o.max() < 0.5:
        return None
    v, f, _, _ = marching_cubes(o, 0.5)
    del o
    v = (v - 1) * 2 + 0.5
    if near is not None:   # nearest lookup (map_coordinates would copy the whole field as float64)
        vi = np.clip(np.rint(v).astype(np.int64), 0, np.array(n) - 1)
        on = near[vi[:, 0], vi[:, 1], vi[:, 2]] > 0.3
        f = f[~on[f].all(1)]
    v = (v + np.array([b[0] for b in b10]) + OFF)[:, ::-1] * V10
    v[:, 1] *= -1
    me = trimesh.Trimesh(v, f, process=True)
    parts = me.split(only_watertight=False)
    sz = np.array([len(p.faces) for p in parts])
    me = trimesh.util.concatenate([p for p, k in zip(parts, sz) if k >= max(2000, 0.01 * sz.max())])
    print(" fragments", len(parts), "kept", int((sz >= max(2000, 0.01 * sz.max())).sum()), flush=True)
    trimesh.smoothing.filter_taubin(me, iterations=10)
    if target and len(me.faces) > target:
        v, f = fs.simplify(me.vertices.astype(np.float32), me.faces.astype(np.int32), target_reduction=1 - target / len(me.faces))
        me = trimesh.Trimesh(v, f, process=True)
    return me


if NATIVE:  # crystal + sac at native resolution (22, 25)
    nat = np.load(D / "native_occ10.npz")
    oc_, os_ = regularise(nat["crystal"], nat["sac"])
    if not PUB and not TEST:   # exactly what is meshed -> slice browser outlines (26)
        np.savez_compressed(D / "native_reg10.npz", crystal=oc_ > 0.5, sac=os_ > 0.5, bbox10=nat["bbox10"])
    mc_ = occ_mesh(oc_, nat["bbox10"], CRYS_TARGET * MUL)
    print(f" crystal mesh: {len(mc_.faces)} triangles (budget {CRYS_TARGET or 'none'})", flush=True)
    add("crystal", mc_, C["crystal"])
    ms_ = occ_mesh(os_, nat["bbox10"], 60000 * MUL, near=oc_)
    if ms_ is not None and mc_ is not None:   # sac pieces > 300 nm from the crystal (e.g. stray block in the top layer)
        from scipy.spatial import cKDTree
        tr = cKDTree(np.asarray(mc_.vertices))
        parts = ms_.split(only_watertight=False)
        keep = [q for q in parts if tr.query(np.asarray(q.vertices)[::5])[0].min() <= 0.3]
        print(" sac pieces far from the crystal dropped:", len(parts) - len(keep), flush=True)
        ms_ = trimesh.util.concatenate(keep) if keep else None
    add("vacuole_crystal", ms_, C["vacuole"])
    del oc_, os_, nat
    print("crystal + sac meshes from native resolution", flush=True)
else:
    add("crystal", sdf_mesh(cr, target=50000), C["crystal"])
    add("vacuole_crystal", sdf_mesh(vac & ~cr, target=60000, sigma=0.5), C["vacuole"])
bc, bn = min(100000, 300000 // max(len(ids), 1)) * MUL, min(45000, 135000 // max(len(ids), 1)) * MUL  # keep file < 16 MB
for k, i in enumerate(ids):
    add(f"cell_{i}", sdf_mesh(cells == i, step=2, target=bc), CELLC[k % len(CELLC)])
    add(f"nucleus_cell{i}", sdf_mesh(L == 30 + i, step=2, target=bn), C["nucleus"])
# only crystal, sac, cells and nuclei are kept (2026-12-03: mitochondria, granules, dense material, LM dropped)
if PUB:
    scene.export(O / "scene_pub.glb")
    print("publication scene MB", round((O / "scene_pub.glb").stat().st_size / 1e6, 1), flush=True)
    sys.exit(0)
if TEST:
    scene.export(O / f"scene_{TEST}.glb"); (ROOT / f"03_Output/viewer/scene_{run}_{TEST}.glb.txt").write_bytes(base64.b64encode((O / f"scene_{TEST}.glb").read_bytes()))
    print("test scene MB (glb / base64):", round((O / f"scene_{TEST}.glb").stat().st_size / 1e6, 1),
          round((ROOT / f"03_Output/viewer/scene_{run}_{TEST}.glb.txt").stat().st_size / 1e6, 1), flush=True)
    sys.exit(0)
scene.export(O / "scene_hq.glb")
(ROOT / f"03_Output/viewer/scene_{run}_hq.glb.txt").write_bytes(base64.b64encode((O / "scene_hq.glb").read_bytes()))
json.dump(areas, open(E / "mesh_hq_areas_um2.json", "w"), indent=1)
print("hq scene MB", round((O / "scene_hq.glb").stat().st_size / 1e6, 1), flush=True)

# ---------------- (b) crystal surface map
import os
if os.environ.get("NOMAP"):   # map unchanged by new meshes (10 nm labels); 6M ran out of memory here
    print("surface map skipped", flush=True); sys.exit(0)
zz, yy, xx = np.where(edt.edt(~cr, parallel=NT) <= 32)
bb = np.s_[zz.min():zz.max() + 1, yy.min():yy.max() + 1, xx.min():xx.max() + 1]
crb, cellb, vacb = cr[bb], cells[bb], vac[bb] & ~cr[bb]
del zz, yy, xx
surf = crb & ~ndi.binary_erosion(crb, np.ones((3, 3, 3)), border_value=1)
P = np.argwhere(surf).astype(np.float32)
mu = P.mean(0)
_, _, vt = np.linalg.svd(P[::max(1, len(P) // 200000)] - mu, full_matrices=False)
ax, e1, e2 = vt[0], vt[1], vt[2]
t = (P - mu) @ ax
ang = np.arctan2((P - mu) @ e2, (P - mu) @ e1)
# per surface voxel attributes
dcell = edt.edt(cellb == 0, parallel=NT)
near = dcell[surf] <= 6
cid = ndi.grey_dilation(cellb, size=13)[surf] * near
# vacuole thickness: distance from the crystal of the farthest vacuole voxel owned by each surface voxel
dcr, ind = ndi.distance_transform_edt(~crb, return_indices=True)
sid = -np.ones(crb.shape, np.int64); sid[surf] = np.arange(surf.sum())
own = sid[ind[0][vacb], ind[1][vacb], ind[2][vacb]]
thick = np.zeros(surf.sum(), np.float32)
np.maximum.at(thick, own[own >= 0], dcr[vacb][own >= 0] * 10)
del dcr, ind, sid
# rasterise: x = position along axis (10 nm px -> 40 nm bins), y = angle (2 deg bins)
bx = ((t - t.min()) / 4).astype(int)
by = ((ang + np.pi) / (2 * np.pi) * 180).astype(int).clip(0, 179)
Wm = bx.max() + 1
def raster(val, fn="max"):
    img = np.full((180, Wm), np.nan, np.float32)
    if fn == "max":
        np.fmax.at(img, (by, bx), val.astype(np.float32))
    return img
CC = np.array([(0, 0, 0), (230, 159, 0), (86, 180, 233), (0, 158, 115), (204, 121, 167)], np.uint8)
cov = raster(cid)
covimg = np.full((180, Wm, 3), 255, np.uint8)
okp = ~np.isnan(cov)
covimg[okp] = np.where((cov[okp] > 0)[:, None], CC[np.minimum(cov[okp].astype(int), len(CC) - 1)], (120, 120, 120))
th = raster(thick)
thn = np.clip(np.nan_to_num(th) / 200, 0, 1)
# cividis-like (colourblind safe): dark blue -> yellow
cmap = lambda x: np.stack([np.interp(x, [0, .5, 1], [0, 124, 255]), np.interp(x, [0, .5, 1], [32, 123, 233]),
                           np.interp(x, [0, .5, 1], [77, 120, 69])], -1).astype(np.uint8)
thimg = np.where(okp[..., None], cmap(thn), 255).astype(np.uint8)
gap = np.full((6, Wm, 3), 255, np.uint8)
big = np.vstack([covimg, gap, thimg]).repeat(3, 0).repeat(3, 1)
Image.fromarray(big).save(E / "crystal_surface_map.png")
np.savez_compressed(E / "crystal_surface_map.npz", cover=cov, thickness_nm=th,
                    bin_um_axis=0.04, bin_deg=2.0)
print("surface map: rows = angle around the crystal axis (0-360 deg), columns = position along axis (40 nm bins)")
print("panels: top covering cell (orange cell 1, sky blue cell 2, grey bare), bottom vacuole thickness 0-200 nm "
      "(dark blue -> yellow)")
print("done")
