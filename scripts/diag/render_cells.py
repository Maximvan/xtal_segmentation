"""diag - render the viewer meshes (scene_hq.glb) of one sample from 6 directions, cells opaque, to check the 3D cell
shape (holes, missing parts). usage: python diag/render_cells.py <run>  -> 03_Output/<run>/qc/cells_3d.png"""
import sys
from pathlib import Path
import numpy as np, trimesh, pyvista as pv
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xtal_lib import ROOT

pv.OFF_SCREEN = True
run = sys.argv[1]
sc = trimesh.load(ROOT / f"03_Output/{run}/scene_hq.glb", force="scene")
col = {"crystal": (86, 180, 233), "vacuole_crystal": (230, 159, 0)}
P = np.vstack([np.asarray(m.vertices) for m in sc.geometry.values()]); c = P.mean(0); R = np.ptp(P, 0).max()
dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
tiles = []
for cut in (False, True):   # row 1: whole cell; row 2: cell only (no crystal/sac) to see holes
    for d in dirs:
        p = pv.Plotter(off_screen=True, window_size=(500, 500)); p.set_background("white")
        for n, m in sc.geometry.items():
            if cut and not n.startswith("cell_"):
                continue
            cc = col.get(n, (204, 121, 167) if n.startswith("nucleus") else (170, 170, 170))
            p.add_mesh(pv.wrap(m), color=cc, smooth_shading=True)
        p.camera.focal_point = c; p.camera.position = c + np.array(d) * R * 3
        p.camera.up = (0, 0, 1) if d[2] == 0 else (0, 1, 0); p.camera.parallel_projection = True
        p.reset_camera(); tiles.append(Image.fromarray(p.screenshot(return_img=True))); p.close()
M = Image.new("RGB", (6 * 500, 2 * 500), (255, 255, 255))
for i, t in enumerate(tiles):
    M.paste(t, ((i % 6) * 500, (i // 6) * 500))
(ROOT / f"03_Output/{run}/qc").mkdir(exist_ok=True); M.save(ROOT / f"03_Output/{run}/qc/cells_3d.png")
print("saved", {n: len(m.faces) for n, m in sc.geometry.items()})
