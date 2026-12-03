"""Remove layers from an existing scene (viewer GLB) without re-meshing: keeps only crystal, sac
(vacuole_crystal), cells and nuclei (2026-12-03: mitochondria, granules, dense material and LM dropped).
usage: python drop_layers.py <run> [<run> ...]"""
import sys, base64
import trimesh
from xtal_lib import ROOT

KEEP = ("crystal", "vacuole_crystal", "cell_", "nucleus_cell")
for run in sys.argv[1:]:
    # viewer scene only; the publication render (24) already picks crystal / sac / cells by name
    for glb, txt in ((ROOT / f"03_Output/{run}/scene_hq.glb", ROOT / f"03_Output/viewer/scene_{run}_hq.glb.txt"),):
        if not glb.exists():
            continue
        sc = trimesh.load(glb, force="scene")
        drop = [n for n in sc.graph.nodes_geometry if not n.startswith(KEEP)]
        if not drop:
            print(run, glb.name, "nothing to drop", flush=True); continue
        sc.delete_geometry([sc.graph[n][1] for n in drop])
        data = sc.export(file_type="glb")
        glb.write_bytes(data)
        if txt is not None:
            txt.write_text(base64.b64encode(data).decode())
        print(run, glb.name, "dropped", sorted(drop), "->", round(len(data) / 1e6, 1), "MB", flush=True)
