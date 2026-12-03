"""Refresh the viewer data for one sample after 10 (meshes): data_<run>.json gets the native crystal/sac volumes and
mesh areas; scene_<run>_hq.glb.txt is shrunk below the 16 MB artifact file limit (shrink_glb).
usage: python viewer_update.py <run>"""
import sys, json, subprocess
from xtal_lib import ROOT

r = sys.argv[1]
p = ROOT / f"03_Output/viewer/data_{r}.json"
d = json.load(open(p))
D = ROOT / f"02_Processed/{r}"
if (D / "native_edges.json").exists():
    S = json.load(open(D / "crystal10_surface_stats.json"))
    E = json.load(open(D / "native_edges.json"))
    a = json.load(open(ROOT / f"03_Output/{r}/explore/mesh_hq_areas_um2.json"))
    S["crystal_surface_um2"] = a.get("crystal", S.get("crystal_surface_um2"))
    S["edges"] = ("crystal + sac edges refined at native resolution, 3D-regularised; artefact voids filled; "
                  "surfaces open where cut by the imaged volume")
    d["surface"] = S
    d["volumes"]["crystal"] = round(E["crystal_um3_native"], 2)
    d["volumes"]["vacuole_crystal"] = round(E["sac_um3_native"], 2)
    for k in ("mitochondria", "dense_on_crystal", "granules", "other_vacuoles"):   # only crystal/sac/cells/nuclei
        d["volumes"].pop(k, None)
    for k in [k for k in S if k.startswith("dense_")]:
        S.pop(k)
    d.pop("per_cell", None)
    json.dump(d, open(p, "w"), indent=1)
subprocess.run([sys.executable, str(ROOT / "scripts/shrink_glb.py"), r, "14"], check=True)
print(r, "viewer files updated", flush=True)
