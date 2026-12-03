"""diagnostic: grey levels (smoothed, as 28) of labelled nucleus per cell vs cytoplasm vs the unlabelled dark lobes of
run0110 cell 1 (z 4.5 / 6.24 um), to set the dark (granule/debris) cut-off"""
import json, numpy as np, tifffile, sys
sys.path.insert(0, "..")
from scipy import ndimage as ndi
from xtal_lib import load, proc_dir
D = proc_dir("run0110"); c = json.load(open(D / "crop10.json")); lo, hi = c["lo20"], c["hi20"]
B = load(D / "lab10_before28")
img = tifffile.memmap(D / "img20.tif")
for zu in (4.5, 6.24, 12.5, 16.0):
    z = int(round(zu / 0.02))
    L = B[2 * z, ::2, ::2]; sh = (min(L.shape[0], hi[1] - lo[1]), min(L.shape[1], hi[2] - lo[2])); L = L[:sh[0], :sh[1]]
    g = np.asarray(img[lo[0] + z - 3:lo[0] + z + 4, lo[1]:lo[1] + sh[0], lo[2]:lo[2] + sh[1]], np.float32)
    g = ndi.gaussian_filter(ndi.gaussian_filter(g, 1), 2)[3]
    print(f"z {zu}:", {int(k): [round(float(np.percentile(g[L == k], p)), 1) for p in (1, 10, 50, 90)] for k in np.unique(L) if k >= 10 and (L == k).sum() > 500})
