"""Redraw an existing crystal surface map (from 10) without the dense-material panel and drop it from the npz
(2026-12-03: only crystal, sac, cells, nuclei kept). Same colours as 10.
usage: python surface_map_redraw.py <run> [<run> ...]"""
import sys
import numpy as np
from PIL import Image
from xtal_lib import ROOT

CC = np.array([(0, 0, 0), (230, 159, 0), (86, 180, 233), (0, 158, 115), (204, 121, 167)], np.uint8)
cmap = lambda x: np.stack([np.interp(x, [0, .5, 1], [0, 124, 255]), np.interp(x, [0, .5, 1], [32, 123, 233]),
                           np.interp(x, [0, .5, 1], [77, 120, 69])], -1).astype(np.uint8)
for run in sys.argv[1:]:
    E = ROOT / f"03_Output/{run}/explore"
    z = dict(np.load(E / "crystal_surface_map.npz"))
    cov, th = z["cover"], z["thickness_nm"]
    okp = ~np.isnan(cov)
    covimg = np.full(cov.shape + (3,), 255, np.uint8)
    covimg[okp] = np.where((cov[okp] > 0)[:, None], CC[np.minimum(cov[okp].astype(int), len(CC) - 1)], (120, 120, 120))
    thimg = np.where(okp[..., None], cmap(np.clip(np.nan_to_num(th) / 200, 0, 1)), 255).astype(np.uint8)
    gap = np.full((6, cov.shape[1], 3), 255, np.uint8)
    Image.fromarray(np.vstack([covimg, gap, thimg]).repeat(3, 0).repeat(3, 1)).save(E / "crystal_surface_map.png")
    z.pop("dense", None)
    np.savez_compressed(E / "crystal_surface_map.npz", **z)
    print(run, "surface map redrawn without dense material", flush=True)
