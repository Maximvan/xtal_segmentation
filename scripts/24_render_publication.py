"""24 - Publication renders: crystal | crystal + sac | crystal + sac + cells, for largeXtal_cM, run0910, run0110.

Meshes from 10 in publication mode (PUB=1 -> 03_Output/<run>/scene_pub.glb, 4x triangle budget). Offscreen VTK
(PyVista, NVIDIA EGL), orthographic camera perpendicular to the crystal's long axis (PCA), same scale (um per
pixel) in every panel so sizes are comparable; depth peeling for the translucent cells, SSAA anti-aliasing.
Colours (red-green colour-blind safe, Okabe-Ito): crystal sky blue, sac orange, cells translucent grey.
Outputs in 03_Output/publication/:
  panel_<run>_<stage>.png      single panels (stage: 1_crystal, 2_sac, 3_cells), 300 dpi-ready
  figure_crystal_sac_cells.png/.pdf   3 x 3 figure (rows: samples, columns: stages) with scale bars
  turn_<run>.mp4               movie, 3 stages stacked, one full turn around the crystal axis + tilt (12 s, 30 fps)
usage: VTK_DEFAULT_EGL_DEVICE_INDEX=<rtx> python 24_render_publication.py [still|movie|all]
"""
import sys, os
import numpy as np, trimesh, pyvista as pv, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
from xtal_lib import ROOT

pv.OFF_SCREEN = True
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
O = ROOT / "03_Output/publication"; O.mkdir(parents=True, exist_ok=True)
RUNS = [("largeXtal_cM", "Large crystal (cM)"), ("run0910", "run 0910"), ("run0110", "run 0110")]
STAGES = [("1_crystal", "Crystal"), ("2_sac", "Crystal + sac"), ("3_cells", "Crystal + sac + cells")]
COL = dict(crystal=(86, 180, 233), sac=(230, 159, 0), cell=(150, 150, 150))
UMPX = 0.025              # um per pixel in the stills (common scale for all panels)
FONT = "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf"
FONTB = "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf"


def load(run):
    f = ROOT / f"03_Output/{run}/scene_pub.glb"
    if not f.exists() or os.environ.get("DRAFT"):
        f = ROOT / f"03_Output/{run}/scene_hq.glb"; print(run, "draft: viewer meshes", flush=True)
    sc = trimesh.load(f, force="scene")
    g = {n: m for n, m in sc.geometry.items()}
    def pvm(m):
        p = pv.wrap(m).compute_normals(cell_normals=False, split_vertices=False, auto_orient_normals=False)
        return p
    sac = g.get("vacuole_crystal")
    if sac is not None:   # the sac wraps the crystal: drop loose pieces > 300 nm from the crystal surface
        from scipy.spatial import cKDTree
        tree = cKDTree(np.asarray(g["crystal"].vertices))
        parts = [q for q in sac.split(only_watertight=False) if tree.query(np.asarray(q.vertices)[::10])[0].min() <= 0.3]
        sac = trimesh.util.concatenate(parts) if parts else None
    out = dict(crystal=pvm(g["crystal"]), sac=pvm(sac) if sac is not None else None,
               cells=[pvm(m) for n, m in g.items() if n.startswith("cell_")])
    return out


def frame_of(M):
    """PCA frame of the crystal: a1 long axis, a2/a3 perpendicular; centre"""
    P = np.asarray(M["crystal"].points)
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P[::max(1, len(P) // 100000)] - c, full_matrices=False)
    return c, vt[0], vt[1], vt[2]


def view(a1, a2, a3, ang, elev=20):
    """camera direction rotating around the long axis; a1 stays horizontal on screen"""
    t, e = np.radians(ang), np.radians(elev)
    d = np.cos(t) * a3 + np.sin(t) * a2
    up = np.cross(d, a1); up /= np.linalg.norm(up)
    d = np.cos(e) * d + np.sin(e) * up
    up = np.cross(d, a1); up /= np.linalg.norm(up)
    return d, up


def extent(M, c, a1, a2, a3, ang, elev=20):
    """half width / height on screen of everything (cells included) for this view"""
    d, up = view(a1, a2, a3, ang, elev)
    right = np.cross(up, d)
    P = np.vstack([np.asarray(M["crystal"].points)] + [np.asarray(m.points)[::5] for m in M["cells"]]) - c
    return np.abs(P @ right).max(), np.abs(P @ up).max(), (P @ right).mean(), (P @ up).mean()


def add_stage(p, M, k):
    kw = dict(smooth_shading=True, specular=0.25, specular_power=20, ambient=0.18, diffuse=0.85)
    p.add_mesh(M["crystal"], color=COL["crystal"], **kw)
    if k >= 1 and M["sac"] is not None:
        p.add_mesh(M["sac"], color=COL["sac"], **kw)
    if k >= 2:
        for m in M["cells"]:
            p.add_mesh(m, color=COL["cell"], opacity=0.22, smooth_shading=True, specular=0.1, ambient=0.3)


def setup(p, c, a1, a2, a3, ang, half_h, shift=(0, 0), elev=20):
    d, up = view(a1, a2, a3, ang, elev)
    right = np.cross(up, d)
    f = c + shift[0] * right + shift[1] * up
    p.camera.position = tuple(f + d * 200); p.camera.focal_point = tuple(f); p.camera.up = tuple(up)
    p.camera.parallel_projection = True
    p.camera.parallel_scale = half_h
    p.camera.clipping_range = (1, 400)


def new_plotter(size, shape=(1, 1), bg="white"):
    p = pv.Plotter(off_screen=True, window_size=size, shape=shape, border=False)
    p.set_background(bg)
    p.enable_depth_peeling(number_of_peels=12)
    p.enable_anti_aliasing("ssaa")
    return p


def scalebar(img, um_per_px, um=5, color=(0, 0, 0), font=None, margin=40):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    L = int(round(um / um_per_px)); H, W = img.shape[:2]
    x1, y = W - margin, H - margin
    dr.rectangle([x1 - L, y - max(4, H // 150), x1, y], fill=color)
    f = font or ImageFont.truetype(FONT, max(18, H // 22))
    tw = dr.textlength(f"{um} µm", font=f)
    dr.text((x1 - L / 2 - tw / 2, y - max(4, H // 150) - f.size - 6), f"{um} µm", fill=color, font=f)
    return np.asarray(im)


ANG0 = 0.0
if MODE in ("still", "all"):
    data = {}
    for run, _ in RUNS:
        M = load(run); c, a1, a2, a3 = frame_of(M)
        data[run] = (M, c, a1, a2, a3, extent(M, c, a1, a2, a3, ANG0))
    W = int(2 * max(e[0] for *_, e in data.values()) * 1.04 / UMPX)
    panels = {}
    for run, _ in RUNS:
        M, c, a1, a2, a3, (hw, hh, mx, my) = data[run]
        H = int(2 * hh * 1.06 / UMPX)
        for k, (st, _) in enumerate(STAGES):
            p = new_plotter((W, H))
            add_stage(p, M, k); setup(p, c, a1, a2, a3, ANG0, H * UMPX / 2, (0, my))
            img = p.screenshot(return_img=True); p.close()
            Image.fromarray(img).save(O / f"panel_{run}_{st}.png", dpi=(300, 300))
            panels[run, st] = img
            print(run, st, img.shape, flush=True)
    # 3 x 3 figure: rows samples, columns stages, scale bar in the last column of each row
    fB = ImageFont.truetype(FONTB, 64); fR = ImageFont.truetype(FONT, 52)
    gap, top, lab_h = 30, 110, 80
    rows = []
    for r, (run, lab) in enumerate(RUNS):
        ims = [panels[run, st] for st, _ in STAGES]
        ims[-1] = scalebar(ims[-1], UMPX, 5, font=fR)
        rows.append(np.concatenate(sum([[im, np.full((im.shape[0], gap, 3), 255, np.uint8)] for im in ims], [])[:-1], 1))
    Wt = rows[0].shape[1]
    canvas = Image.new("RGB", (Wt, top + sum(r.shape[0] + lab_h for r in rows) + gap * (len(rows) - 1)), "white")
    dr = ImageDraw.Draw(canvas)
    for j, (_, t) in enumerate(STAGES):                      # column titles
        x = j * (W + gap) + W / 2
        dr.text((x - dr.textlength(t, font=fB) / 2, 20), t, fill="black", font=fB)
    y = top
    for (run, lab), row in zip(RUNS, rows):                   # sample name above each row, left aligned
        dr.text((10, y + 10), lab, fill="black", font=fR)
        canvas.paste(Image.fromarray(row), (0, y + lab_h))
        y += row.shape[0] + lab_h + gap
    canvas.save(O / "figure_crystal_sac_cells.png", dpi=(300, 300))
    canvas.save(O / "figure_crystal_sac_cells.pdf", resolution=300)
    print("figure", canvas.size, flush=True)

if MODE in ("movie", "all"):
    FW, FH, NF, FPS, TILT = 1920, 1080, 360, 30, 35     # 12 s per turn
    fR = ImageFont.truetype(FONT, 34); fB = ImageFont.truetype(FONTB, 38)
    for run, lab in RUNS:
        M = load(run); c, a1, a2, a3 = frame_of(M)
        # framing that fits every angle: max extent over the turn
        ex = [extent(M, c, a1, a2, a3, a, e) for a in range(0, 360, 15) for e in (-TILT + 20, 20, TILT + 20)]
        hw = max(e[0] for e in ex); hh = max(max(abs(e[1]), 0) for e in ex)
        rowh = (FH - 60) // 3
        um_px = max(2 * hw * 1.05 / FW, 2 * hh * 1.05 / rowh)
        p = new_plotter((FW, rowh * 3), shape=(3, 1))
        for k in range(3):
            p.subplot(k, 0); add_stage(p, M, k)
        w = iio.get_writer(O / f"turn_{run}.mp4", fps=FPS, codec="libx264", quality=None,
                           pixelformat="yuv420p", ffmpeg_params=["-crf", "18", "-preset", "slow"])
        for i in range(NF):
            a = ANG0 + 360.0 * i / NF                      # one full turn around the crystal's long axis
            el = 20 + TILT * np.sin(2 * np.pi * i / NF)      # + a gentle tilt so the ends come into view
            for k in range(3):
                p.subplot(k, 0); setup(p, c, a1, a2, a3, a, rowh * um_px / 2, elev=el)
            p.render()                                       # without this every frame repeated the first one
            img = p.screenshot(return_img=True)
            fr = np.full((FH, FW, 3), 255, np.uint8); fr[60:60 + img.shape[0], :img.shape[1]] = img
            im = Image.fromarray(fr); dr = ImageDraw.Draw(im)
            dr.text((30, 12), lab, fill="black", font=fB)
            for k, (_, t) in enumerate(STAGES):
                dr.text((30, 60 + k * rowh + 8), t, fill=(60, 60, 60), font=fR)
            fr = scalebar(np.asarray(im), um_px, 5, font=fR, margin=30)
            w.append_data(fr)
        w.close(); p.close()
        print("movie", run, flush=True)
