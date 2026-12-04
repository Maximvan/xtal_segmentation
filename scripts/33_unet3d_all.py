"""33 - One 3D U-Net for all classes (resin, crystal, sac, cytoplasm, nucleus + cell-cell boundary) at 20 nm.

Trained on the current labels of all three samples as dense pseudo-labels (no new annotation):
  cells / nuclei : lab10 after 28/30 (accepted by the user)
  crystal / sac  : native_reg10 (2D U-Net on Jasmijn's annotations + 22/25 refinement), after sac_revert
A 20 nm band on each side of every class border is ignored, so the network places the borders from the image
itself instead of copying the threshold edges. The last 20 % of axis 0 of every sample is held out (validation).
The earlier 3D net (21) was small and trained on sparse strokes only; this one sees whole cells (128^3 = 2.6 um).
usage (SLURM, 1 GPU): python 33_unet3d_all.py train [iters] | predict <run>
Outputs: 02_Processed/unet3d_all/{net.pt, <run>_pred20.npz}, 03_Output/unet3d_all/{train_log.json, <run>_*.png,
         <run>_metrics.json}
"""
import sys, os, json, time
import numpy as np, tifffile, edt
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from xtal_lib import ROOT, load, proc_dir

W = ROOT / "02_Processed/unet3d_all"; W.mkdir(parents=True, exist_ok=True)
O = ROOT / "03_Output/unet3d_all"; O.mkdir(parents=True, exist_ok=True)
SAMPLES = ["run0910", "run0110", "largeXtal_cM"]
NAMES = ["resin", "crystal", "sac", "cytoplasm", "nucleus"]
NC, IGN, P, HOLD = 5, 255, 128, 0.8
TAG = os.environ.get("TAG", "")   # v2: sac kept inside the ignore band (it is only a few voxels thick), sac weight 6
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
dev = "cuda"


def load_sample(run):
    """grey (uint8) + class labels (uint8, IGN where unknown/border) + cell-cell boundary (bool), 20 nm, crop frame"""
    D = proc_dir(run)
    c = json.load(open(D / "crop10.json")); lo, hi = c["lo20"], c["hi20"]
    L10 = load(D / "lab10")[::2, ::2, ::2]
    sh = tuple(min(a, h - l) for a, l, h in zip(L10.shape, lo, hi))
    L10 = L10[:sh[0], :sh[1], :sh[2]]
    G = np.ascontiguousarray(tifffile.memmap(D / "img20.tif")[lo[0]:lo[0] + sh[0], lo[1]:lo[1] + sh[1], lo[2]:lo[2] + sh[2]])
    Y = np.full(sh, IGN, np.uint8)
    Y[L10 == 1] = 0
    Y[(L10 == 3) | ((L10 >= 10) & (L10 < 30))] = 3
    Y[L10 >= 30] = 4
    Y[L10 == 2] = IGN                     # replaced by the native crystal below
    n = np.load(D / "native_reg10.npz"); b = n["bbox10"] // 2
    for k, cls in (("crystal", 1), ("sac", 2)):
        m = n[k][::2, ::2, ::2]
        s = tuple(min(m.shape[i], sh[i] - b[i, 0]) for i in range(3))
        sub = Y[b[0, 0]:b[0, 0] + s[0], b[1, 0]:b[1, 0] + s[1], b[2, 0]:b[2, 0] + s[2]]
        sub[m[:s[0], :s[1], :s[2]]] = cls
    # ignore band: voxels within 1 voxel (20 nm) of a different class (both sides -> 40 nm band)
    lab = Y.copy(); border = np.zeros(sh, bool)
    for ax in range(3):
        a = np.swapaxes(lab, 0, ax); bd = np.swapaxes(border, 0, ax)
        d = (a[1:] != a[:-1]) & (a[1:] != IGN) & (a[:-1] != IGN)
        bd[1:] |= d; bd[:-1] |= d
    Y[border & ~((lab == 2) if TAG == "v2" else False)] = IGN
    # cell-cell boundary target: cell voxels within 40 nm of another cell
    cid = np.where((L10 >= 10) & (L10 < 30), L10 - 10, np.where(L10 >= 30, L10 - 30, 0)).astype(np.uint8)
    bnd = np.zeros(sh, bool)
    for i in np.unique(cid[cid > 0]):
        mi = cid == i
        near_other = edt.edt(~((cid > 0) & ~mi), parallel=8, black_border=False) <= 2
        bnd |= mi & near_other
    log(run, "shape", sh, "class voxels", np.bincount(Y.ravel(), minlength=256)[[0, 1, 2, 3, 4, IGN]].tolist(),
        "boundary", int(bnd.sum()))
    return G, Y, bnd


class UNet3D(nn.Module):
    def __init__(s, b=24, nout=NC + 1):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                                            nn.Conv3d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
        ch = [b, 2 * b, 4 * b, 8 * b, 12 * b]
        s.enc = nn.ModuleList([blk(1, ch[0])] + [blk(ch[i], ch[i + 1]) for i in range(4)])
        s.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, 2) for i in range(4)])
        s.dec = nn.ModuleList([blk(2 * ch[i], ch[i]) for i in range(4)])
        s.out = nn.Conv3d(ch[0], nout, 1)

    def forward(s, x):
        f = []
        for i, e in enumerate(s.enc):
            x = e(x if i == 0 else F.max_pool3d(x, 2)); f.append(x)
        for i in reversed(range(4)):
            x = s.dec[i](torch.cat([s.up[i](x), f[i]], 1))
        return s.out(x)


def norm(g):
    return (g.astype(np.float32) - 160.0) / 40.0


def train(iters):
    data = {r: load_sample(r) for r in SAMPLES}
    rng = np.random.default_rng(0)
    # sampling centres: half anywhere in the training part, half on non-resin labels
    fg = {}
    for r, (G, Y, B) in data.items():
        z1 = int(Y.shape[0] * HOLD)
        idx = np.flatnonzero(np.isin(Y[:z1], [1, 2, 3, 4]).ravel()[::97]) * 97
        fg[r] = np.stack(np.unravel_index(idx, Y[:z1].shape), 1)
    net = UNet3D().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=iters, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    cw = torch.tensor([0.5, 1.5, 6.0 if TAG == "v2" else 3.0, 1.0, 1.5], device=dev)
    hist = []

    def patch(r, val=False):
        G, Y, B = data[r]; Z = Y.shape[0]; z1 = int(Z * HOLD)
        lo_z, hi_z = (z1, Z) if val else (0, z1)
        if not val and rng.random() < 0.6:
            c = fg[r][rng.integers(len(fg[r]))]
        else:
            c = [rng.integers(lo_z, hi_z), rng.integers(Y.shape[1]), rng.integers(Y.shape[2])]
        st = [int(np.clip(c[i] - P // 2, (lo_z if i == 0 else 0), max((hi_z if i == 0 else Y.shape[i]) - P, 0)))
              for i in range(3)]
        sl = tuple(slice(s, s + P) for s in st)
        g, y, bb = norm(G[sl]), Y[sl], B[sl]
        pad = [(0, P - n) for n in g.shape]
        g = np.pad(g, pad, constant_values=1.0); y = np.pad(y, pad, constant_values=IGN); bb = np.pad(bb, pad)
        if not val:                                       # isotropic grid: any axis permutation / flip is valid
            perm = rng.permutation(3); g, y, bb = (a.transpose(perm) for a in (g, y, bb))
            for ax in range(3):
                if rng.random() < 0.5:
                    g, y, bb = (np.flip(a, ax) for a in (g, y, bb))
            g = g * rng.uniform(0.85, 1.15) + rng.uniform(-0.15, 0.15) + rng.normal(0, rng.uniform(0, 0.1), g.shape)
        return np.ascontiguousarray(g), np.ascontiguousarray(y), np.ascontiguousarray(bb)

    def batch(n, val=False):
        ps = [patch(SAMPLES[rng.integers(3)] if not val else SAMPLES[k % 3], val) for k in range(n)]
        g = torch.from_numpy(np.stack([p[0] for p in ps])[:, None]).to(dev, torch.float32)
        y = torch.from_numpy(np.stack([p[1] for p in ps]).astype(np.int64)).to(dev)
        b = torch.from_numpy(np.stack([p[2] for p in ps]).astype(np.float32)).to(dev)
        return g, y, b

    def loss_fn(o, y, b):
        ce = F.cross_entropy(o[:, :NC].float(), y, weight=cw, ignore_index=IGN)
        cellv = (y == 3) | (y == 4) | (b > 0)
        bl = F.binary_cross_entropy_with_logits(o[:, NC].float()[cellv], b[cellv], pos_weight=torch.tensor(5., device=dev)) \
            if cellv.any() else o.sum() * 0
        return ce + 0.5 * bl

    val_rng_state = np.random.default_rng(123)
    vals = []
    rng_bak = rng
    rng = val_rng_state
    vals = [batch(2, True) for _ in range(12)]
    rng = rng_bak
    for it in range(1, iters + 1):
        net.train()
        g, y, b = batch(2)
        with torch.autocast("cuda", torch.bfloat16):
            o = net(g)
        loss = loss_fn(o, y, b)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if it % 250 == 0 or it == iters:
            net.eval(); conf = np.zeros((NC, NC), np.int64); vl = 0
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                for g, y, b in vals:
                    o = net(g); vl += float(loss_fn(o, y, b))
                    p = o[:, :NC].argmax(1); m = y != IGN
                    conf += np.bincount((y[m] * NC + p[m]).cpu().numpy(), minlength=NC * NC).reshape(NC, NC)
            iou = {NAMES[k]: round(float(conf[k, k] / max(conf[k].sum() + conf[:, k].sum() - conf[k, k], 1)), 3)
                   for k in range(NC)}
            hist.append(dict(it=it, train_loss=round(float(loss), 4), val_loss=round(vl / len(vals), 4), val_iou=iou))
            log(hist[-1])
            torch.save(net.state_dict(), W / f"net{TAG}.pt")
            json.dump(hist, open(O / f"train_log{TAG}.json", "w"), indent=1)


def predict(run, tile=160, ov=32):
    net = UNet3D().to(dev); net.load_state_dict(torch.load(W / f"net{TAG}.pt", map_location=dev)); net.eval()
    G, Y, B = load_sample(run)
    sh = G.shape
    acc = np.zeros((NC + 1,) + sh, np.float16); wsum = np.zeros(sh, np.float16)
    w1 = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).clip(max=ov).astype(np.float32) / ov
    wt = torch.from_numpy(w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).to(dev)
    step = tile - ov
    starts = [sorted(set(list(range(0, max(n - tile, 0) + 1, step)) + [max(n - tile, 0)])) for n in sh]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for z in starts[0]:
            for y in starts[1]:
                for x in starts[2]:
                    sl = (slice(z, z + tile), slice(y, y + tile), slice(x, x + tile))
                    g = norm(G[sl]); s0 = g.shape
                    g = np.pad(g, [(0, tile - n) for n in s0], constant_values=1.0)
                    o = net(torch.from_numpy(g)[None, None].to(dev))[0].float()
                    pr = torch.cat([torch.softmax(o[:NC], 0), torch.sigmoid(o[NC:])], 0) * wt
                    pr = pr[:, :s0[0], :s0[1], :s0[2]].cpu().numpy()
                    acc[(slice(None),) + sl] += pr.astype(np.float16)
                    wsum[sl] += wt[:s0[0], :s0[1], :s0[2]].cpu().numpy().astype(np.float16)
    prob = acc / np.maximum(wsum, 1e-3)
    cls = prob[:NC].argmax(0).astype(np.uint8)
    bnd = (prob[NC].astype(np.float32) * 255).astype(np.uint8)
    np.savez_compressed(W / f"{run}_pred20{TAG}.npz", cls=cls, bnd=bnd)
    log(run, "predicted", sh)
    # agreement with the pseudo-labels, separately for training part and held-out part
    z1 = int(sh[0] * HOLD); met = {}
    for part, zs in (("train_part", slice(0, z1)), ("held_out", slice(z1, None))):
        y, p = Y[zs], cls[zs]; m = y != IGN
        conf = np.bincount((y[m].astype(np.int64) * NC + p[m]), minlength=NC * NC).reshape(NC, NC)
        met[part] = {NAMES[k]: round(float(conf[k, k] / max(conf[k].sum() + conf[:, k].sum() - conf[k, k], 1)), 3)
                     for k in range(NC)}
    json.dump(met, open(O / f"{run}_metrics{TAG}.json", "w"), indent=1)
    log(run, met)
    overlays(run, G, Y, cls, bnd, z1)


COL = {1: (0, 114, 178), 2: (230, 159, 0), 3: (240, 228, 66), 4: (204, 121, 167)}   # Okabe-Ito, cb-safe


def overlays(run, G, Y, cls, bnd, z1):
    """orthogonal planes: grey | current labels | 3D U-Net (contours per class, cell boundary in white)"""
    def panel(g2, lab2, b2=None):
        lo_, hi_ = np.percentile(g2, [1, 99.5])
        a = np.clip((g2.astype(np.float32) - lo_) / max(hi_ - lo_, 1) * 255, 0, 255).astype(np.uint8)
        rgb = np.stack([a] * 3, -1)
        if lab2 is not None:
            for k, c in COL.items():
                m = lab2 == k
                rgb[m & ~ndi.binary_erosion(m, iterations=1)] = c
        if b2 is not None:
            rgb[b2 > 128] = (255, 255, 255)
        return rgb
    Z, H, Wd = G.shape
    rows = []
    for zc in (int(Z * 0.4), int(Z * 0.9)):                 # one plane in the training part, one held out
        r = []
        for g2, y2, p2, b2 in ((G[zc], Y[zc], cls[zc], bnd[zc]),):
            r += [panel(g2, None), panel(g2, np.where(y2 == IGN, 0, y2)), panel(g2, p2, b2)]
        rows.append((f"axis-0 plane {zc} ({'held out' if zc >= z1 else 'training part'})", r))
    yc = H // 2
    rows.append((f"axis-1 plane {yc} (held out = right of axis-0 {z1})",
                 [panel(G[:, yc], None), panel(G[:, yc], np.where(Y[:, yc] == IGN, 0, Y[:, yc])),
                  panel(G[:, yc], cls[:, yc], bnd[:, yc])]))
    for k, (title, r) in enumerate(rows):
        ims = [Image.fromarray(p) for p in r]
        for im in ims:
            im.thumbnail((700, 700))
        sheet = Image.new("RGB", (sum(i.width for i in ims) + 8 * len(ims), ims[0].height + 22), (255, 255, 255))
        d = ImageDraw.Draw(sheet); d.text((4, 4), f"{run} {title}: grey | current labels | 3D U-Net", fill=(0, 0, 0))
        x = 0
        for im in ims:
            sheet.paste(im, (x, 22)); x += im.width + 8
        sheet.save(O / f"{run}_overlay{k}{TAG}.png", optimize=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 6000)
    else:
        predict(sys.argv[2])
