#!/usr/bin/env python3
"""Per-view diagnosis of a Tools/replay --dump folder (numpy + PIL only).

For every evaluated view: PSNR, sharpness of the source JPEG (variance of the Laplacian), camera angular /
linear speed from the poses, global colour bias (mean signed residual per channel: exposure / white balance),
edge concentration of the residual (mean |res| on the 20 % strongest-gradient pixels / on the 50 % weakest),
and the image shift that best aligns render and target (phase correlation, sub-pixel by parabola): a systematic
shift means a pose / intrinsics / timing error, not missing detail.

usage: python3 analyze_views.py <dump dir> <dataset dir>
"""
import json, math, os, sys
import numpy as np
from PIL import Image

dump, root = sys.argv[1], sys.argv[2]
views = json.load(open(os.path.join(dump, "views.json")))
meta = json.load(open(os.path.join(root, "frames.json")))
byid = {f["id"]: f for f in meta["frames"]}
ids_sorted = sorted(byid)


def lap_var(g):
    l = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(l.var())


def speed(fid):
    k = ids_sorted.index(fid)
    a, b = (k - 1, k + 1) if 0 < k < len(ids_sorted) - 1 else ((k, k + 1) if k == 0 else (k - 1, k))
    fa, fb = byid[ids_sorted[a]], byid[ids_sorted[b]]
    Ta = np.array(fa["transform"]).reshape(4, 4); Tb = np.array(fb["transform"]).reshape(4, 4)
    dt = max(1e-3, fb["timestamp"] - fa["timestamp"])
    R = Ta[:3, :3].T @ Tb[:3, :3]
    ang = math.degrees(math.acos(max(-1, min(1, (np.trace(R) - 1) / 2))))
    return ang / dt, np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]) / dt


def shift(a, b):
    A = np.fft.fft2(a - a.mean()); B = np.fft.fft2(b - b.mean())
    R = A * np.conj(B); R /= np.maximum(np.abs(R), 1e-9)
    c = np.real(np.fft.ifft2(R))
    y, x = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape

    def sub(c0, cm, cp):
        d = cm - 2 * c0 + cp
        return 0.0 if abs(d) < 1e-12 else 0.5 * (cm - cp) / d
    dy = sub(c[y, x], c[(y - 1) % h, x], c[(y + 1) % h, x])
    dx = sub(c[y, x], c[y, (x - 1) % w], c[y, (x + 1) % w])
    y = y if y < h // 2 else y - h
    x = x if x < w // 2 else x - w
    return x + dx, y + dy, float(c.max())


rows = []
for v in views:
    W, H = v["width"], v["height"]
    r = np.fromfile(os.path.join(dump, f"kf{v['id']}_render.f32"), dtype=np.float32).reshape(H, W, 3)
    t = np.fromfile(os.path.join(dump, f"kf{v['id']}_target.u8"), dtype=np.uint8).reshape(H, W, 4)[..., :3] / 255.0
    res = r - t
    gy = 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]
    gr = 0.299 * r[..., 0] + 0.587 * r[..., 1] + 0.114 * r[..., 2]
    gm = np.zeros_like(gy)
    gm[1:-1, 1:-1] = np.abs(gy[1:-1, 2:] - gy[1:-1, :-2]) + np.abs(gy[2:, 1:-1] - gy[:-2, 1:-1])
    ab = np.abs(res).mean(-1)
    hi = ab[gm >= np.quantile(gm, 0.8)].mean(); lo = ab[gm <= np.quantile(gm, 0.5)].mean()
    sx, sy, peak = shift(gr, gy)
    jpg = np.asarray(Image.open(os.path.join(root, v["image"])).convert("L"), dtype=np.float32) / 255.0
    ws, vs = speed(v["id"])
    rows.append(dict(id=v["id"], set=v["set"], psnr=v["psnr"], sharp=lap_var(jpg) * 1e4, angv=ws, linv=vs,
                     bias=res.reshape(-1, 3).mean(0), edge=hi / max(lo, 1e-6), sx=sx, sy=sy, peak=peak,
                     resid=float(ab.mean())))

rows.sort(key=lambda x: x["id"])
print(f"{'id':>4} {'set':>5} {'PSNR':>6} {'sharp':>6} {'deg/s':>6} {'m/s':>5} {'edge':>5} {'shift px':>12} "
      f"{'bias R G B':>18}")
for x in rows:
    b = x["bias"]
    print(f"{x['id']:4d} {x['set']:>5} {x['psnr']:6.2f} {x['sharp']:6.2f} {x['angv']:6.1f} {x['linv']:5.2f} "
          f"{x['edge']:5.2f} {x['sx']:+5.2f},{x['sy']:+5.2f}  {b[0]:+.3f} {b[1]:+.3f} {b[2]:+.3f}")


def corr(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.corrcoef(a, b)[0, 1])


ps = [x["psnr"] for x in rows]
print()
print(f"views {len(rows)}: PSNR median {np.median(ps):.2f}, min {min(ps):.2f}, max {max(ps):.2f}")
print(f"corr(PSNR, sharpness) {corr(ps, [x['sharp'] for x in rows]):+.2f}   "
      f"corr(PSNR, angular speed) {corr(ps, [x['angv'] for x in rows]):+.2f}   "
      f"corr(PSNR, linear speed) {corr(ps, [x['linv'] for x in rows]):+.2f}   "
      f"corr(PSNR, keyframe index) {corr(ps, [x['id'] for x in rows]):+.2f}")
sh = np.array([math.hypot(x["sx"], x["sy"]) for x in rows])
print(f"render->target shift |px|: median {np.median(sh):.2f}, p90 {np.percentile(sh, 90):.2f} "
      f"(training px; 384 wide)   corr(PSNR, |shift|) {corr(ps, sh):+.2f}")
print(f"residual edge concentration (strong-gradient / flat): median {np.median([x['edge'] for x in rows]):.2f}")
B = np.array([x["bias"] for x in rows])
print(f"colour bias per view (render - photo): median |R,G,B| {np.median(np.abs(B), 0).round(3)}, "
      f"spread (std) {B.std(0).round(3)}")
