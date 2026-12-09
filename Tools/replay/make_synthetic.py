#!/usr/bin/env python3
"""(--holes: low-confidence ceiling in 2 of 3 frames + 15 % random dropouts)
Writes a synthetic dataset in the app's export format (frames.json, images/, depth/, conf/) for testing
Tools/replay without a phone: a 4 x 3 x 5 m textured box room, camera walking a loop and looking around.

    python3 make_synthetic.py out_dir [--frames 120]
"""
import json, math, os, sys
import numpy as np
from PIL import Image

out = sys.argv[1]
n = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 120
W, H = 960, 720            # app datasetScale 0.5 of 1920x1440
DW, DH = 256, 192          # LiDAR
fx = fy = 0.78 * W * 1.0   # ~64 deg horizontal FOV
cx, cy = W / 2 - 0.5, H / 2 - 0.5
for d in ("images", "depth", "conf"):
    os.makedirs(os.path.join(out, d), exist_ok=True)

# room: x in [-2, 2], y (up) in [0, 3], z in [-2.5, 2.5]; ARKit world: y up
planes = [  # (axis, value, normal sign) -- normal points into the room
    (0, -2.0, +1), (0, 2.0, -1), (1, 0.0, +1), (1, 3.0, -1), (2, -2.5, +1), (2, 2.5, -1)]

def texture(p, k):
    """Procedural albedo: per-wall base colour, checker + stripes + smooth noise so there is detail at all scales."""
    base = np.array([[0.8, 0.3, 0.3], [0.3, 0.7, 0.3], [0.6, 0.55, 0.5], [0.9, 0.9, 0.85], [0.3, 0.4, 0.8], [0.8, 0.7, 0.3]])[k]
    a, b = [i for i in range(3) if i != planes[k][0]]
    u, v = p[..., a], p[..., b]
    chk = ((np.floor(u * 4) + np.floor(v * 4)) % 2)[..., None] * 0.25
    fine = (0.5 + 0.5 * np.sin(u * 60) * np.sin(v * 45))[..., None] * 0.15
    smooth = (0.5 + 0.5 * np.sin(u * 2.3 + 1.7 * v))[..., None] * 0.2
    return np.clip(base * (0.6 + smooth) + chk - fine, 0, 1)

def render(T, w, h, K):
    fx_, fy_, cx_, cy_ = K
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    # OpenCV camera ray (x right, y down, z forward) -> ARKit camera (x right, y up, z back)
    d_cam = np.stack([(xs - cx_) / fx_, -(ys - cy_) / fy_, -np.ones_like(xs, dtype=float)], -1)
    R, t = T[:3, :3], T[:3, 3]
    d = d_cam @ R.T
    best = np.full((h, w), np.inf); col = np.zeros((h, w, 3)); ncos = np.zeros((h, w))
    for k, (ax, val, sgn) in enumerate(planes):
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (val - t[ax]) / d[..., ax]
        ok = (s > 0) & (s < best)
        p = t + d * s[..., None]
        for i in range(3):
            if i != ax:
                lo, hi = [(-2, 2), (0, 3), (-2.5, 2.5)][i]
                ok &= (p[..., i] >= lo - 1e-6) & (p[..., i] <= hi + 1e-6)
        best = np.where(ok, s, best)
        c = texture(p, k)
        col = np.where(ok[..., None], c, col)
        ncos = np.where(ok, np.abs(d[..., ax]) / np.linalg.norm(d, axis=-1), ncos)
    depth = best  # ray parameter with |d_cam.z| = 1 -> z depth
    return col, depth, ncos

frames = []
rng = np.random.default_rng(1)
for i in range(n):
    a = 2 * math.pi * i / n
    pos = np.array([0.9 * math.cos(a), 1.4 + 0.1 * math.sin(3 * a), 1.2 * math.sin(a)])
    yaw = a + math.pi + 0.6 * math.sin(2 * a)          # look roughly across the room
    pitch = 0.25 * math.sin(1.5 * a)
    cyw, syw, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cyw, 0, syw], [0, 1, 0], [-syw, 0, cyw]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    T = np.eye(4); T[:3, :3] = Ry @ Rx; T[:3, 3] = pos
    col, _, _ = render(T, W, H, (fx, fy, cx, cy))
    s = DW / W
    _, dep, nc = render(T, DW, DH, (fx * s, fy * s, (cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5))
    dep = dep + rng.normal(0, 1, dep.shape) * (0.003 + 0.004 * dep)
    conf = np.where(nc > 0.3, 2, 1).astype(np.uint8)
    if "--holes" in sys.argv:
        # like a dim / far ceiling: low confidence on the ceiling in 2 of 3 frames, plus random dropouts everywhere
        R, t = T[:3, :3], T[:3, 3]
        xs, ys = np.meshgrid(np.arange(DW), np.arange(DH))
        dw = np.stack([(xs - (cx + 0.5) * s + 0.5) / (fx * s), -(ys - (cy + 0.5) * s + 0.5) / (fy * s), -np.ones_like(xs, dtype=float)], -1) @ R.T
        ceiling = (t[1] + dw[..., 1] * dep) > 2.95
        if i % 3 != 0:
            conf[ceiling] = 0
        conf[rng.random(conf.shape) < 0.15] = 0
    stem = f"kf_{i:05d}"
    Image.fromarray((col * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, "images", stem + ".jpg"), quality=92)
    dep.astype(np.float32).tofile(os.path.join(out, "depth", stem + ".f32"))
    conf.tofile(os.path.join(out, "conf", stem + ".u8"))
    frames.append({"id": i, "timestamp": i * 0.3, "image": f"images/{stem}.jpg", "depth": f"depth/{stem}.f32",
                   "confidence": f"conf/{stem}.u8", "transform": T.flatten().tolist(), "intrinsics": [fx, fy, cx, cy]})
json.dump({"format": "SplatSLAM capture 1", "intrinsics": [fx, fy, cx, cy], "width": W, "height": H,
           "depthWidth": DW, "depthHeight": DH, "frames": frames}, open(os.path.join(out, "frames.json"), "w"))
print(f"wrote {n} frames to {out}")
