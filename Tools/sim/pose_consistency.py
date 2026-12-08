#!/usr/bin/env python3
"""How consistent are ARKit's keyframe poses?  (input: a SplatSLAM dataset export)

For keyframe pairs that see the same surfaces, the high-confidence LiDAR depth of frame i is moved into
frame j with the two ARKit poses and compared with frame j's own depth:

  * residual  — median |depth difference| along j's rays (LiDAR noise + pose error)
  * ICP       — a point-to-plane ICP then estimates the rigid correction that best aligns i to j;
                its size is the pose inconsistency that photometric training would see as blur.

The correction is also expressed in training pixels (at 0.6 m) for 384 / 768 px wide training images.

usage: python3 pose_consistency.py <unzipped export dir> [--min-gap 15] [--pairs 40]
"""
import argparse
import json
import math
import os
import sys

import numpy as np


def load(root):
    meta = json.load(open(os.path.join(root, "frames.json")))
    fx, fy, cx, cy = meta["intrinsics"]              # OpenCV, at the stored JPEG resolution
    dw, dh = meta["depthWidth"], meta["depthHeight"]
    s = dw / meta["width"]
    K = np.array([fx * s, fy * s, (cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5])
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    frames = []
    for f in meta["frames"]:
        T = np.array(f["transform"], dtype=np.float64).reshape(4, 4) @ flip      # ARKit -> OpenCV camera
        d = np.fromfile(os.path.join(root, f["depth"]), dtype=np.float32).reshape(dh, dw)
        c = np.fromfile(os.path.join(root, f["confidence"]), dtype=np.uint8).reshape(dh, dw)
        frames.append((f["id"], T, d, c))
    return frames, K, dw, dh, meta["width"]


def unproject(d, c, K, minconf=2, zmin=0.2, zmax=3.0):
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    m = (c >= minconf) & (d > zmin) & (d < zmax)
    z = d[m]
    x = (u[m] - K[2]) / K[0] * z
    y = (v[m] - K[3]) / K[1] * z
    return np.stack([x, y, z], 1), m


def normals(d, K):
    """Per-pixel normals from the depth map (central differences of unprojected points)."""
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    P = np.stack([(u - K[2]) / K[0] * d, (v - K[3]) / K[1] * d, d], -1)
    dx = np.zeros_like(P); dy = np.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1, :] = P[2:, :] - P[:-2, :]
    n = np.cross(dx, dy)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(ln, 1e-9), P


def project(p, K, w, h):
    z = p[:, 2]
    u = np.round(K[0] * p[:, 0] / np.maximum(z, 1e-6) + K[2]).astype(np.int64)
    v = np.round(K[1] * p[:, 1] / np.maximum(z, 1e-6) + K[3]).astype(np.int64)
    ok = (z > 0.05) & (u >= 1) & (v >= 1) & (u < w - 1) & (v < h - 1)
    return u, v, ok


def pair_stats(fi, fj, K, w, h, icp_iters=12):
    _, Ti, di, ci = fi
    _, Tj, dj, cj = fj
    pi, _ = unproject(di, ci, K)
    if len(pi) < 2000:
        return None
    Tji = np.linalg.inv(Tj) @ Ti                       # camera i -> camera j
    nj, Pj = normals(dj, K)
    validj = (cj >= 2) & (dj > 0.2) & (dj < 3.0)
    R = Tji[:3, :3].copy(); t = Tji[:3, 3].copy()
    R0, t0 = R.copy(), t.copy()
    first = None
    for it in range(icp_iters + 1):
        q = pi @ R.T + t
        u, v, ok = project(q, K, w, h)
        ok &= validj[v.clip(0, h - 1), u.clip(0, w - 1)]
        if ok.sum() < 1000:
            return None
        qs = q[ok]; tgt = Pj[v[ok], u[ok]]; n = nj[v[ok], u[ok]]
        r = np.einsum("ij,ij->i", qs - tgt, n)         # point-to-plane residual (m)
        dz = qs[:, 2] - dj[v[ok], u[ok]]               # along-ray depth difference
        inl = np.abs(dz) < 0.06                        # occlusions / moving people / edges out
        overlap = inl.sum() / len(pi)
        if first is None:
            first = (float(np.median(np.abs(dz[inl]))) if inl.any() else float("nan"), overlap)
        if it == icp_iters or inl.sum() < 1000:
            break
        # Gauss-Newton step on [w, t] (small-angle rotation), Huber-weighted
        A = np.concatenate([np.cross(qs[inl], n[inl]), n[inl]], 1)
        b = -r[inl]
        wgt = 1.0 / np.maximum(1.0, np.abs(b) / 0.01)
        x = np.linalg.lstsq(A * wgt[:, None], b * wgt, rcond=None)[0]
        wv, dt = x[:3], x[3:]
        th = np.linalg.norm(wv)
        if th > 1e-12:
            k = wv / th
            Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            dR = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx
        else:
            dR = np.eye(3)
        R = dR @ R; t = dR @ t + dt
    final = float(np.median(np.abs(dz[inl]))) if inl.any() else float("nan")
    # size of the correction, measured as the motion of the overlapping points (robust to lever arm)
    q0 = pi @ R0.T + t0; q1 = pi @ R.T + t
    move = np.linalg.norm(q1 - q0, axis=1)
    dRc = R @ R0.T
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dRc) - 1) / 2))))
    return dict(res0=first[0], res1=final, overlap=first[1], move=float(np.median(move)), ang=ang,
                depth=float(np.median(pi[:, 2])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--min-gap", type=int, default=15, help="keyframe index gap for 'revisit' pairs")
    ap.add_argument("--pairs", type=int, default=40, help="max revisit pairs to test")
    a = ap.parse_args()
    frames, K, w, h, imgW = load(a.root)
    n = len(frames)
    print(f"{n} keyframes, depth {w}x{h}")

    def summarize(name, rows):
        if not rows:
            print(f"{name}: no usable pairs"); return
        arr = lambda k: np.array([r[k] for r in rows])
        mv = arr("move") * 1000; z = arr("depth")
        print(f"{name}: {len(rows)} pairs | overlap {np.median(arr('overlap'))*100:.0f}% | depth residual before ICP "
              f"{np.median(arr('res0'))*1000:.1f} mm -> after {np.median(arr('res1'))*1000:.1f} mm | "
              f"ICP correction: median {np.median(mv):.1f} mm (p90 {np.percentile(mv, 90):.1f} mm), "
              f"rotation {np.median(arr('ang')):.2f} deg | scene depth {np.median(z):.2f} m")
        return np.median(mv), np.percentile(mv, 90)

    cons = []
    for i in range(n - 1):
        r = pair_stats(frames[i], frames[i + 1], K, w, h)
        if r and r["overlap"] > 0.3:
            cons.append(r)
    far = []
    cand = [(i, j) for i in range(n) for j in range(i + a.min_gap, n)]
    rng = np.random.default_rng(0)
    rng.shuffle(cand)
    for i, j in cand:
        if len(far) >= a.pairs:
            break
        r = pair_stats(frames[i], frames[j], K, w, h)
        if r and r["overlap"] > 0.3:
            far.append(r)
    m1 = summarize("consecutive keyframes", cons)
    m2 = summarize(f"revisits (>= {a.min_gap} keyframes apart)", far)
    meta = json.load(open(os.path.join(a.root, "frames.json")))
    fx_img = meta["intrinsics"][0] / meta["width"]  # focal length in image widths
    if fx_img and m2:
        for W in (384, 512, 768):
            print(f"  revisit correction at 0.6 m in a {W}-px-wide training image: "
                  f"median {m2[0] / 1000 / 0.6 * fx_img * W:.1f} px, p90 {m2[1] / 1000 / 0.6 * fx_img * W:.1f} px")


if __name__ == "__main__":
    sys.exit(main())
