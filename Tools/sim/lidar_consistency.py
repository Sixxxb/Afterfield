#!/usr/bin/env python3
"""LiDAR consistency between keyframes of a prepared SPLATSIM dataset (prepare_dataset.py output).

For keyframe pairs (i, j) it reports
  * raw consistency: keyframe i's LiDAR points moved into keyframe j's camera with the ARKit poses and
    compared with j's LiDAR depth there (median depth difference, share within 1 / 2 cm);
  * LiDAR-to-LiDAR point-to-plane ICP (same solver as the app's frame-to-model ICP: Huber 1 cm, gate
    5 -> 3 -> 2 cm, degeneracy-aware steps): the pose correction the LiDAR data alone would ask for.

If the ARKit poses were worse than the LiDAR depth, ICP would find consistent corrections and the raw
differences would shrink after them. On the v3.2 scan the opposite holds: raw differences are 4-11 mm
median between consecutive keyframes and ICP asks for 0.3-1.2 deg rotations, while SIFT reprojection
(reprojection_check.py) shows the poses agree to ~0.2 deg, i.e. the depth maps disagree with each other
more than the poses do. Compare a capture with "使用平滑深度" (smoothedSceneDepth) off.

usage: lidar_consistency.py DATASET_DIR [--pairs consecutive|stride5|all] [--min-conf 1]
"""
import argparse
import numpy as np


def load(d, min_conf):
    lines = open(d + '/meta.txt').read().split('\n')
    W, H = map(int, lines[1].split())
    dw, dh = map(int, lines[2].split())
    fx, fy, cx, cy = map(float, lines[3].split())
    n = int(lines[4])
    ts, c2w = [], []
    for k in range(n):
        v = lines[5 + k].split()
        ts.append(float(v[1]))
        c2w.append(np.array(list(map(float, v[2:18]))).reshape(4, 4))   # OpenCV camera -> world
    sx, sy = dw / W, dh / H
    K = (fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5)
    depth = np.fromfile(d + '/depth.bin', dtype=np.float32).reshape(n, dh, dw)
    conf = np.fromfile(d + '/conf.bin', dtype=np.uint8).reshape(n, dh, dw)
    dep = np.where((conf >= min_conf) & (depth > 0.1) & (depth < 5.0), depth, 0.0)
    return K, ts, c2w, dep


def unproject(K, D):
    h, w = D.shape
    v, u = np.mgrid[0:h, 0:w]
    return np.stack([(u - K[2]) / K[0] * D, (v - K[3]) / K[1] * D, D], -1)


def project(K, q, w, h):
    z = q[:, 2]
    m = z > 0.05
    zs = np.where(m, z, 1)
    u = np.floor(K[0] * q[:, 0] / zs + K[2] + 0.5).astype(int)
    v = np.floor(K[1] * q[:, 1] / zs + K[3] + 0.5).astype(int)
    return u, v, m


def normals(K, D):
    P = unproject(K, D)
    ok = np.zeros(D.shape, bool)
    N = np.zeros_like(P)
    c, r, l, dn, up = D[1:-1, 1:-1], D[1:-1, 2:], D[1:-1, :-2], D[2:, 1:-1], D[:-2, 1:-1]
    good = (c > 0) & (r > 0) & (l > 0) & (dn > 0) & (up > 0) & (np.abs(r - l) < 0.06 * c) & (np.abs(dn - up) < 0.06 * c)
    nn = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1])
    ln = np.linalg.norm(nn, axis=-1, keepdims=True)
    good &= ln[..., 0] > 1e-12
    N[1:-1, 1:-1] = nn / np.maximum(ln, 1e-12)
    ok[1:-1, 1:-1] = good
    return P, N, ok


def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-15:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def raw_consistency(K, c2w, dep, i, j):
    h, w = dep[i].shape
    S = unproject(K, dep[i]).reshape(-1, 3)
    S = S[S[:, 2] > 0]
    T = np.linalg.inv(c2w[j]) @ c2w[i]
    q = S @ T[:3, :3].T + T[:3, 3]
    u, v, m = project(K, q, w, h)
    m &= (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v = np.where(m, u, 0), np.where(m, v, 0)
    dj = dep[j][v, u]
    m &= dj > 0
    e = (q[:, 2] - dj)[m]
    if len(e) == 0:
        return None
    return len(e), np.median(e), np.median(np.abs(e)), np.mean(np.abs(e) < 0.01), np.mean(np.abs(e) < 0.02)


def lidar_icp(K, c2w, dep, i, j, iters=8, rel=0.02):
    h, w = dep[j].shape
    S = unproject(K, dep[i])[::2, ::2].reshape(-1, 3)
    S = S[S[:, 2] > 0]
    Q, N, ok = normals(K, dep[j])
    T0 = np.linalg.inv(c2w[j]) @ c2w[i]
    R, t = T0[:3, :3].copy(), T0[:3, 3].copy()
    depth_med = max(0.3, np.median(S[:, 2]))

    def assoc(R, t, tau):
        q = S @ R.T + t
        u, v, m = project(K, q, w, h)
        m &= (u >= 1) & (v >= 1) & (u < w - 1) & (v < h - 1)
        u, v = np.where(m, u, 1), np.where(m, v, 1)
        m &= ok[v, u]
        Qi, Ni = Q[v, u], N[v, u]
        r = np.einsum('ij,ij->i', q - Qi, Ni)
        m &= (np.abs(r) < tau) & (np.abs(q[:, 2] - Qi[:, 2]) < 0.1 * Qi[:, 2])
        return q[m], Ni[m], r[m]

    _, _, r0 = assoc(R, t, 0.02)
    for it in range(iters):
        tau = 0.05 if it < 2 else (0.03 if it < 5 else 0.02)
        q, Ni, r = assoc(R, t, tau)
        if len(r) < 500:
            return None
        wgt = np.where(np.abs(r) < 0.01, 1.0, 0.01 / np.abs(r))
        J = np.hstack([np.cross(q, Ni), Ni])
        Hm = (J * wgt[:, None]).T @ J
        b = -(J * wgt[:, None]).T @ r
        s = np.array([1 / depth_med] * 3 + [1] * 3)
        ev, V = np.linalg.eigh(Hm * np.outer(s, s))
        x = np.zeros(6)
        for e in range(6):
            if ev[e] > rel * ev.max() and ev[e] > 0:
                x += V[:, e] * (V[:, e] @ (b * s)) / ev[e]
        d = x * s
        Rd = rodrigues(d[:3])
        R, t = Rd @ R, Rd @ t + d[3:]
    _, _, r1 = assoc(R, t, 0.02)
    Tn = np.eye(4)
    Tn[:3, :3], Tn[:3, 3] = R, t
    C = np.linalg.inv(T0) @ Tn                       # correction in keyframe i's camera frame
    ang = np.degrees(np.arccos(np.clip((np.trace(C[:3, :3]) - 1) / 2, -1, 1)))
    rms = lambda r: np.sqrt(np.mean(r ** 2)) * 1000 if len(r) else 0.0
    return len(r0), len(r1), rms(r0), rms(r1), np.linalg.norm(C[:3, 3]) * 1000, ang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('--pairs', default='consecutive', choices=['consecutive', 'stride5', 'all'])
    ap.add_argument('--min-conf', type=int, default=1)
    a = ap.parse_args()
    K, ts, c2w, dep = load(a.dataset, a.min_conf)
    n = len(ts)
    pairs = []
    if a.pairs in ('consecutive', 'all'):
        pairs += [(i, i - 1) for i in range(1, n)]
    if a.pairs in ('stride5', 'all'):
        pairs += [(i, i - 5) for i in range(5, n, 5)]
    meds, rots = [], []
    print('pair   dt(s) | raw @ARKit poses: pts  median dz  median|dz|  <1cm  <2cm | LiDAR ICP: inliers  rms mm      correction')
    for i, j in pairs:
        rc = raw_consistency(K, c2w, dep, i, j)
        ic = lidar_icp(K, c2w, dep, i, j)
        line = f'{i:3d}->{j:3d} {ts[i] - ts[j]:5.2f} |'
        if rc is None:
            line += '   (no overlap)                                   |'
        else:
            cnt, med, mad, f1, f2 = rc
            line += f' {cnt:6d} {med * 1000:+8.1f} mm {mad * 1000:7.1f} mm  {f1:4.2f}  {f2:4.2f} |'
            meds.append(mad * 1000)
        if ic is None:
            line += ' too few points'
        else:
            n0, n1, a0, a1, tm, ang = ic
            line += f' {n0:5d}->{n1:5d} {a0:4.1f}->{a1:4.1f}  {tm:5.1f} mm {ang:4.2f} deg'
            rots.append(ang)
        print(line)
    if meds:
        print(f'median over pairs: raw median|dz| {np.median(meds):.1f} mm; LiDAR-ICP rotation {np.median(rots):.2f} deg')


if __name__ == '__main__':
    main()
