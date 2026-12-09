#!/usr/bin/env python3
"""v9 Phase 3 experiment: offline LiDAR pose graph for an app dataset export.

Edges: ARKit relative poses between consecutive keyframes (odometry, weak), plus point-to-plane LiDAR ICP between
every keyframe pair that overlaps (consecutive and revisits, picked by ARKit pose proximity). The graph is solved
with all keyframes free except the first, and the corrected ARKit transforms are written to a new dataset folder
(frames.json rewritten; images/, depth/, conf/ symlinked) so Tools/replay can compare training on ARKit poses vs
corrected poses.

usage: python3 lidar_posegraph.py <export dir> <out dir> [--max-dist 1.5] [--max-angle 50]
"""
import argparse, json, math, os, sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_consistency import load, unproject, normals, project   # noqa: E402


def icp(fi, fj, K, w, h, iters=15):
    """Relative pose camera i -> camera j (OpenCV) refined by point-to-plane ICP; None when unreliable."""
    _, Ti, di, ci = fi
    _, Tj, dj, cj = fj
    pi, _ = unproject(di, ci, K)
    if len(pi) < 2000:
        return None
    pi = pi[:: max(1, len(pi) // 8000)]
    Tji = np.linalg.inv(Tj) @ Ti
    nj, Pj = normals(dj, K)
    validj = (cj >= 2) & (dj > 0.2) & (dj < 3.0)
    R = Tji[:3, :3].copy(); t = Tji[:3, 3].copy()
    H = None
    for it in range(iters):
        q = pi @ R.T + t
        u, v, ok = project(q, K, w, h)
        ok &= validj[v.clip(0, h - 1), u.clip(0, w - 1)]
        if ok.sum() < 800:
            return None
        qs = q[ok]; tgt = Pj[v[ok], u[ok]]; n = nj[v[ok], u[ok]]
        r = np.einsum("ij,ij->i", qs - tgt, n)
        dz = qs[:, 2] - dj[v[ok], u[ok]]
        gate = 0.08 if it < 4 else (0.04 if it < 8 else 0.02)
        inl = np.abs(dz) < gate
        if inl.sum() < 800:
            return None
        A = np.concatenate([np.cross(qs[inl], n[inl]), n[inl]], 1)
        b = -r[inl]
        wgt = 1.0 / np.maximum(1.0, np.abs(b) / 0.01)
        Aw = A * wgt[:, None]
        H = Aw.T @ Aw
        x = np.linalg.lstsq(Aw, b * wgt, rcond=None)[0]
        dR = Rotation.from_rotvec(x[:3]).as_matrix()
        R = dR @ R; t = dR @ t + x[3:]
    # degeneracy: the weakest direction of the normal equations must still be constrained
    ev = np.linalg.eigvalsh(H)
    if ev[0] < 1e-3 * ev[-1]:
        return None
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T, float(inl.sum()), np.median(np.abs(dz[inl]))


def to_vec(T):
    return np.concatenate([Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def to_mat(x):
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix(); T[:3, 3] = x[3:]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--max-dist", type=float, default=1.5)
    ap.add_argument("--max-angle", type=float, default=50)
    ap.add_argument("--odo-weight", type=float, default=0.2, help="ARKit odometry edge weight relative to ICP")
    a = ap.parse_args()
    frames, K, w, h, _ = load(a.root)
    n = len(frames)
    Ts = [f[1] for f in frames]                         # OpenCV camera -> world (ARKit)
    edges = []                                          # (i, j, T_ji measured, weight)
    for i in range(n - 1):
        edges.append((i, i + 1, np.linalg.inv(Ts[i + 1]) @ Ts[i], a.odo_weight))
    icp_ok = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(Ts[i][:3, 3] - Ts[j][:3, 3])
            ang = math.degrees(math.acos(np.clip(np.dot(Ts[i][:3, 2], Ts[j][:3, 2]), -1, 1)))
            if d > a.max_dist or ang > a.max_angle:
                continue
            r = icp(frames[i], frames[j], K, w, h)
            if r is None:
                continue
            T, ninl, res = r
            edges.append((i, j, T, 1.0))
            icp_ok += 1
    print(f"{n} keyframes, {icp_ok} ICP edges, {n - 1} odometry edges")

    x0 = np.concatenate([to_vec(T) for T in Ts[1:]])
    T0 = Ts[0]

    def pose(x, k):
        return T0 if k == 0 else to_mat(x[6 * (k - 1): 6 * k])

    def residuals(x):
        out = []
        for i, j, Tm, wgt in edges:
            Ti, Tj = pose(x, i), pose(x, j)
            E = np.linalg.inv(Tm) @ (np.linalg.inv(Tj) @ Ti)
            rv = Rotation.from_matrix(E[:3, :3]).as_rotvec()
            out.append(math.sqrt(wgt) * np.concatenate([rv * 1.0, E[:3, 3] / 0.02 * 0.0349]))   # 2 cm ~ 2 deg
        return np.concatenate(out)

    r0 = residuals(x0)
    sol = least_squares(residuals, x0, loss="huber", f_scale=0.02, max_nfev=200)
    print(f"cost {0.5 * np.sum(r0 ** 2):.4f} -> {sol.cost:.4f}")
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    meta = json.load(open(os.path.join(a.root, "frames.json")))
    moves = []
    for k, f in enumerate(meta["frames"]):
        Tc = pose(sol.x, k)
        moves.append(np.linalg.norm(Tc[:3, 3] - Ts[k][:3, 3]))
        Ta = Tc @ flip                                  # back to ARKit camera convention
        f["transform"] = Ta.flatten().tolist()
    print(f"camera moved: median {np.median(moves) * 1000:.1f} mm, max {np.max(moves) * 1000:.1f} mm")
    os.makedirs(a.out, exist_ok=True)
    for sub in ("images", "depth", "conf"):
        dst = os.path.join(a.out, sub)
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(os.path.join(a.root, sub)), dst)
    json.dump(meta, open(os.path.join(a.out, "frames.json"), "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
