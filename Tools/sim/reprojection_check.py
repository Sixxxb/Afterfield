#!/usr/bin/env python3
"""Image-space pose consistency of an app export (pip install opencv-python numpy).

SIFT matches between two keyframes (verified with a fundamental-matrix RANSAC, i.e. independent of ARKit)
are compared with where ARKit's poses + LiDAR depth say the point should land. The median distance is the
misalignment that multi-view training turns into blur; it is reported for consecutive keyframes and for
revisits (>= 15 keyframes apart), in pixels of the stored JPEG and of 384/512/768-px training images.

usage: python3 reprojection_check.py <unzipped export dir>
"""
import json, os, sys, math
import numpy as np
import cv2

root = sys.argv[1]
meta = json.load(open(os.path.join(root, "frames.json")))
fx, fy, cx, cy = meta["intrinsics"]; W, H = meta["width"], meta["height"]
dw, dh = meta["depthWidth"], meta["depthHeight"]
flip = np.diag([1.0, -1.0, -1.0, 1.0])
F = []
for f in meta["frames"]:
    T = np.array(f["transform"], dtype=np.float64).reshape(4, 4) @ flip
    img = cv2.imread(os.path.join(root, f["image"]), cv2.IMREAD_GRAYSCALE)
    d = np.fromfile(os.path.join(root, f["depth"]), dtype=np.float32).reshape(dh, dw)
    c = np.fromfile(os.path.join(root, f["confidence"]), dtype=np.uint8).reshape(dh, dw)
    F.append((T, img, d, c))
sift = cv2.SIFT_create(nfeatures=3000)
feats = [sift.detectAndCompute(t[1], None) for t in F]
bf = cv2.BFMatcher(cv2.NORM_L2)
s = dw / W

def depth_at(d, c, u, v):
    du = (u + 0.5) * s - 0.5; dv = (v + 0.5) * s - 0.5
    iu, iv = int(round(du)), int(round(dv))
    if iu < 1 or iv < 1 or iu >= dw - 1 or iv >= dh - 1: return 0.0
    patch = d[iv-1:iv+2, iu-1:iu+2]; cp = c[iv-1:iv+2, iu-1:iu+2]
    if cp.min() < 2 or patch.min() <= 0.1: return 0.0
    if patch.max() - patch.min() > 0.03 * patch.min(): return 0.0      # depth edge
    return float(d[iv, iu])

def pair(i, j):
    (Ti, _, di, ci), (Tj, _, _, _) = F[i], F[j]
    ki, de_i = feats[i]; kj, de_j = feats[j]
    if de_i is None or de_j is None: return None
    m = bf.knnMatch(de_i, de_j, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.7 * b.distance]
    if len(good) < 30: return None
    pi = np.array([ki[g.queryIdx].pt for g in good]); pj = np.array([kj[g.trainIdx].pt for g in good])
    # geometric verification independent of ARKit: fundamental matrix RANSAC
    Fm, inl = cv2.findFundamentalMat(pi, pj, cv2.FM_RANSAC, 1.5, 0.999)
    if Fm is None: return None
    inl = inl.ravel().astype(bool)
    pi, pj = pi[inl], pj[inl]
    Tji = np.linalg.inv(Tj) @ Ti
    err = []; vec = []
    for (u, v), (uj, vj) in zip(pi, pj):
        z = depth_at(di, ci, u, v)
        if z <= 0: continue
        p = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z, 1.0])
        q = Tji @ p
        if q[2] <= 0.05: continue
        up, vp = fx * q[0] / q[2] + cx, fy * q[1] / q[2] + cy
        e = np.array([up - uj, vp - vj]); err.append(np.linalg.norm(e)); vec.append(e)
    if len(err) < 20: return None
    err = np.array(err); vec = np.array(vec)
    keep = err < 60
    if keep.sum() < 20: return None
    base = np.linalg.norm(Tji[:3, 3])
    return float(np.median(err[keep])), np.linalg.norm(np.median(vec[keep], 0)), int(keep.sum()), base

n = len(F)
cons = [r for r in (pair(i, i + 1) for i in range(n - 1)) if r]
rng = np.random.default_rng(1)
cand = [(i, j) for i in range(n) for j in range(i + 15, n)]
rng.shuffle(cand)
rev = []
for i, j in cand:
    if len(rev) >= 40: break
    r = pair(i, j)
    if r: rev.append(r)
def show(name, R):
    a = np.array([r[0] for r in R]); b = np.array([r[1] for r in R]); bl = np.array([r[3] for r in R])
    print(f"{name}: {len(R)} pairs, matches/pair {np.median([r[2] for r in R]):.0f}, baseline {np.median(bl)*100:.0f} cm | "
          f"reprojection error @{W}px: median {np.median(a):.2f} px (p90 of pair medians {np.percentile(a,90):.2f}) | "
          f"systematic part {np.median(b):.2f} px")
    for tw in (384, 512, 768):
        print(f"   -> in a {tw}-px training image: {np.median(a)*tw/W:.2f} px (p90 {np.percentile(a,90)*tw/W:.2f})")
show("consecutive", cons)
show("revisits >= 15 KF apart", rev)
