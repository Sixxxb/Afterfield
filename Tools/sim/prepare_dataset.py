#!/usr/bin/env python3
"""Converts an RGB-D sequence into the simulator's packed format (see splatsim.cpp).

Supported inputs
  icl     Augmented ICL-NUIM (Open3D "RedwoodIndoorLivingRoom1/Office1"): NNNNN.jpg + NNNNN.png
          (16-bit mm) + <name>-traj.txt (Redwood log, camera->world, OpenCV axes); K = 525/319.5/239.5
  redwood Redwood / Stanford scenes (Open3D "LoungeRGBDImages", "BedroomRGBDImages"): color/*.png,
          depth/*.png (16-bit mm), *_trajectory.log; PrimeSense K = 525/319.5/239.5
  splatslam  A capture exported by the app (设置 → 离线精修 → 导出数据集): frames.json + images/ +
          depth/ (float32 LiDAR) + conf/ (uint8). Poses are ARKit transforms (converted to OpenCV).

LiDAR emulation for the RGB-D datasets (ARKit sceneDepth is 256x192, smooth, low confidence at
depth edges): the source depth is area-averaged into 256x192 cells, mixed foreground/background
cells keep their (wrong) average like ARKit's halos, confidence = 2 / 1 / 0 by the depth spread in
the cell neighbourhood, plus Gaussian noise of sigma = noise_abs + noise_rel * depth.

Output directory: meta.txt, color.bin (uint8 HxWx3 per frame), depth.bin (float32 metres),
conf.bin (uint8). Usage:
  prepare_dataset.py icl  <root> <out> --traj livingroom1-traj.txt --images ex --count 900
  prepare_dataset.py redwood <root> <out> --count 900
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def read_log(path):
    lines = [l for l in open(path).read().split('\n') if l.strip()]
    poses = []
    for i in range(0, len(lines) - 4, 5):
        poses.append(np.array([[float(x) for x in lines[i + k].split()] for k in range(1, 5)]))
    return poses


def lidar_from_depth(d, out_w, out_h, rng, noise_abs, noise_rel):
    """d: HxW metres (0 = invalid) -> (depth out_h x out_w float32, confidence uint8)."""
    from scipy import ndimage
    H, W = d.shape
    valid = (d > 0).astype(np.float64)
    # integral images for exact area averages over the (fractional-size) source blocks
    S = np.zeros((H + 1, W + 1)); S[1:, 1:] = np.cumsum(np.cumsum(d * valid, 0), 1)
    C = np.zeros((H + 1, W + 1)); C[1:, 1:] = np.cumsum(np.cumsum(valid, 0), 1)
    ys = np.floor(np.linspace(0, H, out_h + 1)).astype(int)
    xs = np.floor(np.linspace(0, W, out_w + 1)).astype(int)
    y0, y1 = ys[:-1, None], np.maximum(ys[1:, None], ys[:-1, None] + 1)
    x0, x1 = xs[None, :-1], np.maximum(xs[None, 1:], xs[None, :-1] + 1)
    sums = S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0]
    cnts = C[y1, x1] - C[y0, x1] - C[y1, x0] + C[y0, x0]
    area = (y1 - y0) * (x1 - x0)
    depth = np.where(cnts * 2 >= area, sums / np.maximum(cnts, 1), 0.0).astype(np.float32)
    # depth spread in a slightly larger neighbourhood (invalid pixels ignored)
    big = np.where(d > 0, d, -1e9); small = np.where(d > 0, d, 1e9)
    k = int(np.ceil(W / out_w)) + 2
    mx = ndimage.maximum_filter(big, size=k, mode='nearest')
    mn = ndimage.minimum_filter(small, size=k, mode='nearest')
    cy = np.clip(((ys[:-1] + ys[1:]) // 2), 0, H - 1)
    cx = np.clip(((xs[:-1] + xs[1:]) // 2), 0, W - 1)
    spread = (mx[np.ix_(cy, cx)] - mn[np.ix_(cy, cx)]) / np.maximum(depth, 1e-3)
    conf = np.where(depth > 0, np.where(spread < 0.03, 2, np.where(spread < 0.10, 1, 0)), 0).astype(np.uint8)
    noise = rng.standard_normal(depth.shape).astype(np.float32) * (noise_abs + noise_rel * depth)
    depth = np.where(depth > 0, np.maximum(depth + noise, 0.01), 0).astype(np.float32)
    return depth, conf


def write(out, frames, K, cw, ch, dw, dh):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'meta.txt'), 'w') as m, \
         open(os.path.join(out, 'color.bin'), 'wb') as fc, \
         open(os.path.join(out, 'depth.bin'), 'wb') as fd, \
         open(os.path.join(out, 'conf.bin'), 'wb') as ff:
        m.write('SPLATSIM 1\n%d %d\n%d %d\n%.6f %.6f %.6f %.6f\n%d\n' % (cw, ch, dw, dh, K[0], K[1], K[2], K[3], len(frames)))
        for (idx, ts, T, color, depth, conf) in frames:
            m.write('%d %.6f ' % (idx, ts) + ' '.join('%.9g' % x for x in T.reshape(-1)) + '\n')
            fc.write(np.ascontiguousarray(color, np.uint8).tobytes())
            fd.write(np.ascontiguousarray(depth, np.float32).tobytes())
            ff.write(np.ascontiguousarray(conf, np.uint8).tobytes())
    print('wrote %d frames to %s' % (len(frames), out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['icl', 'redwood', 'splatslam'])
    ap.add_argument('root')
    ap.add_argument('out')
    ap.add_argument('--traj', default='')
    ap.add_argument('--images', default='')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=900)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--lidar-w', type=int, default=256)
    ap.add_argument('--lidar-h', type=int, default=192)
    ap.add_argument('--noise-abs', type=float, default=0.003)
    ap.add_argument('--noise-rel', type=float, default=0.004)
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    frames = []

    if a.kind in ('icl', 'redwood'):
        if a.kind == 'icl':
            img_dir = os.path.join(a.root, a.images or '.')
            traj = os.path.join(a.root, a.traj or 'livingroom1-traj.txt')
            name_c = lambda i: os.path.join(img_dir, '%05d.jpg' % i)
            name_d = lambda i: os.path.join(img_dir, '%05d.png' % i)
        else:
            traj = os.path.join(a.root, a.traj) if a.traj else \
                [os.path.join(a.root, f) for f in os.listdir(a.root) if f.endswith('.log')][0]
            name_c = lambda i: os.path.join(a.root, 'color', '%06d.png' % (i + 1))
            name_d = lambda i: os.path.join(a.root, 'depth', '%06d.png' % (i + 1))
        poses = read_log(traj)
        K = (525.0, 525.0, 319.5, 239.5)
        last = min(len(poses), a.start + a.count * a.step)
        for i in range(a.start, last, a.step):
            if not (os.path.exists(name_c(i)) and os.path.exists(name_d(i))):
                continue
            color = np.asarray(Image.open(name_c(i)).convert('RGB'))
            d = np.asarray(Image.open(name_d(i)), dtype=np.float32) / 1000.0
            depth, conf = lidar_from_depth(d, a.lidar_w, a.lidar_h, rng, a.noise_abs, a.noise_rel)
            frames.append((i, i / a.fps, poses[i], color, depth, conf))
            if len(frames) % 100 == 0:
                print('  %d frames' % len(frames), flush=True)
        ch, cw = frames[0][3].shape[:2]
        write(a.out, frames, K, cw, ch, a.lidar_w, a.lidar_h)
    else:
        meta = json.load(open(os.path.join(a.root, 'frames.json')))
        K = meta['intrinsics']            # fx fy cx cy at the stored image resolution (OpenCV)
        dw, dh = meta['depthWidth'], meta['depthHeight']
        for f in meta['frames'][a.start:a.start + a.count * a.step:a.step]:
            color = np.asarray(Image.open(os.path.join(a.root, f['image'])).convert('RGB'))
            depth = np.fromfile(os.path.join(a.root, f['depth']), np.float32).reshape(dh, dw)
            conf = np.fromfile(os.path.join(a.root, f['confidence']), np.uint8).reshape(dh, dw)
            T = np.array(f['transform'], np.float64).reshape(4, 4) @ FLIP   # ARKit -> OpenCV camera
            frames.append((f['id'], f['timestamp'], T, color, depth, conf))
        ch, cw = frames[0][3].shape[:2]
        write(a.out, frames, K, cw, ch, dw, dh)
        # per-frame intrinsics (frames.json keeps only the first keyframe's; the COLMAP model has every image's,
        # pixel centres at +0.5): ARKit's fx changes with autofocus by up to ~1.5 %
        cams = os.path.join(a.root, 'sparse', '0', 'cameras.txt')
        imgs = os.path.join(a.root, 'sparse', '0', 'images.txt')
        sel = meta['frames'][a.start:a.start + a.count * a.step:a.step]
        if all('intrinsics' in f for f in sel):          # v5 exports: per frame in frames.json (OpenCV)
            with open(os.path.join(a.out, 'intrinsics.txt'), 'w') as fk:
                for f in sel:
                    fk.write('%.6f %.6f %.6f %.6f\n' % tuple(f['intrinsics']))
        elif os.path.exists(cams) and os.path.exists(imgs):
            cp = {}
            for l in open(cams):
                if l.startswith('#') or not l.strip(): continue
                t = l.split()
                cp[int(t[0])] = [float(x) for x in t[4:8]]
            byname = {}
            for l in open(imgs):
                t = l.split()
                if len(t) >= 10 and not l.startswith('#') and t[-1].endswith('.jpg'):
                    byname[t[-1]] = cp[int(t[8])]
            with open(os.path.join(a.out, 'intrinsics.txt'), 'w') as fk:
                for f in meta['frames'][a.start:a.start + a.count * a.step:a.step]:
                    fx, fy, cx, cy = byname.get(os.path.basename(f['image']), [K[0], K[1], K[2] + 0.5, K[3] + 0.5])
                    fk.write('%.6f %.6f %.6f %.6f\n' % (fx, fy, cx - 0.5, cy - 0.5))


if __name__ == '__main__':
    main()
