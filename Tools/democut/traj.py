import json, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = sys.argv[1]; out = sys.argv[2]
meta = json.load(open(D + '/frames.json'))
fr = meta['frames']
T = np.array([np.array(f['transform']).reshape(4, 4) for f in fr])
A = np.array([np.array(f['arkitTransform']).reshape(4, 4) for f in fr])
# PLY
with open(D + '/map.ply', 'rb') as fh:
    hdr = b''
    while not hdr.endswith(b'end_header\n'): hdr += fh.read(1)
    n = int([l for l in hdr.decode().split('\n') if l.startswith('element vertex')][0].split()[-1])
    v = np.frombuffer(fh.read(n * 17 * 4), dtype='<f4').reshape(n, 17)
xyz = v[:, :3]; rgb = np.clip(0.5 + 0.28209479 * v[:, 6:9], 0, 1); op = 1 / (1 + np.exp(-v[:, 9]))
keep = op > 0.3
xyz, rgb = xyz[keep], rgb[keep]
# drop points far above camera height (ceiling) for top-down clarity
pc = T[:, :3, 3]; pa = A[:, :3, 3]
diff = np.linalg.norm(pc - pa, axis=1)
rot = [np.degrees(np.arccos(np.clip((np.trace(T[i, :3, :3].T @ A[i, :3, :3]) - 1) / 2, -1, 1))) for i in range(len(fr))]
path = np.sum(np.linalg.norm(np.diff(pa, axis=0), axis=1))
dur = fr[-1]['timestamp'] - fr[0]['timestamp']
print(f'keyframes {len(fr)} duration {dur:.1f}s path {path:.2f} m  gaussians {n} (opacity>0.3: {keep.sum()})')
print(f'refined-vs-ARKit position diff: median {np.median(diff)*1000:.1f} mm max {diff.max()*1000:.1f} mm; rot median {np.median(rot):.2f} max {max(rot):.2f} deg')
print(f'start-end distance (raw ARKit): {np.linalg.norm(pa[0]-pa[-1]):.3f} m')
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(14, 6.5), dpi=160)
s = np.random.default_rng(0).choice(len(xyz), min(len(xyz), 120000), replace=False)
ax.scatter(xyz[s, 0], xyz[s, 2], c=rgb[s], s=0.6, linewidths=0, alpha=0.9)
ax.plot(pa[:, 0], pa[:, 2], '-', color='#ff9f43', lw=1.6, label='ARKit raw pose')
ax.plot(pc[:, 0], pc[:, 2], '-', color='#7ee0ff', lw=1.6, label='Afterfield refined pose')
for i in range(0, len(fr), 3):   # frustum arrows: camera looks along -Z
    fwd = -T[i, :3, 2]; ax.arrow(pc[i, 0], pc[i, 2], 0.12 * fwd[0], 0.12 * fwd[2], color='#7ee0ff', width=0.004, head_width=0.03, alpha=0.8)
ax.scatter([pc[0, 0]], [pc[0, 2]], c='#00ff9c', s=50, zorder=5, label='start'); ax.scatter([pc[-1, 0]], [pc[-1, 2]], c='#ff4d6d', s=50, zorder=5, label='end')
ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
ax.set_title(f'Top-down: {keep.sum()//1000}k Gaussians + {len(fr)} keyframe poses ({dur:.0f} s scan)', fontsize=12)
ax.legend(loc='upper right', fontsize=9); ax.grid(alpha=0.15)
cx, cz = np.percentile(xyz[:, 0], [2, 98]), np.percentile(xyz[:, 2], [2, 98])
ax.set_xlim(cx[0] - .3, cx[1] + .3); ax.set_ylim(cz[0] - .3, cz[1] + .3)
fig.tight_layout(); fig.savefig(out, facecolor='#0c0c0e')
