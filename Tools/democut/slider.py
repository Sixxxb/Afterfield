"""Wipe-slider comparison: left of the divider = iPhone camera keyframe, right = Afterfield 3DGS render, same pose."""
import re, sys, glob, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
dump, evalf, out = sys.argv[1:4]
KPS = float(sys.argv[4]) if len(sys.argv) > 4 else 2.5     # keyframes per second
FPS = 30; PERIOD = 4.0
ps = {}
for l in open(evalf):
    m = re.search(r"train mapped\s+frame\s+(\d+).*@960 PSNR ([\d.]+)", l)
    if m: ps[int(m.group(1))] = float(m.group(2))
files = sorted(glob.glob(dump + '/mapped_kf*.ppm'), key=lambda f: int(re.search(r'kf(\d+)', f).group(1)))
pairs = []
for f in files:
    im = Image.open(f).convert('RGB'); w, h = im.size; h //= 2
    ren = np.asarray(im.crop((0, 0, w, h)).rotate(-90, expand=True), dtype=np.float32)
    gt = np.asarray(im.crop((0, h, w, 2 * h)).rotate(-90, expand=True), dtype=np.float32)
    pairs.append((gt, ren, int(re.search(r'kf(\d+)', f).group(1))))
H, W = pairs[0][0].shape[:2]
B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
F1, F2 = ImageFont.truetype(B, 30), ImageFont.truetype(B, 22)
n = int(len(pairs) / KPS * FPS)
for i in range(n):
    t = i / FPS; x = t * KPS; k = min(int(x), len(pairs) - 1); a = min(max((x - k - 0.6) / 0.4, 0), 1)
    k2 = min(k + 1, len(pairs) - 1)
    gt = pairs[k][0] * (1 - a) + pairs[k2][0] * a; ren = pairs[k][1] * (1 - a) + pairs[k2][1] * a
    s = 0.5 + 0.38 * math.sin(2 * math.pi * t / PERIOD)          # divider position, 12%..88%
    cx = int(s * W)
    frame = ren.copy(); frame[:, :cx] = gt[:, :cx]
    img = Image.fromarray(frame.clip(0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rectangle((cx - 2, 0, cx + 1, H), fill=(255, 255, 255))
    d.ellipse((cx - 22, H // 2 - 22, cx + 22, H // 2 + 22), fill=(255, 255, 255))
    d.polygon([(cx - 15, H // 2), (cx - 6, H // 2 - 8), (cx - 6, H // 2 + 8)], fill=(20, 20, 20))
    d.polygon([(cx + 15, H // 2), (cx + 6, H // 2 - 8), (cx + 6, H // 2 + 8)], fill=(20, 20, 20))
    def tag(xy, text, anchor):
        bb = d.textbbox(xy, text, font=F1, anchor=anchor); d.rounded_rectangle((bb[0]-12, bb[1]-8, bb[2]+12, bb[3]+8), 10, fill=(0, 0, 0, 150))
        d.text(xy, text, font=F1, fill=(255, 255, 255), anchor=anchor)
    tag((24, 30), 'iPhone camera', 'la'); tag((W - 24, 30), 'Afterfield 3DGS', 'ra')
    kk = pairs[k][2]; txt = f'keyframe {kk:02d} · same pose · PSNR {ps.get(kk, 0):.1f} dB'
    bb = d.textbbox((W // 2, H - 30), txt, font=F2, anchor='md'); d.rounded_rectangle((bb[0]-10, bb[1]-6, bb[2]+10, bb[3]+6), 8, fill=(0, 0, 0))
    d.text((W // 2, H - 30), txt, font=F2, fill=(200, 200, 200), anchor='md')
    img.save(f'{out}/s{i:04d}.jpg', quality=92)
print(n, W, H)
