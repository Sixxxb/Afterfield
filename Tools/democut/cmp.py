import re, sys, glob, os
from PIL import Image, ImageDraw, ImageFont
dump, evalf, out = sys.argv[1:4]
ps = {}
for l in open(evalf):
    m = re.search(r"train mapped\s+frame\s+(\d+).*@960 PSNR ([\d.]+) SSIM ([\d.]+)", l)
    if m: ps[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
F = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', s)
files = sorted(glob.glob(dump + '/mapped_kf*.ppm'), key=lambda f: int(re.search(r'kf(\d+)', f).group(1)))
os.makedirs(out, exist_ok=True)
for i, f in enumerate(files):
    k = int(re.search(r'kf(\d+)', f).group(1))
    im = Image.open(f).convert('RGB'); w, h = im.size; h //= 2
    ren = im.crop((0, 0, w, h)).rotate(-90, expand=True)
    gt = im.crop((0, h, w, 2 * h)).rotate(-90, expand=True)
    W, H = gt.size  # 720 x 960
    canvas = Image.new('RGB', (2 * W + 24, H + 150), (12, 12, 14))
    canvas.paste(gt, (0, 110)); canvas.paste(ren, (W + 24, 110))
    d = ImageDraw.Draw(canvas)
    d.text((20, 30), 'iPhone camera (keyframe)', font=F(34), fill=(235, 235, 235))
    d.text((W + 44, 30), 'Afterfield map, same pose', font=F(34), fill=(200, 225, 255))
    p, s = ps.get(k, (0, 0))
    d.text((20, H + 118), f'keyframe {k:02d}', font=F(24), fill=(160, 160, 160))
    d.text((W + 44, H + 118), f'PSNR {p:.2f} dB   SSIM {s:.3f}', font=F(24), fill=(160, 160, 160))
    canvas.save(f'{out}/f{i:03d}.png')
print(len(files))
