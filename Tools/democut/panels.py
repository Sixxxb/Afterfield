from PIL import Image, ImageDraw, ImageFont
import sys
out = sys.argv[1]
B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; R = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
LIME = (198, 255, 61); BG = (12, 12, 14)
def panel(name, kicker, title, bullets):
    im = Image.new('RGB', (1920, 1080), BG); d = ImageDraw.Draw(im)
    x = 760
    d.text((x, 200), kicker, font=ImageFont.truetype(B, 28), fill=LIME)
    d.text((x, 250), title, font=ImageFont.truetype(B, 54), fill=(240, 240, 240))
    y = 370
    for b in bullets:
        d.ellipse((x, y + 14, x + 12, y + 26), fill=LIME)
        d.text((x + 34, y), b, font=ImageFont.truetype(R, 34), fill=(205, 205, 210)); y += 70
    im.save(f'{out}/{name}.png')
panel('p_scan', 'LIVE SCAN · ONE TAKE · 4x', 'The map grows while you move',
      ['ARKit pose + RGB + LiDAR depth, every frame', 'Keyframes optimise Gaussians on the GPU (Metal)',
       'The same map is rendered live, no cloud', 'This scan: 58 s, 51 keyframes, 188,866 Gaussians'])
panel('p_portal', 'LIVE · 2.5x', 'Camera and map in one frame',
      ['Real camera and Gaussian map are pose-aligned', 'Hold a finger: a window into the live map',
       'Draw a circle: a rift into a 200k-Gaussian jungle'])
panel('p_explore', 'AFTER THE SCAN · 6x', 'Step inside the room',
      ['Orbit: free camera around the captured scene', 'Walk: turn the phone to look around',
       'Export as standard 3DGS PLY or a COLMAP dataset'])
panel('p_fx', 'SPATIAL EFFECTS · 3x', 'Play with the map',
      ['Wave: a shockwave sweeps across real surfaces', 'Fold: the floor curls up ahead of you',
       'Vortex: twist space under your finger', 'Play: drive a toy car on your own desk'])
# title + end cards
for name, lines in [('p_title', [('AFTERFIELD', 120, LIME, B), ('Real-time Gaussian Splatting SLAM on iPhone', 48, (240,240,240), B),
                                  ('Capture, optimisation and rendering all run on the phone', 34, (170,170,175), R)]),
                    ('p_end', [('AFTERFIELD', 96, LIME, B), ('github.com/Sixxxb/afterfield', 46, (240,240,240), B),
                                ('iPhone 17 Pro · LiDAR · ARKit · Metal', 34, (170,170,175), R)])]:
    im = Image.new('RGB', (1920, 1080), BG); d = ImageDraw.Draw(im); y = 380
    for t, s, c, f in lines:
        F = ImageFont.truetype(f, s); w = d.textlength(t, font=F); d.text(((1920 - w) / 2, y), t, font=F, fill=c); y += s + 40
    im.save(f'{out}/{name}.png')
# comparison header frame & trajectory card
im = Image.new('RGB', (1920, 1080), BG); d = ImageDraw.Draw(im)
d.text((80, 40), 'REAL vs. RENDERED · SAME POSE', font=ImageFont.truetype(B, 28), fill=LIME)
d.text((80, 80), 'Every keyframe of this scan: phone camera (left) vs. the exported map (right)', font=ImageFont.truetype(R, 32), fill=(220,220,225))
d.text((80, 1020), 'Train-view PSNR 23.2 dB · SSIM 0.83 at 960x720 · desktop re-render of the exported map', font=ImageFont.truetype(R, 26), fill=(150,150,155))
im.save(f'{out}/p_cmp.png')
tr = Image.open(sys.argv[2]); tr = tr.crop(tr.getbbox()) if False else tr
im = Image.new('RGB', (1920, 1080), BG); d = ImageDraw.Draw(im)
sc = min(1400 / tr.width, 1000 / tr.height); tr = tr.resize((int(tr.width * sc), int(tr.height * sc)))
im.paste(tr, (30, (1080 - tr.height) // 2))
x = 40 + tr.width + 20
d.text((x, 260), 'TRAJECTORY', font=ImageFont.truetype(B, 28), fill=LIME)
y = 320
for t in ['4.6 m camera path in 58 s', 'Pose refinement vs. ARKit:', '  median 12 mm / 0.57 deg', 'Rendered depth vs. LiDAR:', '  2.5 cm mean error']:
    d.text((x, y), t, font=ImageFont.truetype(R, 30), fill=(215,215,220)); y += 56
im.save(f'{out}/p_traj.png')
