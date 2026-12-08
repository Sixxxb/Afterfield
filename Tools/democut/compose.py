"""Keynote-style cut: every clip plays at 1x, cuts land on the 120 BPM grid (beat 0.5 s, bar 2 s).
usage: compose.py <16x9|9x16> <src.mp4> <slider.mp4> <music.wav> <out.mp4>"""
import sys, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
LAYOUT, SRC, SLIDER, MUSIC, OUT = sys.argv[1:6]
FPS = 30
W, H = (1920, 1080) if LAYOUT == '16x9' else (1080, 1920)
PH = 980 if LAYOUT == '16x9' else 1380                 # phone screen height on canvas
B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; RG = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
LIME = (198, 255, 61)
# ---- timeline: (start, end, kind, source, src_start, kicker, title, sub) ----
T = [
 (0, 4, 'clip', SRC, 40.0, '', '', ''),
 (4, 8, 'type', None, 0, '', '', ''),
 (8, 10, 'clip', SRC, 1.5, 'LIVE · REAL TIME · 1x', 'The map grows', 'while you scan.'),
 (10, 12, 'clip', SRC, 13.0, 'LIVE · REAL TIME · 1x', 'The map grows', 'while you scan.'),
 (12, 14, 'clip', SRC, 19.0, 'LIVE · REAL TIME · 1x', 'The map grows', 'while you scan.'),
 (14, 16, 'clip', SRC, 30.0, 'LIVE · REAL TIME · 1x', 'The map grows', 'while you scan.'),
 (16, 20, 'clip', SRC, 35.5, 'PORTAL', 'Hold to see', 'the Gaussians underneath.'),
 (20, 24, 'clip', SRC, 44.0, 'RIFT', 'Or open a door', 'into another world.'),
 (24, 28, 'slider', SLIDER, 2.0, 'SAME POSE', 'Camera vs. 3DGS', 'Left: iPhone. Right: the map.'),
 (28, 32, 'clip', SRC, 62.0, 'ORBIT', 'Step inside', 'the room you just scanned.'),
 (32, 34, 'clip', SRC, 100.0, 'EXPLORE', 'Walk.', ''),
 (34, 36, 'clip', SRC, 116.5, 'EFFECTS', 'Wave.', ''),
 (36, 38, 'clip', SRC, 122.5, 'EFFECTS', 'Fold.', ''),
 (38, 40, 'clip', SRC, 128.3, 'EFFECTS', 'Twist.', ''),
 (40, 42, 'clip', SRC, 134.0, 'PLAY', 'Drive.', ''),
 (42, 46, 'stats', None, 0, '', '', ''),
 (46, 50, 'end', None, 0, '', '', ''),
]
DUR = 50
def font(f, s): return ImageFont.truetype(f, s)
def decode(path, start, dur, w, h):
    cmd = ['ffmpeg', '-loglevel', 'error', '-ss', str(start), '-t', str(dur + 0.2), '-i', path, '-an',
           '-vf', f'fps={FPS},scale={w}:{h}:flags=lanczos', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
# background: dark radial gradient
yy, xx = np.mgrid[0:H, 0:W]; cx0 = W * (0.62 if LAYOUT == '16x9' else 0.5); cy0 = H * 0.55
r = np.sqrt(((xx - cx0) / W) ** 2 + ((yy - cy0) / H) ** 2)
bgv = (np.clip(1 - r * 1.6, 0, 1) ** 1.5)[..., None]
BG = (np.array([10, 11, 13]) + bgv * np.array([22, 26, 30])).astype(np.uint8)
BGIMG = Image.fromarray(BG)
CENTER = [False]
def phone_geom(aspect):
    ph = PH; pw = int(round(ph * aspect)); pw -= pw % 2
    if LAYOUT == '16x9': x = int(W * (0.5 if CENTER[0] else 0.66) - pw / 2); y = (H - ph) // 2
    else: x = (W - pw) // 2; y = H - ph - 90
    return x, y, pw, ph
def rounded_mask(w, h, rad):
    m = Image.new('L', (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), rad, fill=255); return m
SHADOW = {}
def place(canvas, frame, aspect, zoom):
    x, y, pw, ph = phone_geom(aspect)
    img = Image.fromarray(frame)
    if zoom > 1.0001:   # slow push-in inside the screen
        cw, ch = img.size; zw, zh = cw / zoom, ch / zoom
        img = img.crop(((cw - zw) / 2, (ch - zh) / 2, (cw + zw) / 2, (ch + zh) / 2)).resize((cw, ch), Image.BILINEAR)
    rad = int(pw * 0.11)
    key = (x, y, pw, ph)
    if key not in SHADOW:
        sh = Image.new('L', (W, H), 0); ImageDraw.Draw(sh).rounded_rectangle((x - 6, y + 14, x + pw + 6, y + ph + 30), rad, fill=170)
        SHADOW[key] = (sh.filter(ImageFilter.GaussianBlur(28)), rounded_mask(pw, ph, rad))
    sh, m = SHADOW[key]
    canvas.paste((0, 0, 0), (0, 0), sh)
    d = ImageDraw.Draw(canvas); d.rounded_rectangle((x - 9, y - 9, x + pw + 9, y + ph + 9), rad + 9, fill=(24, 26, 30), outline=(58, 62, 70), width=2)
    canvas.paste(img, (x, y), m)
def ease(u): u = min(max(u, 0), 1); return 1 - (1 - u) ** 3
def text_in(d, canvas, xy, s, f, fill, t_local, delay=0.0, anchor='la'):
    u = ease((t_local - delay) / 0.3)
    if u <= 0: return
    x, y = xy; y += int((1 - u) * 24)
    col = tuple(int(c * u + 12 * (1 - u)) for c in fill)
    d.text((x, y), s, font=f, fill=col, anchor=anchor)
def captions(canvas, seg, tl):
    _, _, _, _, _, kick, title, sub = seg
    if not title: return
    d = ImageDraw.Draw(canvas)
    if LAYOUT == '16x9':
        x = 150; y = H // 2 - 90
        text_in(d, canvas, (x, y - 50), kick, font(B, 26), LIME, tl)
        maxw = phone_geom(seg[2] == 'slider' and 0.75 or 1206 / 2622)[0] - x - 60
        fs = 84
        while fs > 40 and d.textlength(title, font=font(B, fs)) > maxw: fs -= 4
        text_in(d, canvas, (x, y), title, font(B, fs), (245, 245, 247), tl, 0.05)
        if sub: text_in(d, canvas, (x, y + 100), sub, font(RG, 40), (170, 172, 178), tl, 0.15)
    else:
        text_in(d, canvas, (W // 2, 150), kick, font(B, 30), LIME, tl, 0, 'ma')
        text_in(d, canvas, (W // 2, 200), title, font(B, 78), (245, 245, 247), tl, 0.05, 'ma')
        if sub: text_in(d, canvas, (W // 2, 300), sub, font(RG, 40), (170, 172, 178), tl, 0.15, 'ma')
def card_type(canvas, tl):
    d = ImageDraw.Draw(canvas); words = ['Scan.', 'Train.', 'Render.']
    f = font(B, 120 if LAYOUT == '16x9' else 130)
    beat = int(tl / 1.0)
    if beat < 3:
        text_in(d, canvas, (W // 2, H // 2 - 70), words[beat], f, (245, 245, 247), tl - beat, 0, 'ma')
    else:
        text_in(d, canvas, (W // 2, H // 2 - 110), 'All on iPhone.', f, (245, 245, 247), tl - 3, 0, 'ma')
        text_in(d, canvas, (W // 2, H // 2 + 60), 'Real-time 3D Gaussian Splatting SLAM', font(RG, 44), LIME, tl - 3, 0.2, 'ma')
def card_stats(canvas, tl):
    d = ImageDraw.Draw(canvas)
    items = [('58 s', 'one handheld scan'), ('188,866', 'Gaussians'), ('23.2 dB', 'PSNR vs. camera'), ('0', 'servers')]
    if LAYOUT == '16x9':
        for i, (big, small) in enumerate(items):
            cx = int(W * (0.14 + 0.24 * i)); text_in(d, canvas, (cx, H // 2 - 80), big, font(B, 88), (245, 245, 247), tl, i * 0.5, 'ma')
            text_in(d, canvas, (cx, H // 2 + 40), small, font(RG, 34), (160, 162, 168), tl, i * 0.5 + 0.1, 'ma')
    else:
        for i, (big, small) in enumerate(items):
            cy = 470 + i * 300; text_in(d, canvas, (W // 2, cy), big, font(B, 110), (245, 245, 247), tl, i * 0.5, 'ma')
            text_in(d, canvas, (W // 2, cy + 130), small, font(RG, 40), (160, 162, 168), tl, i * 0.5 + 0.1, 'ma')
def card_end(canvas, tl):
    d = ImageDraw.Draw(canvas)
    text_in(d, canvas, (W // 2, H // 2 - 120), 'AFTERFIELD', font(B, 130), LIME, tl, 0, 'ma')
    text_in(d, canvas, (W // 2, H // 2 + 50), 'Real-time Gaussian Splatting SLAM on iPhone', font(RG, 44 if LAYOUT == '16x9' else 40), (235, 235, 238), tl, 0.25, 'ma')
    text_in(d, canvas, (W // 2, H // 2 + 140), 'github.com/Sixxxb/afterfield', font(B, 40), (150, 152, 158), tl, 0.5, 'ma')
# preload clips
cache = {}
for i, seg in enumerate(T):
    s, e, kind, path, ss = seg[:5]
    if kind == 'clip': cache[i] = (decode(path, ss, e - s, *phone_geom(1206 / 2622)[2:]), 1206 / 2622)
    if kind == 'slider': cache[i] = (decode(path, ss, e - s, *phone_geom(720 / 960)[2:]), 720 / 960)
enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                        '-i', MUSIC, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
                        '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', OUT], stdin=subprocess.PIPE)
prev = None
for fi in range(DUR * FPS):
    t = fi / FPS
    idx = max(i for i, sg in enumerate(T) if sg[0] <= t + 1e-6)
    seg = T[idx]; tl = t - seg[0]; kind = seg[2]
    canvas = BGIMG.copy()
    if kind in ('clip', 'slider'):
        frames, aspect = cache[idx]; k = min(int(round(tl * FPS)), len(frames) - 1)
        # push-in across a "section" (consecutive segments sharing a title)
        CENTER[0] = not seg[6]
        z = 1.0 + 0.04 * (tl / (seg[1] - seg[0]))
        place(canvas, frames[k], aspect, z)
        # captions animate only when the title changes
        first = idx == 0 or T[idx - 1][6] != seg[6]
        sec_start = seg[0]
        j = idx
        while j > 0 and T[j - 1][6] == seg[6] and T[j - 1][2] in ('clip', 'slider'): j -= 1
        captions(canvas, seg, t - T[j][0])
    elif kind == 'type': card_type(canvas, tl)
    elif kind == 'stats': card_stats(canvas, tl)
    elif kind == 'end': card_end(canvas, tl)
    arr = np.asarray(canvas)
    # 0.2 s dissolve at card <-> footage boundaries, hard cuts elsewhere
    if prev is not None and idx > 0 and abs(tl) < 0.2 and (kind in ('type', 'stats', 'end') or T[idx - 1][2] in ('type', 'stats', 'end')):
        a = tl / 0.2; arr = (arr * a + prev_seg_last * (1 - a)).astype(np.uint8)
    else:
        prev_seg_last = arr
    if t < 0.4: arr = (arr * (t / 0.4)).astype(np.uint8)
    if t > DUR - 0.8: arr = (arr * max(0, (DUR - t) / 0.8)).astype(np.uint8)
    prev = arr
    enc.stdin.write(arr.tobytes())
enc.stdin.close(); enc.wait()
