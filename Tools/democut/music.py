"""100 BPM bed, bars on 1.2 + 2.4k s. Soft intro, drop at 6.0 s (Start scan), groove to 61.2, breakdown for stats, end hit 66.0, out 71."""
import numpy as np, wave, sys
SR = 48000; BEAT = 0.6; BAR = 2.4; ORG = 1.2; DUR = 81.0
DROP, STATS, HIT, END = 6.0, 70.8, 75.6, 80.4
N = int(SR * DUR); L = np.zeros(N); R = np.zeros(N); t_all = np.arange(N) / SR
rng = np.random.default_rng(3)
def add(sig, at, g=1.0, pan=0.0):
    i = int(at * SR); j = min(N, i + len(sig))
    if i < 0 or i >= N: return
    L[i:j] += sig[:j - i] * g * (1 - pan); R[i:j] += sig[:j - i] * g * (1 + pan)
def lp(x, a):
    y = np.empty_like(x); s = 0.0; A = np.broadcast_to(np.asarray(a, float), x.shape)
    for i in range(len(x)): s += A[i] * (x[i] - s); y[i] = s
    return y
def note(m): return 440 * 2 ** ((m - 69) / 12)
def pluck(f, d=0.9):   # Karplus-Strong
    n = int(d * SR); p = max(2, int(SR / f)); buf = rng.uniform(-1, 1, p); out = np.empty(n)
    for i in range(n):
        out[i] = buf[i % p]; buf[i % p] = 0.5 * (buf[i % p] + buf[(i + 1) % p]) * 0.996
    return out
def kick():
    n = int(0.6 * SR); t = np.arange(n) / SR; f = 42 + 110 * np.exp(-t / 0.035)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.28)
def snare():
    n = int(0.45 * SR); t = np.arange(n) / SR; x = rng.standard_normal(n)
    return lp(x, 0.5) * np.exp(-t / 0.14) * 0.5 + np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.06) * 0.4
def shaker():
    n = int(0.08 * SR); x = np.diff(rng.standard_normal(n + 1)); t = np.arange(n) / SR
    return x * np.exp(-t / 0.02) * 0.08
# D major: D A Bm G
prog = [(62, [62, 66, 69]), (57, [57, 61, 64]), (59, [59, 62, 66]), (55, [55, 59, 62])]
def chord_at(t): return prog[int(max(0, t - ORG) // BAR) % 4]
# pad: sine stack with slow swell per bar, whole song
pad = np.zeros(N)
nb = int((DUR - ORG) / BAR) + 2
for b in range(-1, nb):
    st = ORG + b * BAR; root, ch = prog[b % 4]; n = int(BAR * SR * 1.3); t = np.arange(n) / SR
    s = sum(np.sin(2 * np.pi * note(m) * t * (1 + d)) for m in ch + [root + 12] for d in (-0.002, 0.002))
    s *= np.minimum(t / 0.6, 1) * np.minimum(1, (BAR * 1.3 - t) / 0.5).clip(0) / 8
    i = int(st * SR); j0 = max(0, -i); i = max(0, i)
    if i >= N: continue
    j = min(N, i + n - j0); pad[i:j] += s[j0:j0 + j - i]
pad *= 0.5
# plucked arpeggio, 8ths, whole song (quieter in intro)
step = 0
for k in np.arange(ORG - BAR, END, BEAT / 2):
    if k < 0: step += 1; continue
    _, ch = chord_at(k); seq = [0, 1, 2, 1, 2, 0, 2, 1]; m = ch[seq[step % 8]] + 12 + (12 if step % 16 in (6, 14) else 0)
    g = 0.16 if k < DROP else 0.22
    if STATS <= k < HIT: g = 0.18
    add(pluck(note(m), 0.7), k, g, 0.35 if step % 2 else -0.35); step += 1
# drums + bass in the groove
duck = np.ones(N)
for k in np.arange(DROP, STATS, BEAT):
    bi = int(round((k - ORG) / BEAT)) % 4
    if bi in (0, 2) or k == DROP:
        add(kick(), k, 0.95); i = int(k * SR); n = int(0.35 * SR); duck[i:i + n] = np.minimum(duck[i:i + n], 0.45 + 0.55 * np.arange(n) / n)
    if bi == 2: add(snare(), k, 0.7, 0.05)
    add(shaker(), k + BEAT / 2, 1.0, 0.4); add(shaker(), k + BEAT / 4, 0.5, -0.4); add(shaker(), k + 3 * BEAT / 4, 0.5, -0.4)
    root, _ = chord_at(k); n = int(BEAT * SR); t = np.arange(n) / SR
    bass = np.sin(2 * np.pi * note(root - 24) * t) * np.minimum(t / 0.01, 1) * np.exp(-t / 0.5) * 0.55
    add(bass, k, 1.0)
pad *= duck
# stats: a soft hit on each stat beat (4 stats, one per 0.6*2 s)
for i in range(4):
    add(kick() * 0.6, STATS + i * 1.2, 0.7)
def riser(d):
    n = int(d * SR); t = np.arange(n) / SR
    return lp(rng.standard_normal(n), 0.01 + 0.25 * (t / d) ** 2) * (t / d) ** 2 * 0.6
def impact(g=1.0):
    n = int(3.0 * SR); t = np.arange(n) / SR
    return (lp(rng.standard_normal(n), 0.15) * np.exp(-t / 0.7) * 0.35 + np.sin(2 * np.pi * 49 * t) * np.exp(-t / 0.6) * 0.9) * g
add(riser(1.2), DROP - 1.2); add(impact(), DROP)
add(riser(2.4), HIT - 2.4); add(impact(1.2), HIT)
n = int(5 * SR); t = np.arange(n) / SR
final = sum(np.sin(2 * np.pi * note(m) * t) for m in [50, 62, 66, 69, 74]) * np.exp(-t / 1.8) / 5
add(final, HIT, 0.6)
mix = np.stack([L + pad, R + pad], 1)
mix *= np.clip(t_all / 0.8, 0, 1)[:, None] * np.clip((DUR - t_all) / 2.0, 0, 1)[:, None]
mix = np.tanh(mix * 1.1); mix /= np.abs(mix).max() / 0.89
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype('<i2').tobytes())
