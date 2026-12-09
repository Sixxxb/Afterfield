"""120 BPM synth bed for the keynote cut. Bars of 2 s. Drop at 8 s, stats at 42 s, final hit at 46 s, end 50 s."""
import numpy as np, wave, sys
SR = 48000; BPM = 100; BEAT = 60 / BPM; DUR = 79.8   # rendered 1.2 s early, trimmed so bars fall on 1.2 + 2.4k
N = int(SR * DUR); L = np.zeros(N); R = np.zeros(N)
t_all = np.arange(N) / SR
rng = np.random.default_rng(7)
def add(sig, at, gain=1.0, pan=0.0):
    i = int(at * SR); j = min(N, i + len(sig))
    if i >= N: return
    L[i:j] += sig[:j - i] * gain * (1 - pan) ; R[i:j] += sig[:j - i] * gain * (1 + pan)
def env(n, a=0.005, d=0.2):
    t = np.arange(n) / SR; return np.minimum(t / a, 1) * np.exp(-t / d)
def kick():
    n = int(0.45 * SR); t = np.arange(n) / SR
    f = 45 + 95 * np.exp(-t / 0.04); ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t / 0.18) * 1.0
def hat(open_=False):
    n = int((0.25 if open_ else 0.06) * SR); x = rng.standard_normal(n); x = np.diff(x, prepend=0); x = np.diff(x, prepend=0)
    return x * env(n, 0.001, 0.08 if open_ else 0.018) * 0.12
def clap():
    n = int(0.3 * SR); x = rng.standard_normal(n); x = np.diff(x, prepend=0)
    t = np.arange(n) / SR; e = np.exp(-t / 0.09) * (1 + 0.6 * (np.sin(2 * np.pi * 90 * t) > 0) * (t < 0.03))
    return x * e * 0.35 + np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05) * 0.25
def lp(x, a):  # one-pole low-pass
    y = np.empty_like(x); s = 0.0; A = np.broadcast_to(np.asarray(a, dtype=float), x.shape)
    for i in range(len(x)): s += A[i] * (x[i] - s); y[i] = s
    return y
def saw(f, n, det=0.0):
    t = np.arange(n) / SR; return 2 * ((t * f * (1 + det)) % 1) - 1
def note(m): return 440 * 2 ** ((m - 69) / 12)
prog = [(57, [57, 60, 64]), (53, [53, 57, 60]), (48, [48, 52, 55]), (55, [55, 59, 62])]   # Am F C G
bar = 2 * 2 * BEAT  # 4 beats = 2 s
# pad (whole song, chord per bar), sidechained later
pad = np.zeros(N)
for b in range(int(DUR / bar)):
    root, ch = prog[b % 4]; n = int(bar * SR)
    s = sum(saw(note(m + 12), n, d) for m in ch for d in (-0.004, 0.004)) / 6
    s = lp(s, 0.03 if b < 4 else 0.06) * np.minimum(np.arange(n) / (0.15 * SR), 1)
    i = int(b * bar * SR); pad[i:i + n] += s[:N - i]
fade_in = np.clip(t_all / 1.5, 0, 1); pad *= 0.4 * fade_in
# sections
drop, stats, hit, end = 4.8, 69.6, 74.4, 79.2
duck = np.ones(N)
for k in np.arange(0, end, BEAT):
    if drop <= k < hit:
        add(kick(), k, 0.9)
        i = int(k * SR); n = int(0.3 * SR); duck[i:i + n] = np.minimum(duck[i:i + n], 0.35 + 0.65 * (np.arange(min(n, N - i)) / n))
    if k >= 2.0 and k < hit:
        add(hat(), k + BEAT / 2, 1.0, 0.3)
        if k >= drop: add(hat(), k, 0.5, -0.3)
    beat_in_bar = int(round(k / BEAT)) % 4
    if drop <= k < hit and beat_in_bar in (1, 3): add(clap(), k, 0.8, 0.1)
pad *= duck
# bass: 8th notes from drop
for k in np.arange(drop, hit, BEAT / 2):
    b = int(k / bar); root, _ = prog[b % 4]; n = int(BEAT / 2 * SR)
    s = lp(saw(note(root - 12), n), 0.08) * env(n, 0.003, 0.18) * 0.45
    add(s, k, 1.0)
# arp: 16ths from 16 s
for k in np.arange(drop, hit, BEAT / 4):
    b = int(k / bar); _, ch = prog[b % 4]; step = int(round(k / (BEAT / 4)))
    m = ch[step % 3] + 24 + (12 if step % 8 >= 6 else 0); n = int(0.18 * SR); t = np.arange(n) / SR
    s = (2 * np.abs(2 * ((t * note(m)) % 1) - 1) - 1) * env(n, 0.002, 0.07) * 0.07
    add(s, k, 1.0, 0.5 if step % 2 else -0.5)
# risers into drop and into stats; impacts
def riser(d):
    n = int(d * SR); t = np.arange(n) / SR; x = rng.standard_normal(n)
    return lp(x, 0.02 + 0.3 * (t / d) ** 2) * (t / d) ** 2 * 0.5
add(riser(1.2), drop - 1.2); add(riser(2.4), hit - 2.4)
for k in (3.0, 3.6, 4.2): add(kick() * 0.6, k, 0.9); add(clap(), k, 0.4)
for i in range(4): add(kick() * 0.5, stats + i * 1.2, 0.7)
def impact():
    n = int(2.5 * SR); t = np.arange(n) / SR; x = rng.standard_normal(n)
    return lp(x, 0.2) * np.exp(-t / 0.6) * 0.35 + np.sin(2 * np.pi * 55 * t) * np.exp(-t / 0.5) * 0.8
add(impact(), drop); add(impact(), hit, 1.1)
# final chord ring
n = int(4 * SR); s = sum(saw(note(m + 12), n, d) for m in [57, 60, 64, 69] for d in (-0.005, 0.005)) / 8
add(lp(s, 0.05) * np.exp(-np.arange(n) / SR / 1.5) * 0.35, hit)
mix = np.stack([L + pad, R + pad], 1)
fo = np.clip((end - t_all) / 2.5, 0, 1); mix *= fo[:, None]
mix = np.tanh(mix * 1.2); mix /= np.abs(mix).max() / 0.89
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype('<i2').tobytes())
