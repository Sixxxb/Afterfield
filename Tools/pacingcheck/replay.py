#!/usr/bin/env python3
"""Replay a live-scan metrics log through the old and v8.1 LiveTrainingBudget formulas.

Python port of LiveTrainingBudget.rate (keep in step with the Swift file). Inputs per 1 s sample:
displayLoad ~= displayGPUms * targetFPS, cost = trainingGPUms (wall time assumed equal),
late fraction = new gaps over 25 ms / presentation intervals in that second. Ingest load is
not logged, so it is left out (both formulas lose the same). This is an estimate of the rate the
budget offers, not a device measurement.
"""
import json, sys

FLOOR_MS, FLOOR_MIN, FLOOR_MAX, LATE_TOL, LATE_SEVERE = 250.0, 5.0, 15.0, 0.02, 0.12

def old_rate(display, cost, share=0.5, maxr=150.0):
    return min(maxr, max(0.0, 900 - display) * share / max(1, cost))

def floor_rate(cost, late):
    base = min(FLOOR_MAX, max(FLOOR_MIN, FLOOR_MS / max(1, cost)))
    over = (max(0, late) - LATE_TOL) / (LATE_SEVERE - LATE_TOL)
    return base * (1 - 2 / 3 * min(1, max(0, over)))

def new_rate(display, cost, late, share=0.5, maxr=150.0):
    return min(maxr, max(old_rate(display, cost, share, maxr), floor_rate(cost, late)))

rows = [json.loads(l) for l in open(sys.argv[1])]
prev_late, prev_int = 0, 0
old_sum = new_sum = 0.0
frozen_old = frozen_new = 0
print(f"{'t':>5} {'iters':>5} {'kf':>3} {'dispMs':>6} {'trainMs':>7} {'late%':>5} {'old it/s':>8} {'new it/s':>8}")
for r in rows:
    if r.get("final"):
        continue
    fps = r.get("targetFPS", 60)
    display = min(1000.0, r["displayGPUms"] * fps)
    cost = r["trainingGPUms"] or 8
    dl = r.get("gapsOver25ms", 0) - prev_late
    di = r.get("presentationIntervals", 0) - prev_int
    prev_late, prev_int = r.get("gapsOver25ms", 0), r.get("presentationIntervals", 0)
    late = dl / di if di > 0 else 0
    o, n = old_rate(display, cost), new_rate(display, cost, late)
    old_sum += o; new_sum += n
    frozen_old += o < 1; frozen_new += n < 1
    print(f"{r['seconds']:5.1f} {r['iters']:5d} {r['keyframes']:3d} {r['displayGPUms']:6.1f} {cost:7.1f} {100*late:5.1f} {o:8.1f} {n:8.1f}")
print(f"\noffered iterations over the run: old {old_sum:.0f}, v8.1 {new_sum:.0f} (logged actual: {rows[-1]['iters']})")
print(f"seconds with < 1 it/s offered: old {frozen_old}, v8.1 {frozen_new}")
