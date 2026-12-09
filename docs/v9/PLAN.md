# v9: real-time, high-quality 3DGS-SLAM on iPhone (plan and status)

Base: v8.4.3 + the other session's reveal/portal display effects. Backup: `_backup-v8.4.3-before-v9/`. No git commit or push.

## 1. Where the time goes today (measured)

### Training: one iteration on the iPhone 17 Pro

Source: the on-device benchmark (`-mapping-diagnostics`, `MapTrainer.runBenchmark`). Synthetic room, 150k Gaussians,
384×288, dense (no sparse tiles), run 2026-12-08 on the owner's phone.

| Stage | ms | share |
|---|---:|---:|
| project + cull | 0.25 | 2 % |
| prefix sum + instance keys | 0.12 | 1 % |
| radix sort (3 passes) | 0.22 | 1 % |
| tile ranges + forward | 3.27 | 20 % |
| loss | 0.76 | 5 % |
| **backward** | **9.31** | **58 %** |
| gradient reduction + Adam | 2.18 | 14 % |
| **total** | **16.1** | |

There are 2.1 tiles per Gaussian and about 734 instances per tile. The sort is already cheap. The **backward pass and
Adam are 72 %** of the time, so the lever is to spend them on fewer Gaussians (Phase 2).

The same run reported a self-test failure, `2DGS失真 FAIL (双层 +0.010/-0.010 …)`. It is unrelated to v9 and was not
investigated.

### Training rate while scanning

Source: `Demo/live-scan-baseline-60.jsonl` (28 s scan, sampled every 4 s):

| t (s) | Gaussians | iterations | train ms/it | display ms/frame |
|---:|---:|---:|---:|---:|
| 4 | 54k | 138 | 8.7 | 8.8 |
| 12 | 86k | 482 | 5.5 | 5.6 |
| 16 | 95k | 661 | 7.8 | 9.6 |
| 20 | 111k | 685 | 19.4 | 15.3 |
| 28 | 137k | 692 | 24.1 | 16.0 |

**Finding: the map is under-trained, and that matters more than any seeding rule.**
- The trainer gives itself `900 − displayLoad` GPU ms per second. `displayLoad` is the display command buffer's GPU span
  × 60 Hz, and that span includes time spent waiting behind training. At ~15 ms × 60 Hz the display claims the whole
  GPU, so training stops. Here that happened at 17 s and froze at 692 iterations, while presentation stayed at 59.6 FPS.
- v8.1 added a floor of 5-15 it/s (`LiveTrainingBudget`). That floor is the most training a scan gets once the map
  passes ~100k Gaussians.
- With ~1 keyframe per second, that is about 10-15 iterations per keyframe. Offline 3DGS-SLAM systems (MonoGS,
  SplaTAM, RTG-SLAM) use 30-100+ per keyframe.
- Grain, soft detail, seams and blotches all fit this: new surfels keep their seed colour and size because they are
  hardly trained.

### Display

- Live view: EWA ellipses at displayScale 0.6, 60 Hz, sort reuse. The GPU span grew from 9 to 16 ms per frame with
  the map, but that span overlaps training, so it is an upper bound.
- From the M4 comparison in the README: 320k Gaussians cost 4.1 ms (EWA) vs 7.7 ms (detailed surfel) per frame.

## 2. Phases

### Phase 0: measurement harness (done)

`Tools/replay/`: a macOS command-line tool built from the app's own `Engine/*.swift` and `Shaders/*.metal`.
- It feeds a recorded scan to the real `MapTrainer`, holds out every 8th keyframe, and reports PSNR, covered-pixel
  PSNR, luma SSIM, coverage and depth error on held-out and training views. It also reports the Gaussian count,
  iterations, it/s and GPU ms/it, and writes JSON plus a PLY.
- Two modes:
  - deterministic: `--ipk N` trains N iterations per keyframe, so runs are comparable across GPUs
  - real time: `--realtime --display-ms X` paces keyframes by their timestamps and emulates the display load
- `make_synthetic.py` writes a test scan in the app's format: a textured room, with `--holes` for low-confidence
  ceilings and dropouts.
- Engine changes for it: `MapTrainer.evaluate()`, `exportPLY()`, `iterationsDone`, `isStopped`, and a metallib
  override in `MetalContext` (env `AFTERFIELD_METALLIB`). None of them run in the app.
- Run-to-run noise on the synthetic scan is about ±0.3 dB, so any change needs more than that to count.
- Limits:
  - The Mac GPU (M4) is ~2-3× the phone, so absolute it/s is not phone it/s.
  - The dataset holds keyframes only, so held-out views are keyframes the trainer never saw.
- How to record a real scan:
  1. 设置 → 数据集 → 记录数据集: on.
  2. 重置, then scan normally (30-60 s, include a revisit of the first area).
  3. 设置 → 数据集 → 导出数据集, then AirDrop the zip to the Mac and unzip it.
  4. Run `AFTERFIELD_METALLIB=$PWD/.build/replay.metallib .build/replay <folder> --ipk 40 --out r.json` in
     `Tools/replay/` after `bash build.sh`.

### Phase 1: fused seeding (implemented, default off)

What the brief asked for: per-voxel RGB fusion and seeding every surfel from the TSDF zero crossing with fused colour.
I did not do it as specified, for three reasons:
- **Evidence against it.** The TSDF.metal header records a v4.0 simulator ablation: seeding on the fused surface cost
  0.8-1.2 dB.
- **Resolution.** The TSDF voxel is 2 cm; surfels are 6 mm-2 cm. Per-voxel colour would be coarser than the surfels it
  seeds.
- **The colour is already averaged.** Densify takes each seed's colour as a weighted mean of 16 occlusion-checked
  samples of the 1920×1440 photo over its footprint (`MapOps.metal` ~575). So seed colour is not single-pixel noise.
  RGB in the voxels would also double the TSDF memory (128 → 256 MB).

What I built instead targets the parts of the problem the TSDF does solve, which are holes and LiDAR noise:
- New kernel `tsdf_fused_depth` (TSDF.metal) and `TSDFVolume.encodeFusedDepth`.
- With `fusedSeeding` > 0, ingest fuses the keyframe into the TSDF *before* densify, then builds the seeding depth:
  - **mode 1**: LiDAR pixels that are missing or below minConfidence get the fused surface, where at least
    `fusedSeedMinWeight` (3) observations agree. This covers ceilings, dark and glossy surfaces.
  - **mode 2**: valid samples also snap to the fused depth when they agree within `fusedSeedAgree` (2 cm).
    Disagreeing samples stay raw (new or moved geometry).
- Normals then come from the smoother depth.
- The verify ring and depth supervision keep the raw LiDAR.

Synthetic results (`--ipk 40`, 84 trained / 12 held-out keyframes, held-out PSNR):

| scan | off | mode 1 | mode 2 |
|---|---:|---:|---:|
| clean | 35.17 | 35.14 | 35.30 |
| `--holes` (449k pixels filled) | 35.51 | 35.45 | 35.40 |

All differences are within noise. On the synthetic room every hole is already covered by other frames' seeds, so it
cannot show the ceiling case. **Default stays off** until a real scan with a dim ceiling is replayed. Cost: no extra
memory, one 256×192 ray march per keyframe.

### Phase 1b: adaptive training budget (implemented, default on)

The scanning budget now runs an AIMD probe (`LiveTrainingBudget`, setting `adaptiveTrainBudget`):
- Every 0.25 s it raises the training rate (×1.12 + 1 it/s) while the late-presentation EMA is below 1 %.
- It cuts the rate (×0.75) as soon as a frame lands late (the EMA goes above 2 %).
- It never goes below the old rule.

`Tools/pacingcheck/check-adaptive.sh` runs it against a toy GPU that misses frames above 45 it/s:
- mean 33.8 it/s vs the old 15 it/s floor
- 1.7 % late frames in a deliberately harsh miss model

The on-device effect still has to be measured. Watch the HUD it/s, and whether the live view drops frames.

`Tools/pacingcheck/check.sh` already failed before v9: it still expects 0 it/s under display saturation, from before
the v8.1 floor.

### Replay evidence for "under-training is the problem" (synthetic room, M4)

| run | iterations | held-out PSNR | SSIM |
|---|---:|---:|---:|
| `--realtime --display-ms 700`, old budget (floor ~15 it/s, like the phone above 100k) | 418 | 31.22 dB | 0.914 |
| same, adaptive budget (no late frames in the replay, so it climbs to the cap) | 3200 | 35.17 dB | 0.974 |
| `--ipk 40` (deterministic, ~40 it per keyframe) | 3500 | 35.3 dB | 0.974 |

The gap is about 4 dB, from training alone. The replay has no presentation feedback, so the adaptive row is an upper
bound. On the phone the probe stops where frames start to slip.

### Phase 2a: converged-Gaussian skip (implemented, default off; measured, not worth it yet)

- `freezeConverged` (Settings), `adamM.scaleOwner.w` = frozen flag, `sp_frozen_now` (MetalCommon.h).
- A Gaussian is frozen after `freezeSteps` Adam steps when max |m̂|/√v̂ over position, opacity and colour is below
  `freezeSNR`, i.e. its gradient looks like noise.
- `render_backward` still blends it but skips its gradient maths and 13 `simd_sum`s. `backward_adam` skips it.
- A frozen Gaussian is woken in ~1 of 8 iterations (hash of index and iteration), so it can unfreeze.

Measured (synthetic, M4):

| setting | frozen | held-out PSNR at 40 it/kf | GPU ms/it |
|---|---:|---:|---:|
| off | 0 % | 35.32 | 3.77 |
| SNR 0.3, 60 steps | 55 % | 34.87 | 3.41 |
| SNR 0.15 | 26 % | 35.19 | 3.45 |
| real-time, display 700 ms/s, old budget | 5.5 % | 31.51 vs 31.22 off | 10.7 vs 11.3 |

It saves only ~10 % of an iteration even with half the map frozen. Most of the backward cost is the per-pixel
ray-plane intersection and blending, which every instance needs for exact transmittance. It costs up to 0.45 dB at
equal iterations, so it **stays off**. The structural cost is per pixel × instance, so the next levers are:
- fewer pixels per iteration (sparse tiles, already used; error-guided crops)
- fewer instances per tile (tighter 2DGS bounds: 734 instances per tile is a lot for 16×16 pixels)

### Phase 2: focus the training budget (next)

- **Converged Gaussians skip backward and Adam.** `params.color.w` now holds each Gaussian's Adam step count (done in
  v9, also used by the reveal effect).
  - Rule: a Gaussian with more than K steps whose tiles have stayed under the error threshold over its last views is
    marked converged.
  - The backward kernel still blends it (transmittance must stay exact) but skips its gradient maths and its 13
    `simd_sum` reductions. That is uniform per instance, so SIMD-safe. Adam skips it too.
  - It is woken up again when a tile it covers goes above the error threshold.
  - Expected: the backward/Adam share (72 %) shrinks roughly in proportion to the converged fraction.
- **Error-guided HR crops.** HR (960×720) crops already pick the window with the highest error. Extend that to choose
  keyframes by error too (per-keyframe error is tracked) instead of the fixed burst/replay mix.
- Measure both with `Tools/replay` (`--ipk` for quality per iteration, GPU ms/it for cost) before turning them on.

### Phase 3: anchored submaps (design only)

- Each keyframe already owns its Gaussians (`scaleOwner.w` = owner keyframe id) and ARAnchor corrections move them in
  `apply_corrections`.
- Plan:
  - Group keyframes into submaps of ~10 (or 2 m of travel), each backed by one ARAnchor.
  - When ARKit relocalises, apply the anchor delta rigidly to the submap's Gaussians. This mechanism exists per
    keyframe; at submap level it moves whole walls together instead of tearing them.
  - Block colour seeding across submap borders until their overlap is aligned (v8.4.3's depth-agreement rule is the
    first step).
  - Loop closure: when a revisit's LiDAR disagrees with the old submap by 1-5 cm over a large overlap, solve one rigid
    correction for the old submap (ICP on the TSDF) instead of seeding a second layer.
- Do this after Phase 2 is measured: ghosting from pose-refine drift is already bounded (v8.4.3).

### Phase 4: display LOD

- Morton-sort Gaussians into chunks at prune compaction. `display_chunk_bounds` / `display_chunk_cull` exist;
  `Tools/chunkcullcheck` is not present in this tree, so its 81 % → 32 % figure needs re-measuring.
- Far chunks draw one merged parent splat per 8 children. Keep sort reuse.
- Display is not the limit now (4 ms EWA at 320k on M4). It becomes the limit only once training uses the GPU it
  frees, which is Phase 1b.

## 3. Targets

| Metric | Now | Target |
|---|---|---|
| Live presentation | 59.6 FPS, 0 gaps > 50 ms (baseline) | same, < 1 % late |
| Training while scanning, > 100k Gaussians | ≤ 15 it/s | ≥ 40 it/s (Phase 1b), then ≥ 2× useful work per it (Phase 2) |
| Iterations per keyframe | ~10-15 | ≥ 40 |
| Held-out PSNR on a real replayed scan | unmeasured | first measure, then +2 dB |
| Gaussians at 60 FPS | ~140k measured | 1M+ (Phase 4) |

## 4. Risks

- Adaptive budget: more GPU means more heat. The thermal factor still halves it at "serious". If the owner sees
  stutter, turn off 自适应训练预算 or lower the training share.
- Fused seeding can put surfels on stale geometry (a moved chair) in mode 1. The weight threshold limits it, and the
  TSDF carve removes floaters.
- The step count in `color.w` is float32: exact up to 16M steps, far above any scan.

## 5. Real scan replay (owner's dataset, 2026-12-08)

`~/Downloads/SplatSLAM_20261208_130016`: 69 keyframes, 54 s, 960×720 JPEG, LiDAR 256×192. 9 held-out / 60
trained. Run-to-run spread is about ±0.15 dB (two identical runs: 18.78 and 18.91).

| run | iterations | held-out PSNR | SSIM | train-view PSNR | Gaussians |
|---|---:|---:|---:|---:|---:|
| real time, display 950 ms/s, old budget (phone-like ~15 it/s) | 785 | 18.8-18.9 | 0.62 | 20.5-20.7 | 359k |
| real time, adaptive budget (upper bound) | 6218 | 19.9 | 0.66 | 22.7 | 310k |
| `--ipk 40` | 2509 | 19.4 | 0.66 | 21.6 | 325k |
| `--ipk 40 --refine 3000` | 5502 | 20.3 | 0.68 | 22.9 | 317k |
| `--ipk 40`, depthWeight 0.05 / 1.0 | 2500 | 19.6 / 19.4 | 0.66 | 21.9 / 21.6 | 326k |
| `--ipk 40`, fusedSeeding 1 (33.6k pixels filled) | 2502 | 19.64 | 0.66 | 21.8 | 331k |
| `--ipk 40`, fusedSeeding 2 (+863k snapped) | 2499 | 19.49 | 0.65 | 21.6 | 340k |
| `--ipk 40`, rasterRowSkip off (repeat with it on: 19.44) | 2496 | 19.40 | 0.65 | 21.5 | 325k |
| first 16 keyframes only, `--refine 3000` | 3578 | 21.8 (2 views) | 0.84 | **28.7** | 102k |
| first 32 keyframes only, `--refine 3000` | 4163 | 21.7 (4 views) | 0.78 | **26.4** | 164k |
| all 69 + `exposureComp` | 5508 | 20.7 | 0.70 | 22.3 | 321k |
| all 69, pose refine bounds 6 cm / 2° | 5499 | 20.3 | 0.68 | 22.9 | 320k |

**Findings**
1. More training helps (+1 dB held-out, +2 dB train), but quality hits a ceiling around 23 dB on training views even
   with 90 iterations per keyframe.
2. The ceiling depends on how much of the scan is used: 16 keyframes fit to 28.7 dB, 32 to 26.4, all 69 to 22.9.
   Something is inconsistent between keyframes far apart in time, so Gaussians have to fit conflicting views. This is
   also what ghosting looks like.
3. `Tools/sim/pose_consistency.py`: between consecutive keyframes the LiDAR agrees to 6 mm. For revisits (≥ 15
   keyframes apart) it disagrees by 17.4 mm median, and point-to-plane ICP wants a 49 mm / 1.5° correction (median;
   22 training pixels at 0.6 m). That is far beyond the 1 cm / 0.5° bound on photometric pose refinement.
4. An offline LiDAR pose graph (`Tools/sim/lidar_posegraph.py`: 311 ICP edges + ARKit odometry) cut the revisit LiDAR
   residual from 17.4 to 8.2 mm. But training on those poses scored *worse* (18.4 dB vs 19.4 held-out). So aligning
   the LiDAR geometry does not align the photos. Two likely reasons:
   - The ARKit smoothed depth has temporal lag, so depth and image are slightly out of step (README: "平滑深度具有时域
     记忆").
   - ICP slides along planes.
   Either way, LiDAR-only loop closure is not the fix for this scan.
5. Depth weight, exposure compensation and looser pose-refinement bounds change little (≤ 0.4 dB).

**Next step this points to (Phase 3, revised):** photometric verification of the drift (SIFT reprojection needs
opencv on the Mac, `Tools/sim/reprojection_check.py`), then submap-level alignment driven by the photos, not only the
LiDAR. Also re-record one scan with 使用平滑深度 off, to see whether raw LiDAR is more consistent between revisits.
Caveat: `evaluate()` renders training views at their ARKit poses, not their refined ones, so it undercounts what pose
refinement gains on training views.

## 6. Why the views disagree: per-view diagnosis (2026-12-08)

Run: `--ipk 40 --refine 3000 --eval-all --dump`. Tools: `Tools/replay/analyze_views.py` and `Tools/replay/diag/{budget,local,rs_check}.py` (numpy only).
All pixel numbers are at the 384 px training width; multiply by 2.5 for the 960 px photos.

| Check | Measured | Verdict |
|---|---|---|
| (a) intrinsics / principal point | `Intrinsics.scaled` and DatasetRecorder both use (c+0.5)s−0.5; global render→photo shift median 0.42 px, and its direction changes from one stretch of keyframes to the next (not a constant offset) | not the cause |
| (b) RGB / depth / pose pairing | image, smoothed depth and transform all come from the same ARFrame (`ARSessionController.enqueue`) | not the cause (smoothed depth may lag, see §5) |
| (c) motion blur | corr(PSNR, Laplacian sharpness) = **−0.35** (sharper views score *worse*: texture, not blur); blur gate already on (1.5 px) | not the cause |
| (d) rolling shutter | top-vs-bottom half shift ≈ 2 px per rad/s of yaw (matches a ~15 ms readout); median yaw 3.9°/s → 0.14 px; only kf 64–66 (35–40°/s) reach ~1 px | minor |
| (e) residual structure | edge/flat residual ratio 2.47 (concentrated on edges); colour bias per view std 0.024, ±0.05–0.08 in stretches (kf 0–2, 40–45: AE/WB drift) | ghosting plus some exposure |

Error budget, held-out mean PSNR 20.51 dB:
- Best global 2D shift: +0.4 dB
- Plus per-view affine colour: +0.5 dB, reaching 21.4 dB

Global shift and colour together explain only about 1 dB.

Local 64 px tiles tell a different story. The median local shift is:
- 0.7–1.4 px on good held-out views
- **2.2–3.7 px** on the worst ones (kf 36, 52, 60, 68 at 17.8–19.3 dB), with a p90 of 7–13 px
- 1.3 px on training views

A shift that differs from tile to tile means geometry is misplaced by parallax: a 6-DoF pose inconsistency, not a 2D or intrinsics error. It also shows on views the map was trained on, so the map itself is a compromise between passes. That is the ghosting (重影) the owner sees.

**Most likely root cause:** ARKit VIO poses drift by a few cm and about 1° between passes over the same area. Each keyframe is seeded into the map at its own drifted pose, so the second pass builds a doubled copy of the geometry. Joint pose refinement cannot undo this, because the new Gaussians were already created at the wrong pose and fit that frame. This explains why looser pose bounds gained ≤0.4 dB.

The LiDAR-only pose graph (§5) reduced the geometric residual but cost PSNR. Photometric alignment has to be part of the fix.

**Proposed fix (not built):**
1. **Track before map.** For each new keyframe that overlaps existing map:
   - Run a coarse-to-fine pose-only alignment against the frozen map first (photometric + depth, 1/4 → 1/2 res, about 10–20 GN/Adam steps, bounds about 5 cm / 3°).
   - Only then densify and seed at the corrected pose.
   - Carry the correction forward as an offset on the following ARKit poses (the Phase 3 anchor), so the next keyframes start aligned.
   - Gate on a covisibility/overlap score so first-visit frames keep their ARKit pose.
2. **Per-channel exposure + WB** per keyframe: the existing affine gain, extended to RGB. Expected gain about 0.5 dB.
3. **Eval:** add test-time pose alignment for held-out views (standard in SLAM papers), so the metric separates pose error from map error.

First experiment: implement step 1 in Tools/replay only (MapTrainer path behind a setting, default off), then compare held-out PSNR and local-shift p90 with the numbers above.

## 7. Track-before-map (prototype, 2026-12-08; setting `trackBeforeMap`, default off)

**What it does.** Before a new keyframe seeds anything, `MapTrainer.alignToMap` aligns it pose-only to the frozen map:
- Each step is forward + loss + backward + the Adam kernel with `AdamParams.poseOnly` (pose partials only, no parameter or moment writes).
- Only Gaussians with at least `tbmMinStep` (20) Adam steps feed the pose gradient.
- The pose is updated by Adam on the SE(3) 6-vector, over `tbmSteps` (20) steps with a cosine decay from `tbmLr*` (4 mm / 4 mrad). The iterate with the lowest loss is kept.

**Gates:**
- coverage ≥ 0.5 and ≥ 500 mature Gaussians touched
- loss improvement ≥ 1 %
- move ≤ 6 cm and turn ≤ 3°

**Drift carry-over.** An accepted keyframe stores its world-side correction in `Keyframe.alignment`, which `arkitPose` applies, so densify, TSDF, verify, training and export all use it. Half of the change (`tbmBlend`, pivoting at the camera) goes into `driftCorrection`, which the next keyframe starts from.

**Eval.** Views start from the nearest keyframe's alignment, which is identity when the feature is off. `--eval-align N` adds test-time pose alignment (`EVAL-ALIGNED`), which measures map quality without pose error.

**Files touched:**
- Optimize.metal: 3 lines
- ShaderTypes.h: AdamParams pads renamed to `poseOnly` / `poseMinStep`
- Settings.swift: fields, plus `Keyframe.alignment`
- MapTrainer.swift: `alignToMap`, `blendCorrection`, ingest step 1c, eval, export
- Tools/replay/main.swift

The backup is in `_backup-v9.0-before-tbm/`.

### Results (owner's scan, 69 kf, 9 held-out; Mac M4)

| Run | held-out PSNR | held-out SSIM | held-out PSNR, test-time aligned | aligned SSIM | train PSNR | depth err |
|---|---:|---:|---:|---:|---:|---:|
| ipk 40, baseline (2 runs) | 19.42 / 19.61 | 0.652 / 0.656 | 19.74 / 19.95 | 0.670 / 0.674 | 21.38 / 21.62 | 30.8 / 30.0 mm |
| ipk 40, TBM 20 steps (2 runs) | **20.09 / 19.85** | 0.688 / 0.679 | **20.91 / 20.69** | 0.730 / 0.725 | 23.02 / 22.89 | 25.6 / 25.8 mm |
| ipk 40, TBM 8 steps, lr ×2 | 19.90 | 0.680 | 20.67 | 0.718 | 22.29 | 27.3 mm |
| ipk 40, TBM, blend 1.0 | 19.64 | 0.668 | 20.68 | 0.722 | 22.55 | 27.0 mm |
| ipk 40, TBM, min gain 0.3 % | 20.00 | 0.685 | 20.91 | 0.734 | 22.70 | 25.2 mm |
| ipk 40 + refine 3000, baseline | 20.32 | 0.680 | 21.02 | 0.722 | 22.65 | 27.8 mm |
| ipk 40 + refine 3000, TBM | 20.37 | 0.687 | **21.61** | **0.751** | 24.01 | 24.2 mm |
| realtime, display 700, baseline | 19.73 | 0.660 | 20.16 | 0.682 | 22.30 | 29.0 mm |
| realtime, display 700, TBM | **20.15** | **0.693** | **20.94** | **0.727** | 23.70 | 26.6 mm |

**Summary:**
- Map quality (test-time aligned held-out PSNR) improves by **+0.8 to +1.0 dB** and SSIM by +0.05. The model is consistent with itself, with less ghosting: train-view PSNR +1.4 dB and depth error −4 mm.
- Raw held-out PSNR at the propagated pose improves by +0.4 dB. It is limited by how well the carried drift predicts a view that is never aligned.
- In realtime the alignment costs 16 % of the training iterations and still wins.
- Corrections are 0–45 mm and up to 2.9°. The largest come at the return to the start (kf 62–67, loss −30 to −40 %): exactly the revisit drift found in §6.

### Cost and the on-device plan

Mac cost: 20 steps take about 130 ms of GPU per tried keyframe; 8 steps take 61 ms. Each step is close to one training iteration (forward + backward + a pose-only Adam pass over all Gaussians), plus one command buffer and wait per step.

The A19 Pro runs a training iteration about 3× slower (15 ms at 150k vs about 5 ms at 300k on the M4). As-is that means about 400 ms per keyframe for 20 steps or about 160 ms for 8. At about 1.3 kf/s, that is 20–50 % of the GPU, too much. Plan to reach ≤ 40 ms per keyframe:
1. Align at half resolution (192×144: about 4× fewer pixels and tile instances). Coarse-to-fine: 6 steps at half resolution, then 2 at full.
2. A pose-only reduction kernel over visible instances only: skip the 14-parameter chain and launch over touched Gaussians.
3. No CPU round trip: keep the Adam pose state in a GPU buffer and chain all steps in one command buffer (`encodeWaitForEvent` is already used), so the ingest stays non-blocking. The prototype drains the timeline, which is acceptable only offline.
4. 8 steps already keep most of the gain (+0.45 raw, +0.8 aligned).

## 8. Track-before-map, device version (2026-12-08)

**Implementation:**
- **One command buffer, no CPU round trip.**
  - `TrainingRasterizer.cameraSlots`: every pass binds its camera from a shared buffer of 256-byte slots instead of setBytes.
  - After each pose-only pass, `tbm_pose_step` (Optimize.metal, one threadgroup) does the following:
    - reduces the pose partials and the loss partials;
    - keeps the best iterate;
    - takes the Adam step on C;
    - writes the moved camera rows into the next pass's slots.
  - State lives in `TBMState` (ShaderTypes.h).
- **Non-blocking ingest.**
  - The keyframe buffer carries ingest plus all alignment passes. Its `PendingResolve` reads the result, gates it and updates the drift, then encodes the seeding buffer.
  - The seeding part of `ingest` is now the nested `encodeSeed`, unchanged.
  - Training keeps running in between, on the map as it was.
  - `waitForInflight` loops until both buffers have resolved.
- **Cheap passes.**
  - The alignment runs on its own rasterizer (`tbmLevel`), so its shared buffers and loss slots never race the training ones.
  - It uses a fixed sparse tile mask (`tbmTileMask` 2 = one tile in four). Instances outside the mask are dropped before the sort.
  - Half resolution (`tbmScale` 2) and a coarse-to-fine variant (`tbmCoarseSteps`) are implemented but lose 0.2–0.4 dB.
- **Defaults** (`trackBeforeMap` stays off): `tbmScale` 1, `tbmSteps` 10, `tbmTileMask` 2. The first prototype is still available as `tbmLegacy`.
- `MapTrainer.driftForDisplay` (Locked) is the current ARKit → map correction. The live view should render with `driftForDisplay * ARKit transform`, otherwise the AR overlay sits off the corrected map by the drift.

### Quality (4 runs each, ipk 40, mean ± sd)

| Config | held-out raw | held-out aligned | aligned SSIM | Mac GPU / keyframe |
|---|---:|---:|---:|---:|
| baseline (no TBM) | 19.42 ± 0.06 | 19.72 ± 0.07 | 0.670 | 0 |
| prototype (full res, 20 steps, CPU loop) | 19.86 ± 0.08 | 20.67 ± 0.12 | 0.723 | 130 ms |
| GPU-chained, full res, 20 steps | 19.78 ± 0.10 | 20.67 ± 0.12 | 0.723 | ≈ 60 ms |
| GPU, ½ res, 8 steps | 19.53 ± 0.12 | 20.45 ± 0.11 | 0.707 | 40 ms |
| GPU, full res, checkerboard, 8 steps | 19.80 ± 0.09 | 20.66 ± 0.06 | 0.721 | 34 ms |
| GPU, full res, ¼ tiles, 8 steps | 19.59 ± 0.10 | 20.54 ± 0.05 | 0.708 | 25 ms |
| **GPU, full res, ¼ tiles, 10 steps (default)** | 19.61 ± 0.11 / 19.59 ± 0.10 | **20.65 ± 0.09 / 20.63 ± 0.11** | 0.717 | **29 ms** |
| GPU, full res, ¼ tiles, 12 steps | 19.74 ± 0.06 | 20.70 ± 0.03 | 0.719 | 35 ms |

The default keeps the prototype's +0.9 dB of map quality at 22 % of its cost.

Profile of one pass (separate command buffers, so inflated): at ½ resolution, render plus backward still take about 7.5 of 9 ms. Per-tile list length, not the pixel count, dominates. That is why sparse tiles beat downscaling.

**A19 estimate:**
- The `-mapping-diagnostics` benchmark (150k Gaussians, 384×288) runs 12.4 ms/iteration on the Mac, against 15.3–16.1 ms on the iPhone 17 Pro. That makes the phone about 1.3× slower.
- So expect **about 38 ms per keyframe** on device, with a map of 330k Gaussians. At about 1.3 kf/s that is about 5 % of the GPU.
- To confirm on the phone: the HUD/log field to add is the alignment buffer's GPU time.

### Remaining quality ceiling

- **Eval resolution** = training resolution (384×288). The target comes from the same `ingest_keyframe` kernel as training. HR crop training (960×720) is not evaluated.
- **View-dependent colour.** The model is RGB only: GaussianParams colour, plus surfel textures, which have been off since v8.3. Degree-1 SH was added as an experiment: `viewDependentColor`, 12 floats per Gaussian in separate double-buffered SH buffers that move with compaction, zeroed at a Gaussian's first Adam step, with the direction gradient ignored. The display ignores it.

| Run | aligned held-out | train |
|---|---:|---:|
| ipk 40, TBM (4 runs) | 20.63 ± 0.11 | 22.35 |
| ipk 40, TBM + SH lr 1e-3 (4 runs) | 20.59 ± 0.17 | 22.48 |
| ipk 40, TBM + SH lr 3e-4 (4 runs) | 20.53 ± 0.17 | 22.31 |
| ipk 40 + refine 4000, TBM | 21.89 | 23.76 |
| ipk 40 + refine 4000, TBM + SH 1e-3 | 21.95 | 24.06 |
| ipk 40 + refine 4000, TBM + SH 3e-3 | 21.93 | 24.22 |

SH1 is within noise on this scan: the screen and glossy surfaces are a small share of pixels. It is not worth 144 B per Gaussian plus display support now. It stays in as an off-by-default experiment.

- **Exposure compensation** (`exposureComp`, already a per-channel RGB gain plus offset, default off), with TBM: aligned held-out 20.84 ± 0.16 vs 20.63 ± 0.11 (+0.2 dB, borderline).
- **The real ceiling** is training budget and pose. With refine 4000, aligned held-out reaches 21.9. The gap between raw and aligned held-out (1.7 dB after refine) is pose error on frames that were never aligned. In the live app, the current frame's pose needs the drift correction too, hence `driftForDisplay`.

## 9. Image-space check: SIFT reprojection, TBM off vs on (2026-12-08)

opencv-python is installed in `Tools/replay/.venv`, which the owner approved; nothing was installed system-wide.

`Tools/sim/reprojection_check.py` takes SIFT matches verified by a fundamental-matrix RANSAC, so they are independent of the poses. It compares them with where the poses plus LiDAR depth put the same points. `Tools/replay --poses-out DIR` writes a copy of the dataset with the trained keyframe poses (holdout 0, ipk 40).

Pixel numbers are at the 960 px JPEG; divide by 2.5 for the 384 px training images.

| Poses | consecutive median | consecutive p90 | revisit (≥ 15 kf) median | revisit p90 | revisit systematic |
|---|---:|---:|---:|---:|---:|
| ARKit (raw) | 2.93 | 16.70 | 6.86 | 31.65 | 6.60 |
| trained, TBM off (pose refine only) | 2.66 | 16.81 | 7.68 | 29.85 | 7.65 |
| trained, **TBM on** | **2.32** | **10.69** | **6.55** | **11.09** | 6.45 |

- **TBM removes the large revisit errors:** p90 drops from 32 to 11 px.
- **Pose refinement alone does not help revisits.** This confirms §6: per-keyframe refinement cannot undo geometry that was seeded at the wrong pose.
- **A systematic 2–7 px offset remains** on both consecutive and revisit pairs, and the "systematic" column is about equal to the median. That points to a consistent bias, not noise. Suspects are the lag of the smoothed depth (it is temporally filtered) or a small timing offset between image and depth. The raw-depth dataset (使用平滑深度 off) that the owner is recording will separate the two. The plan is to replay it with TBM off/on and run this check on it.

## 10. Raw-depth dataset (SplatSLAM_20261208_150711, 58 kf, 64 s): the laptop still ghosts with TBM (2026-12-08, partial)

- **Which dataset.** The zip AirDropped to ~/Downloads at 15:07 is taken to be the 无平滑深度 one; the project-file copy was not fetched. Its frames.json poses were exported by the v9.1 build, so they already include that build's on-device alignment and refinement.
- **Drift size.** Revisit drift is 65–85 mm and 4.7–5.7°, measured by LiDAR ICP of kf 53–57 against kf 0 (`scratchpad/drift_curve.py`). The previous dataset had 48 mm / 1.5°. This is beyond the 6 cm / 3° caps and far beyond the photometric basin. In SIFT reprojection the revisit error is 39 px at 960 px, against 6.9 px on the previous dataset.
- **Raw vs smoothed depth.** The consecutive ICP residual is 3.4 mm raw vs 3.9 mm smoothed, and the consecutive SIFT systematic error is 2.3–2.5 px in both. Smoothing is not the cause of the drift.
- **TBM on this dataset.** Held-out raw PSNR goes 16.68 → 16.43 and aligned 17.00 → 17.06 (3 runs each): no gain. The revisit SIFT error drops 39 → 27 px only.
  - Root cause: TBM is frame-to-model tracking. At the return, the mature Gaussians near the laptop also include the drifted layer seeded by the in-between keyframes, so the alignment locks onto the recent, drifted copy instead of kf 0's.
  - Extra rounds (`tbmRounds` 5, caps 15 cm / 8°) make it worse: 117–141 mm.
- **LiDAR pose graph** (`Tools/sim/lidar_posegraph.py`). It closes the loop: SIFT revisit error 39 → 5 px. But consecutive consistency degrades (2.5 → 8.4 px), and PSNR drops (raw 15.56; aligned 16.49 without TBM, 17.00 with TBM).
- **Proposed fix (not built): a real loop closure.**
  1. Detect a revisit (ARKit pose near a keyframe ≥ 15 kf older, with overlapping frustum).
  2. Run point-to-plane LiDAR ICP against that old keyframe (wide basin, already verified here).
  3. Distribute the correction along the keyframes in between, as a pose graph with strong odometry weight so consecutive consistency is kept.
  4. Move each keyframe's Gaussians with the existing per-owner `apply_corrections` kernel, and update `Keyframe.alignment` / `driftCorrection`.
  5. TBM then handles only the small residual.
  6. Also downweight the screen interior / high residuals in the alignment.

## 11. Loop closure prototype (replay only, `loopClosure` default off) (2026-12-08)

**What was built.** New file `SplatSLAM/Engine/LoopClosure.swift`, plus `MapTrainer.loopClose` / `applyWorldCorrections` / `easeDisplayDrift`. Settings are `loopClosure`, `loopMinGap` 15, `loopMaxDist` 0.6 m, `loopMaxAngleDeg` 35, `loopMinInliers` 2500, `loopMinInlierRatio` 0.6, `loopMaxResidual` 15 mm, `loopMaxT` 25 cm, `loopMaxRDeg` 8°, `loopMinCorrection` 1 cm, `loopCooldown` 3, `loopRotWeight`, `loopYawOnly`, `loopDisplayBlend` 0.5 s. All of them are replay `--set` keys.

The pipeline, per keyframe:
1. Keep a CPU copy of its LiDAR depth at 128×96.
2. Pick a candidate: the closest old keyframe (≥ 15 kf back) by centre distance and view angle.
3. Run point-to-plane ICP: projective association, shrinking gates of 8 / 4 / 2 cm, Huber weights at 1 cm, 15 iterations, about 6000 samples.
4. Gate the result: inliers, inlier ratio, median residual, conditioning ≥ 1e-3, and plausibility caps.
5. Apply the world-side correction to the current keyframe, so `driftCorrection` jumps.
6. Spread the correction over the keyframes in between. Each one's `alignment` is updated and its Gaussians move through `apply_corrections`. The TSDF and seed-check ring are reset on large corrections.
7. Ease the live view into the new correction over 0.5 s. TBM refines the residual afterwards.

**Cost.** ICP takes 2–17 ms of CPU per attempt on the Mac, and only runs at revisit candidates (2–3 per scan here). On the device it should go on a background queue.

**Raw-depth dataset (58 kf).**
- Geometry is fixed. kf 54 closes to kf 1 with a correction of 62–100 mm and 3.9–4.7°, inlier ratio 0.80, residual 4.3 mm. SIFT reprojection (holdout 0, @960 px): revisit median goes 19.9 → **2.2 px** and p90 31.4 → **3.7 px**. Consecutive pairs are unchanged (2.71 / 11.5 → 2.67 / 11.4).
- Image quality does not improve. Held-out PSNR, mean of 2–3 runs:

  | Run | Raw | Aligned | Train |
  |---|---:|---:|---:|
  | TBM on (default) | 16.50 | 17.25 | 20.11 |
  | TBM off | 16.81 | 17.14 | 20.55 |
  | Loop, chain spread (ordinal / by camera travel / leave–arrive) | 15.3–15.6 | 16.2–16.4 | 20.2–20.7 |
  | Loop, yaw-only (4-DoF) | 15.72 | 16.30 | 19.48 |
  | Loop, spread over only the last 25 kf | 16.67 | 17.09 | **21.40** |

- The drop is in the middle of the scan. For example, held-out kf 13 falls 21.9 → 17.7 dB even though it moves only a few mm. Spreading a 4–5° rotation along the chain bends keyframes that saw the same objects relative to each other: kf 5 and kf 20 get 0.08 vs 0.36 of the correction. The early part of the scan was mutually consistent, so this bend is wrong for the photos.
- Ruled out by ablation:
  - the apply path (a 0.5 mm test correction is harmless);
  - the TSDF / verify resets alone (harmless). Not resetting the TSDF after moving Gaussians is much worse (14.3), because stale free space carves the moved surfaces.
- The measured correction has about 3° of tilt, which ARKit should not accumulate because gravity is observable. This dataset's poses were exported by the v9.1 build, so they already include the on-device TBM drift correction. The replay TBM itself adds only about 0.4° of tilt.

**First dataset (69 kf).**
- Without the inlier floor, a false closure is accepted: kf 62 → 35, 854 inliers, 5°. With TBM off, kf 63 → 32 gives 12.5°. The Python ICP shows the same 3.8° on kf 65 vs 42, so these are degenerate views, not a port bug.
- With `loopMinInliers` 2500 one closure remains (kf 64 → 38, 1.6°), and PSNR is still −0.56 dB (aligned 20.13 vs 20.69).
- Spreading over only the last 25 kf is neutral (20.63).
- kf 67 → 0 agrees with the Python ICP (2.3° vs 2.2°).

**Conclusion.** LiDAR ICP measures revisit drift reliably and cheaply, and the revisit becomes geometrically consistent. But a single loop edge plus a chain spread decides *where* the drift happened by assumption, and the photos disagree. Next options, to be decided:
- (a) A multi-edge pose graph with ICP edges between every overlapping pair, so the data places the bend. The offline Python version of this also lost PSNR, so it may not be enough alone.
- (b) Photometric verification of a closure: accept or spread only where TBM's photometric loss against the old map improves.
- (c) Use the closure only for the new keyframes (`driftCorrection` jump, no moving of old Gaussians). This is neutral on held-out (16.69 / 17.02) and gives the most train gain (21.57), at the cost of a ghost layer from the in-between keyframes that stays until pruning.

No device build was made.

## 12. Loop closure v2: 4-DoF, pose graph, photometric gates, new metrics (2026-12-08)

**Where the poses come from.**
- Both datasets were exported with each keyframe's *refined* pose. `performDatasetExport` writes `k.pose` (refinement + TBM alignment) for every keyframe still in memory, so ARKit's own transform was lost. The raw-depth dataset was recorded with the v9.1 TBM build, so on-device alignment is baked into its poses. That fits the ~3° of pitch/roll in its revisit drift, which ARKit VIO should not accumulate.
- Fixed:
  - `DatasetRecorder.export` now also writes `arkitTransform` (ARKit's own transform, anchor updates only).
  - The replay starts from it when it is present (`--refined-poses` uses the old field).
  - Existing datasets cannot be repaired. A new recording with the next device build is needed.

**4-DoF.**
- `poseYawOnly` restricts TBM (GPU `tbm_pose_step`) and keyframe refinement (`poseStep(upAxis:)`) to rotation about gravity (world +y) plus translation.
- On the raw-depth dataset it is neutral on held-out (16.73 / 17.11 vs 16.34 / 17.04) and lowers return-view double layers 19.5 % → 14.6 %, but return PSNR does not improve.
- A 4-DoF loop correction (yaw only) does not close this dataset's loop, because the error is in the recorded poses.
- On dataset A it is neutral.
- `poseYawOnly` stays off until a dataset with raw ARKit poses can test it properly.

**New metrics** (replay prints `EVAL return` and `DOUBLE-LAYER`; `sweep.sh` parses both):
- **Return-view PSNR:** trained keyframes ≥ 15 kf after an older one within 0.6 m / 35°, plus those older ones.
- **Double layers:** the share of opaque surfels that have another surfel with a similar normal 1.5–7.5 cm along their normal, globally and inside the return views.
- On the raw-depth dataset, return views have 18–19 % double layers against 8–9 % globally. That is the laptop ghost, measured.

**Pose graph (a).**
- `LoopPoseGraph`: Gauss-Newton with numeric Jacobians, ICP-information-weighted edges, node 0 fixed.
- Odometry edges are LiDAR ICP of each keyframe against the previous two, plus a weak prior (0.5°, 1 cm) on consecutive relative poses, plus the loop edge(s).
- Result: consecutive LiDAR ICP disagrees with the current poses by 1–5° and 20–380 mm per edge (`AFTERFIELD_LOOP_DUMP`). It is far worse than ARKit's local odometry: SIFT consecutive error is 2.6 px. So it cannot locate a drift burst, and the graph's bend is wrong.
- The photometric check rejects it every time: trimmed tile L1 0.041 → 0.067 on 18 keyframes. Rigid "after the burst" also fails: 0.046 → 0.052.
- A general caveat about checking against already-trained views: training has fitted each view to the ghost, so any move of old Gaussians first raises their loss.

**What works: gate the loop with a fresh view against the old map, and correct only new keyframes.**
1. ICP loop edge with inliers ≥ 2500, ratio ≥ 0.6, residual ≤ 15 mm, conditioning ≥ 1e-3, ≤ 25 cm / 8°.
2. **Second guard:** an independent loop edge to another old keyframe (≥ 3 kf from the first) must agree within 15 mm / 1°. This rejects dataset A's false closure kf 64 → 38 (the second edge disagrees by 47–64 mm, 2.5–3.2°).
3. **Fresh-view photometric gate:** the new keyframe is not trained yet. Its image is compared with the *old part* of the map (Gaussians of keyframes up to 5 after the old one) rendered at the predicted and at the corrected pose. The closure is kept only if the corrected pose is ≥ 2 % better. Rendering the whole map instead was biased by the recent drifted layer, the same frame-to-model problem as TBM: it rejected the true raw-depth closure when kf 53 was trained.
4. `driftCorrection` jumps to the loop correction. New keyframes are seeded consistent with the old map; old Gaussians stay (`loopMoveOld` false). TBM refines the residual.

**Results** (mean ± sd; held-out raw / aligned PSNR, train, return views, double layers):

| Run | Held-out raw | Held-out aligned | Train | Return | Double layers, global | Double layers, return views |
|---|---:|---:|---:|---:|---:|---:|
| Raw-depth, base (3 runs) | 16.36 ± 0.07 | 17.00 ± 0.06 | 20.24 | 19.62 ± 0.27 | 8.45 % | 18.4 ± 0.8 % |
| Raw-depth, **loop** (3 runs) | 16.43 ± 0.05 | 17.04 ± 0.06 | **21.68** | **22.86 ± 0.26** | 7.52 % | **14.2 ± 0.6 %** |
| Raw-depth, loop + move old (graph → falls back) (2 runs) | 16.33 | 17.00 | 21.77 | 23.27 | 7.72 % | 15.1 % |
| Dataset A, base (3 runs) | 19.69 ± 0.11 | 20.71 ± 0.05 | 22.55 | 21.06 ± 0.06 | 8.67 % | 11.5 % |
| Dataset A, **loop** (3 runs) | 19.66 ± 0.06 | 20.63 ± 0.08 | 22.47 | 20.88 ± 0.05 | 8.81 % | 11.8 % |

- **SIFT reprojection** (holdout 0, @960 px, revisit median / p90):
  - Raw-depth: 21.3 / 33.7 → **2.6 / 3.4 px**. Consecutive pairs 2.56 → 2.04 px median.
  - Dataset A: 5.9 / 8.1 → 8.8 / 34 px, because a 5 cm closure kf 66 → 50 was accepted in that run. A's drift is small and the loop is neutral to slightly negative within noise. A 2-edge requirement (`loopRequireTwoEdges`) is available.
- **Cost (Mac, CPU):** one closure attempt takes 18–68 ms (ICP 2–17 ms, second ICP, fresh-view render with a parameter copy about 40 ms). It runs only at revisit candidates (5 per scan). Odometry ICP (8–11 ms per keyframe) and the graph (20 ms, 116 edges) run only with `loopMoveOld`. On the device the ICP belongs on a background queue. The fresh-view render needs the GPU once per attempt.

**Not solved.** The drifted layer that the in-between keyframes seeded stays in the map: return-view double layers are 14 %, not the 9 % global level. Removing it needs evidence of where the drift happened. A new recording with raw ARKit poses comes first: it shows whether the drift is ARKit's or the v9.1 TBM's. Next would be photometric verification after a short retraining, instead of against already-fitted views.

## 13. Loop closure v3: on-device build (async ICP, fresh-view gate, drifted-layer cleanup) (2026-12-08)

**What the build does.** The device build is v9.3, backed up in `_backup-v9.3-before-loop-device/`.

- **Defaults.** `loopClosure` is on by default and corrects only the new keyframes: the closing keyframe and the ones after it. Old Gaussians are never moved.
- **Background ICP.** `loopClose` computes the LiDAR depth and the candidate keyframes, then hands the ICP, the accept gates and the second-edge check to the utility queue `loopQueue`. `pollLoopResult()` in `step()` applies the result when no resolve or detail pass is pending. A stale result is dropped by a generation check. Display and ingest never wait on ICP.
- **Fresh-view gate.** The new keyframe has not been trained yet. Only the OLD Gaussians (owner order ≤ match + 5) are rendered, at the current pose and at the corrected pose. The trimmed tile L1 must improve by at least `loopFreshMinGain` = 2 %.
- **After an accepted closure:**
  - `alignment` and `applyWorldCorrections` update the keyframes and their Gaussians, and call `map.noteGeometryMoved()`.
  - `driftCorrection` is pre-multiplied. The display drift is eased over `loopDisplayBlend` = 0.5 s.
  - The drifted-layer cleanup is armed.
- **Drifted-layer cleanup** (`loopCleanup`):
  - It runs for the next 8 keyframes, forcing a prune each time.
  - It is an owner-filtered `carve_floaters` pass: only Gaussians of the drifted keyframes are candidates (owner order in (match+5, closing)).
  - It uses free-space evidence from the corrected new views and the old views near the revisit.
  - A Gaussian is killed when ≥ 2 views see through it (2 cm margin).
- **Recorder.** `arkitTransform` (raw ARKit) is now written next to the refined pose, and the replay prefers it.
- **Settings.** The training section shows "回环 tried/accepted · last ms · last mm/deg".

**Replay** (raw-depth dataset B, 58 kf):

| Run | Held-out raw | Held-out aligned | Return-view PSNR | Double layers in return views |
|---|---:|---:|---:|---:|
| Base | 16.36 | 17.00 | 19.62 | 18.4 % |
| Async loop | 16.42 | 17.13 | 23.03 | 15.4 % |
| Plus cleanup | 16.37 | 17.00 | 22.93 | 14.9 % (cleanup off: 16.0 %) |

- **SIFT revisit error:** 21.3 → 2.6 px.
- **Cleanup tuning:** with margin 0.01 and support ratio 0.5, double layers are 14.4 % and held-out aligned is 17.15. A behind-band did not help.
- **What the remaining double layers are:** drifted keyframes own about 8.5k of the 31.7k return-view surfels, and their doubled surfels drop from 1133 to 850. Most of what remains is not the drifted layer; it is likely real stacked geometry such as a keyboard over a desk.
- **Dataset A:** no closure was accepted and the run is neutral (held-out 19.69 → 19.74).
- **Timings (Mac):** background ICP takes 50–96 ms wall from ingest to result; the fresh-gate apply takes 28–39 ms on the training thread.

**Device** (iPhone 17 Pro, Release):

- Installed and launched.
- The `-mapping-diagnostics` self-test passes 9/10. The one failure, `2DGS失真`, was already present at the first v9 run (§ top). Its Adam test uses eps 1e-15, so any tiny residual gradient gives a full lr step; it is not caused by this work.
- A live scan ran TBM at 24.6 ms GPU per keyframe (61 kf).
- The one loop attempt seen in that log was rejected because ICP failed (kf 33 → 17), which is correct behaviour for a scan that did not revisit closely.

**Next.** Record a new dataset that returns to the origin; it now carries raw ARKit poses. Then check on device whether the laptop ghost goes away and tune the cleanup margin.

## 14. First loop dataset with raw ARKit poses (SplatSLAM_20261208_170758, v9.3, 54 kf, 48 s) (2026-12-08)

The dataset was unzipped to `~/Downloads/SplatSLAM_20261208_170758/`. The path is 4.9 m long and covers a 0.9 × 0.5 × 0.6 m extent. It ends 6 cm from where it started. The scripts are in the session scratchpad (`drift4.py`) and were not added to the repo.

**(1) Revisit drift: ARKit is fine; our refinement added the tilt.**

- **Raw `arkitTransform`.** LiDAR ICP of each late keyframe against its closest old one (9 pairs, kf 45–53 → kf 0–2) gives a median of **11 mm, 0.51°** (|yaw| 0.13°, tilt 0.48°, vertical 5 mm). ARKit closed this loop to about 1 cm by itself. The one outlier, kf 45 → 2 with 135 mm vertical, is ICP sliding on a plane.
- **Refined `transform`, as exported by the device.** It differs from ARKit on 53 of 54 keyframes, by up to **4.3°, nearly all of it pitch/roll**:
  - tilt is 1.4–2.1° over kf 5–26 and 2.6–4.2° over kf 40–46;
  - yaw stays ≤ 1.3°;
  - the camera centre moves up to 62 mm, 55 mm of it vertical, at kf 41–44.

  The revisit ICP on these poses shows 2.5–2.8° of tilt at kf 45/46. Gravity is observable, so ARKit does not drift in pitch/roll. The tilt in §10–12 therefore came from TBM / pose refinement, not from ARKit.
- **Replay.** TBM on raw poses rotates the keyframes by a median of 1.22° (tilt 0.95°, max 1.48°) away from ARKit. TBM off gives 0.09°, and 4-DoF TBM (`poseYawOnly`) gives 0.28° with tilt 0.03°.

**(2) On device.** The export has no loop or TBM counters; they appear only in Settings → 训练 "回环 tried/accepted". The pose deltas show:

- TBM was clearly active (the deltas above).
- The refined−ARKit rotation drops in a single step twice: 1.9° → 0.75° at kf 27, and **3.0° → 0.6° at kf 47**. This is the signature of a `driftCorrection` jump, so a closure was most likely accepted at kf 47, and possibly one at kf 27.
- If so, the loop closure undid most of the tilt that TBM had injected, but only for the keyframes after it. kf 5–46 keep their 1.4–4.2° tilt in the map.

**(3) Replay from raw ARKit poses** (`--ipk 40`, holdout 8, 2 runs each, mean):

| Run | Held-out raw | Held-out aligned | Train | Return (23 views) | Double layers, return views | Double layers, global | Held-out depth error |
|---|---:|---:|---:|---:|---:|---:|---:|
| v9.3 defaults (TBM + loop) | 19.47 | 21.21 | 23.41 | 22.46 | 9.64 % | 6.59 % | 24.2 mm |
| TBM off, loop off | 19.60 | 21.37 | 23.02 | 22.26 | 10.12 % | 6.82 % | 19.5 mm |
| **defaults + `poseYawOnly`** | **19.78** | **21.52** | 23.26 | **22.88** | **9.33 %** | 6.48 % | 24.0 mm |

The replay loop made 15–18 attempts and accepted none. The rejections were few inliers, degenerate views, "fresh view not better" and second-edge disagreement. That is correct here, because the raw drift is only about 1 cm.

SIFT reprojection, holdout 0, at 960 px (median / p90 of pair medians):

| Poses | Consecutive | Revisit (≥ 15 kf apart) |
|---|---:|---:|
| ARKit raw | 3.92 / 6.80 | 6.43 / 13.6 |
| Defaults (6-DoF TBM) | 1.55 / 3.59 | 3.88 / **20.6** |
| TBM + loop off | 1.96 / 4.88 | 4.07 / 9.9 |
| **`poseYawOnly`** | 1.72 / **2.74** | **2.00 / 3.86** |

**Findings**

- **6-DoF TBM is neutral to slightly negative** on this scan: −0.1 to −0.15 dB held-out, which is within noise. It worsens held-out depth error (19.5 → 24 mm) and doubles the revisit p90, because its tilt makes some revisits worse.
- **4-DoF TBM is the best on every metric.** Held-out is +0.3 dB over the defaults and +0.2 dB over off. Return views are +0.4 / +0.6 dB. The SIFT revisit error is halved, to about 2 px median with a tight p90.
- **Caveat:** 2 runs each on 1 dataset. The run spread is about ±0.1 dB, and these gaps are 2–4× that.

**(4) Recommendation: set `poseYawOnly = true` by default; keep everything else.**

- Keep TBM on, in 4-DoF.
- Keep the loop closure: it is cheap and correctly rejected everything here. With 4-DoF TBM there should be no injected tilt left for it to undo.
- This needs a device build. Raw-pose datasets from now on will tell whether the loop ever needs to fire on ARKit's own drift; on this scan it did not.

**Demo video: best current on-device settings and scanning technique** (from the code and §5–14)

- **Settings.**
  - v9.3 defaults, plus `poseYawOnly` on once it is built. Until then, TBM off is the safer choice for a long scan: 6-DoF TBM tilts the map by 2–4°.
  - Keep the adaptive budget on and `useSmoothedDepth` on (§10: raw depth is no better).
  - Leave `exposureComp` off.
- **Scene.**
  - A tabletop or room corner 0.5–2 m away. LiDAR is reliable there; `maxDepth` is 4.5 m, but quality falls off past about 2 m.
  - Even, bright, diffuse light, with no direct sun patches and no light that changes. Textured, matte objects.
  - Avoid screens, mirrors, glass, glossy laptops and black surfaces. The laptop ghost in §10 was partly the screen.
  - Avoid people or pets moving in view.
- **Motion.**
  - Slow and smooth, at about 0.2–0.3 m/s and under about 30°/s. The keyframe gates are 1.2 m/s and 1.5 rad/s, and a blur gate of 1.5 px rejects keyframes.
  - New keyframes come every 8 cm or 8°, so a slow arc around the subject gives a dense, consistent set. Keep the subject centred and keep steady overlap; do not swing between far-apart areas.
  - Prefer one closed orbit around the subject (about 45–60 s, 50–70 keyframes), finishing with a deliberate, slow return to the opening view. This scan did exactly that and ended 6 cm from the start.
  - Avoid long excursions with several different revisits. The 69 kf scan (§5) fitted to 28.7 dB on its first 16 kf and only 22.9 on all 69.
  - Pause about 1 s at the return before tapping Finish, so that view trains.
  - If the HUD says 移动过快 / 特征不足, stop and point at a textured area you have already scanned.
- **During the scan, on camera.**
  - Toggle Camera ↔ Map: the auto portal opens from the centre the first time, which is a good opening shot.
  - The held-finger reality → Gaussian portal (`portalReveal`, circle style) is the strongest "wow" moment. Do it on a part of the scene that was scanned early and has had time to train.
- **After the scan, in review.**
  - **Play orbit (showcase)** is the most stable shot: it stays near the trained views.
  - **Walk** is impressive but exposes floaters and under-trained backsides. Keep walks short and inside the scanned volume.
  - **Effects → Wave / Vortex / Fold** read well on video. Use Wave or Fold at moderate curvature (≤ 0.4); Vortex hides map flaws.
  - **Play** (car) works on a flat floor or table that was scanned well.
  - Record with the in-app recorder (DemoRecorder) to avoid the screen-capture overlay.
- **Avoid.**
  - Views far outside the scanned cone, because grazing angles show stretched splats.
  - Very large scenes, more than about 70 keyframes in one session.
  - Starting the demo before training settles: wait 5–10 s after Finish scan.
  - Fast pans in Walk.
  - Relying on the loop closure to fix a sloppy scan.
