# v8.4: scan fidelity (ceiling blotches, seams between scan passes, soft detail)

Base: v8.3 (texture removed, capacity 2M, cheap live view, v8.2 needle fixes). All of those are intact.
Backup of v8.3: `_backup-v8.3-before-v8.4/`. No git commit or push.

## Diagnosis (from code; not measured on a scan)

1. **Seeding was still tuned for textured surfels, so the map was too coarse once the texture was removed.**
   - In v7.0 three defaults were raised because the 4×4 texture would carry the fine detail:
     - finest voxel `voxelMin` 2.5 / 6 mm → 8 mm
     - flat planar surfaces get 2 extra voxel levels, i.e. 4× coarser (`MapOps.metal:458`)
     - detail seeds turned off (`detailSeeds = false`)
   - Example: a ceiling at 2.5 m was seeded on a 32 mm grid with σ ≈ 24 mm.
   - Without texture, each such surfel is one flat colour, which gives the blotchy ceiling and soft edges.
   - The map has no gradient-based split/clone. New detail only comes from re-seeding where the render is wrong, and that
     needed a mean colour error > 0.2 (`densifyColorErr`, set for 3DGS in v3.1). Blotches and soft edges are well below
     0.2, so they never re-seeded.
2. **Older regions stopped training, so they drift away from newer ones (seams).**
   - Sampling (`MapTrainer.sampleKeyframe`, ~888): 60 % goes to a burst on the newest 8 keyframes, then 50 % of the rest
     to the last 10. A region scanned a minute ago got roughly 20 % of the iterations.
   - HR (960×720) crop training only uses keyframes that keep an HR copy. That is the newest 100 on the 17 Pro (memory
     budget from the texture era). Older regions lost HR training and went softer than the region being scanned, so
     where an old and a new pass meet, two different sharpness/colour fits sit side by side.
   - Sparse tile training skips tiles below a 4 % mean error (`sparseTileError 0.04`), which is roughly the size of the
     visible steps.
3. **Exposure.**
   - AE/AWB are locked when mapping starts (`SLAMEngine.swift:252`, `ARSessionController.setExposureLocked`).
   - But `ARSessionController.depthPreferenceChanged()` re-runs the ARSession (`session.run`). That gives the camera
     back to auto exposure while mapping continues.
   - Per-keyframe exposure compensation (`exposureComp`) was off, so nothing absorbed such changes.
   - Lens shading/vignetting is corrected by the iPhone ISP before ARKit, so I found no evidence of a border vignetting
     problem.
4. **Ceiling-specific.**
   - Low texture and planar, so it got the coarsest level (item 1).
   - Exposure is metered when the scan starts. If you start facing a dim area, ceiling lights clip to white, and no
     setting can recover clipped pixels: start the scan facing a medium-brightness area.
   - LiDAR filters are not the cause. There is a low-confidence fallback with a flatness test, the multi-view check and
     TSDF carve only reject seeds in front of measured surfaces, and maxDepth is 4.5 m.

## Changes

| Change | Where | Default |
|---|---|---|
| Finest voxel | `Settings.swift:59` `voxelMin` | 8 → **5 mm** |
| Flat planar coarsening (new) | `Settings.swift:61` `flatPlanarCoarsen`, passed as `DensifyParams.pad0` (`ShaderTypes.h:309`, `MapTrainer.swift:676`), used in `MapOps.metal:458` | 2 → **1** level |
| Re-seed colour threshold | `Settings.swift:41` `densifyColorErr` | 0.2 → **0.12** |
| Detail seeds (HR-error seeds with multi-view check) | `Settings.swift:133` `detailSeeds` | off → **on** |
| Old-keyframe replay (new) | `Settings.swift:113` `kfReplayShare`; `MapTrainer.swift:893` | **0.3** of iterations on a uniformly random keyframe |
| HR keyframes kept (17 Pro) | `Settings.swift:215` `hrMaxKeyframes` | 100 → **240** (+~140 MB) |
| Sparse-training tile threshold | `Settings.swift:112` `sparseTileError` | 0.04 → **0.03** |
| Exposure compensation | `Settings.swift:167` `exposureComp` | off → **on** (≈ identity while the lock holds) |
| Re-lock exposure after a session re-run while mapping | `SLAMEngine.swift:328` | — |
| Settings UI | `SettingsView`: replay slider (优化); planar-coarsen stepper (加点); the "2DGS 默认" preset now uses 5 mm | — |

Example: the 2.5 m ceiling seeds on a 20 mm grid instead of 32 mm, and walls at 1.5 m on 10 mm instead of 32 mm.
Expect about 2-3× more Gaussians per room, still well under the 2M capacity.

Not changed:
- Training resolution 384×288. HR crops at 960×720 are 50 % of iterations, and a higher base resolution would cut the
  iteration rate.
- displayScale 0.6.
- No texture.

## Build / install

- Release build for device: **BUILD SUCCEEDED**.
- `Tools/metalcheck` fails on `Display.metal` (`simd_min` missing in the checker's stub header). That is pre-existing:
  the same line is in the v8.2 backup. The real Metal compiler builds it fine.
- **Install: done** (2026-12-08, after the phone was reconnected). App launched and was still running after 10 s.
  The built app is at `~/Library/Developer/Xcode/DerivedData/Afterfield-bklhtohkhknqciajrffislbhnxyj/Build/Products/Release-iphoneos/Afterfield.app`.
  Once the phone is unlocked and connected, install with:
  `xcrun devicectl device install app --device 00008150-0018399122C0401C <that path>`

## What to test

- Scan a room with one pass, then come back over an earlier area. Check that the ceiling is less blotchy and there is no
  seam where the two passes meet.
- Keep an eye on the Gaussian count (expect ~2-3× v8.3) and that the live view stays smooth.
- If it gets too heavy:
  - set 平坦平面加粗级数 back to 2
  - or set 最细体素 to 6-8 mm
- If seams remain, raise 旧关键帧回放比例 to 0.4-0.5.
- If detail seeds add sparkly grain, turn them off in the HR section.

## v8.4.1: sparkly grain along edges (user test, 494k splats)

**Symptom.** Rows of tiny bright and dark dots exactly along edges: keyboard keys, screen bezel, trackpad, desk edge.
They show in both the live view and the captured Gaussian view.

**Cause: the detail seeds re-enabled in v8.4.**
- `detail_seeds` (`MapOps.metal` ~836) adds seeds only where the HR crop error *and* the HR photo gradient are high.
  On these scenes those spots are high-contrast edges.
- Each seed has σ = `detailScale` 0.8 × HR pixel footprint on a 1.5 mm voxel grid. That is under one display pixel at
  displayScale 0.6.
- These sub-pixel splats alias, so they twinkle as the view moves. On the two sides of an edge they take the bright and
  the dark colour.

**Things checked and ruled out:**
- *Normal densify seeds:* at least `voxelMin` 5 mm × 0.75, i.e. ≥ ~2 training px even at 0.5 m, so not sub-pixel.
- *Display low-pass:* present in both renderers. The EWA live path adds 0.3 px² (`SplatMath.h` `sm_project_cov`); the
  surfel path uses `SP_LP_INV_VAR`.

**Fix.** `Settings.swift:133` sets `detailSeeds = false` again; it stays opt-in in the HR section. The rest of v8.4 is
unchanged.

**Backup and install.** The v8.4 state is backed up in `_backup-v8.4-before-v8.4.1/`. Release build succeeded; installed
on the iPhone 17 Pro and launched OK.

**Retest.** Start a *new* scan (or 重置). The dots already in the old map stay until it is reset.

## v8.4.2: colour casts and rectangular tint steps (user test)

**Symptom.** A towel close-up shows a straight vertical line and a straight horizontal line, aligned to the screen.
On one side of them the image is darker and greener than on the other.

**Cause: per-keyframe exposure compensation, turned on in v8.4.**
- Each keyframe's model is photo ≈ exp(a) · render + b, per colour channel.
  - a is clamped to ±1, so the gain can be anywhere from 0.37× to 2.7×; b to ±0.2.
  - Updated by a normalised Adam step, `lrA` 0.005 (`Settings.swift` `exposureStep`, `MapTrainer.swift` ~1017).
  - Only the first keyframe is fixed.
- With AE and AWB locked there is no real exposure difference to explain. So the gains just drift with gradient noise,
  each channel separately.
- The surfels that a keyframe mostly trains take on the inverse tint of that keyframe's gain. The tinted area ends at
  that keyframe's image border, which gives a straight, rectangular step and a green/grey colour cast.
- AE and white balance *are* both locked at scan start (`ARSessionController.setExposureLocked`: exposure mode
  locked/custom, `whiteBalanceMode = .locked`), and v8.4 re-locks them after a session re-run.

**Fix.** `exposureComp = false` again (`Settings.swift` ~168), the same as v7–v8.3.

**Backup and install.** The v8.4.1 state is backed up in `_backup-v8.4.1-before-v8.4.2/`. Release build succeeded;
installed on the iPhone 17 Pro and launched.

**Not changed yet:**
- *Black areas in the corridor shot:* in the live 高斯 (splat) view an unmapped area is shown black. The black bands
  along the door frame look like holes beside depth edges, where the flying-pixel / flatness filters keep LiDAR seeds
  out, rather than dark surfels. The black object at the bottom left is likely real.
- *Fine diagonal hatching on the floor:* most likely seed positions following the training-pixel grid (seeds are
  unprojected pixel centres) at a grazing angle.
- Both need a fresh scan to confirm before changing anything.

## v8.4.3: ghosting (doubled laptop bezel) and remaining straight seams

**Symptom.** After a fresh scan, the laptop bezel shows two copies 2-4 cm apart. A straight brightness step is still
visible along a beam in the ceiling shot, even with exposure compensation off.

**Causes**
1. **Keyframe pose refinement drifted without bound.**
   - `KeyframeRefine.poseStep` (`Settings.swift` ~415) takes a *normalised* Adam step of up to `poseLrT` 2e-4 m and
     `poseLrR` 2e-4 rad on each training iteration of a keyframe. There was no limit on the accumulated correction.
   - Over a few hundred iterations, noise alone can move a keyframe by centimetres. v8.4's 30 % old-keyframe replay
     gave old keyframes more of these steps.
   - A drifted keyframe's depth and colour loss pulls the surfels it trains toward a shifted copy, and its frustum
     edges show up as straight tint seams.
   - Gaussians are not moved with the corrected pose; only the ARAnchor corrections in `apply_corrections` move them.
2. **Colour-error seeding grew a second layer at misaligned edges.**
   - Where two passes are a few cm apart (ARKit drift or item 1), the colour error at edges is high. v8.4 lowered the
     trigger to 0.12, so seeding fired there more easily.
   - The seed goes on the LiDAR surface 2-4 cm from the existing one. That gap is inside the behind / in-front
     tolerances (5 cm / 8 %), so nothing rejects it, and the result is a doubled edge.

**Fixes (all in Settings)**

| Change | Where | Default |
|---|---|---|
| Bound on total pose correction (new) | `poseMaxT`, `poseMaxRDeg`; clamp in `poseStep` | 1 cm / 0.5° |
| Pose learning rates | `poseLrT`, `poseLrR` | 2e-4 → 1e-4 |
| Colour seeds need depth agreement (new) | `colorSeedDepthTol`, passed as `DensifyParams.pad2` (mm); check in `MapOps.metal` densify after `badColor` | 1.5 cm or 1 % of depth, whichever is larger |
| Old-keyframe replay share | `kfReplayShare` | 0.3 → 0.2 |
| Settings UI | sliders under pose refinement and under the colour-error threshold | — |

**Backup and install.** The v8.4.2 state is backed up in `_backup-v8.4.2-before-v8.4.3/`. Release build succeeded;
installed on the iPhone 17 Pro, launched and still running after 8 s.

**Not fixed by this:** if ARKit itself drifts by a few cm between passes (no loop closure), the old layer stays where it
was. The new rule only stops a second layer from growing next to it.

## v8.4.3 (cont.): grainy surfaces (user test)

**Symptom.** Walls and other flat surfaces look grainy and speckled, like noise, in both live and review views.

**Cause (from code; the Gaussian count was not measured).** v8.4 made seeding finer for every surface: a 5 mm finest
voxel, only 1 extra level on flat planar surfaces, and a 0.12 colour-error re-seed threshold. On flat walls and ceilings
that gives about 4× more, smaller surfels. Each one starts with its own noisy seed colour and gets few training
iterations, so neighbouring surfels keep different colours. The 0.12 threshold also fired on camera noise in dim rooms
and kept adding more of them.

**Fix (Settings; the v8.4.3 ghosting fixes are kept)**

| Change | Where | Default |
|---|---|---|
| Finest voxel | `voxelMin` | 5 → **6 mm** |
| Flat planar coarsening | `flatPlanarCoarsen` | 1 → **2** levels (as in v8.3) |
| Re-seed colour threshold | `densifyColorErr` | 0.12 → **0.15** |
| "2DGS 默认" preset | `SettingsView` | uses 6 mm |

Textured areas still seed at 6 mm (finer than v8.3's 8 mm); flat walls and ceilings go back to the v8.3 grid.

**Build and install.** Same v8.4.3 backup (`_backup-v8.4.2-before-v8.4.3/`). Release build succeeded; installed on the
iPhone 17 Pro and launched.

**Retest.** 重置 and scan again; the old map keeps its fine surfels. If detail is now too soft, lower 最细体素 to 5 mm or
set 平坦平面加粗级数 to 1.
