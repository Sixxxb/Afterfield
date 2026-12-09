# v8.3 — surfel texture removed, cheaper display, needle gaps closed

Base: v8.2 (aniso cap, TSDF normal snap, grazing fade). All v8.2 changes are intact.
Backup of v8.2 before these edits: `_backup-v8.2-before-v8.3/`. No git commit or push.

## 1. Why the old "4-ok-version" was real-time with many Gaussians (and why it had floaters)

Old = `~/Downloads/SplatSLAM 4-ok-version/SplatSLAM`, new = this folder.

- **Cheap work per pixel.** The old display drew 3DGS ellipses as quads fitted to each ellipse. Each pixel ran one `exp()`
  (old `Shaders/Display.metal:35-57`; pixel shader ~108-115). v7–v8.2 instead intersected each pixel's ray with the
  surfel's plane and read 12 texture floats per pixel (`Display.metal` `splat_fragment`).
- **Box-shaped quads.** v7–v8.2 drew a box aligned to the screen around each surfel (`Display.metal` ~72-80). Thin
  diagonal surfels (needles) filled that box with expensive pixels that are later discarded.
- **Record size.** Old `DisplaySplat` was 48 B (old `ShaderTypes.h:208-212`); the new one is 96 B (`ShaderTypes.h:382-392`).
- **Pixel count.** displayScale was 0.5 in old `Settings.swift:92`; it is 0.6 now (1.44× pixels). Left at 0.6, because the
  user dislikes blur.
- **Not the cause:** training load. Old gpuBudget 0.7 vs new 0.5.
- **Floaters in the old version:**
  - `farFillDepth = 5.5` placed fake disks 5.5 m away wherever there was no LiDAR depth.
  - `densifyFallbackEdge = 0` seeded edge depth without a flatness check.
  - It had no flying-pixel filter, multi-view seed check or TSDF carve, and used thick 3D blobs with `initOpacity` 0.7.
  - v8.x keeps all of these guards.

## 2. Surfel texture removed (user decision)

Nothing allocates, trains or renders per-surfel textures any more, in any mode:

- `Engine/Settings.swift:148` — `useSurfelTex` is now a constant `false` (computed property), so `adamParams.lrTex = 0`.
- `App/SettingsView.swift` (~155-173) — texture toggle, texture learning-rate slider and "v7.0 / pure 2DGS" buttons
  replaced by one "2DGS 默认" button. Also removed the "auto light render" toggle, which now does nothing: live view
  always uses the light EWA path.
- `Engine/GaussianMap.swift:10, 35` — the texParams / texM / texV buffers (2 copies each) are 1-surfel placeholders,
  which saves 1152 B per surfel.
- `Engine/TrainingRasterizer.swift` init gets `texCapacity:` (default = capacity, so the self-tests still work);
  `Engine/MapTrainer.swift:137` and the reset rebuild pass `texCapacity: 0`, which saves 192 B per surfel of texGrad.
- Kernels that wrote textures no longer do (they would write out of bounds into the placeholders):
  - `Shaders/MapOps.metal:631` — densify
  - `Shaders/MapOps.metal:983` — detail seeds
  - `Shaders/MapOps.metal:768` — compact_scatter
- Every reader was already gated: training raster / backward / Adam by `cam.useTex = 0` and `lrTex = 0`, display by
  `fp.useTex = 0`.
- **Dead code left on purpose** (deleting it is risky and it costs nothing at runtime):
  - texture sampling in `Rasterize.metal` and `Display.metal`
  - the texture Adam block in `Optimize.metal`
  - seed-texture colour sampling in densify (it still sets the base colour)
  - the texture self-test in `MapTrainer` (it uses its own buffers)
- **Loading/export:** the app has no PLY import, and `PLYExporter` never wrote textures, so export is unchanged.

### Capacity (`Settings.swift` deviceDefaults ~197-212)

The removed texture data was ~1.35 KB per surfel. An untextured surfel is ~0.7 KB (map + Adam ×2, training projection,
display record + keys, voxel hash).

| Device | v8.2 (textured) | v8.3 |
|---|---|---|
| 12 GB (iPhone 17 Pro) | 750k (~1.5 GB) | **2,000,000** (~1.4 GB); maxTrainInstances 2.5M → 3M (+30 MB) |
| 8 GB | 400k | 1,100,000 |
| 6 GB | 200k | 550,000 |

## 3. Cheaper display

- **Live / cockpit view:** with textures off, the live view always uses the oriented-ellipse EWA path
  (`LiveRenderBudget.usesEllipses(texturesEnabled: false)`). That is the cheap path the user tested and liked.
- **Review (free view) fitted quad:** `Shaders/Display.metal:262` adds `sp_fitted_corner`, used by `splat_vertex` (also
  compiled into the Spatial Edit variant). The quad is the projected (±k, ±k) square of the surfel. Each edge is pushed out
  just far enough to hold the screen low-pass circle plus 1 px. The pixels kept are the same as with the screen box, but
  thin or diagonal surfels no longer shade their whole box. It falls back to the box near the camera (a corner's
  z < 0.25 × centre z) and for degenerate quads. `Engine/DisplayRenderer.swift:800` passes the target size
  (vertex buffer 2).

## 4. Needle gaps left after v8.2

- **Cockpit (Play) grazing fade.** The Play / live view uses `LegacyLive.metal` (EWA), which had no fade.
  - Added in `Shaders/LegacyLive.metal:50`, with its own setting `liveGrazingCos = 0.02` (`Settings.swift:187`; slider in
    Settings → 显示).
  - It is lower than the review value (`displayGrazingCos 0.06`) because the cockpit eye is ~6 cm above the floor. A
    correct floor is already at |cos| ≈ 0.06 about 1 m ahead, so 0.06 would fade the floor itself.
  - `DisplayRenderer` passes `liveGrazingCos` when rendering EWA and `displayGrazingCos` otherwise.
- **Seeds without a LiDAR normal** (depth edges, floor/wall creases, image border).
  - Before: identity rotation, i.e. a world-XY vertical disk, which is edge-on (a needle) from many views.
  - Now: a camera-facing disk, like far seeds. `Shaders/MapOps.metal:521`, flag `DensifyParams.pad1`
    (`ShaderTypes.h:310`), set at `MapTrainer.swift:675` from `seedFaceCamera = true` (`Settings.swift:55`; toggle in
    Settings → 显示).
  - Detail seeds (off by default) always get a normal from the render, so they are unchanged.
- **Still open:** absolute max scale is 1 m (`maxLogScale`, prune at 0.6 m); there is no split along a surfel's long axis.
  v8.2's aniso cap of 4 plus re-seeding cover most of it.

## New settings and defaults

| Setting | Default | Meaning |
|---|---|---|
| `useSurfelTex` | `false` (constant) | texture removed |
| `capacity` | 2,000,000 on 12 GB | see table above |
| `liveGrazingCos` | 0.02 | edge-on fade on the live / cockpit EWA path (0 = off) |
| `seedFaceCamera` | true | no-normal seeds face the camera |

## Build / install

- `xcodebuild -project Afterfield.xcodeproj -scheme Afterfield -configuration Release -destination 'generic/platform=iOS'`
  → **BUILD SUCCEEDED**.
- `Tools/metalcheck/check.sh`: all shaders ok.
- Installed on the iPhone 17 Pro with `xcrun devicectl device install app`. Launched it: the process was still running
  after 10 s, so allocating 2M surfels at startup is fine.
- Not tested yet: an actual scan, and whether frame rate holds at high counts on the phone.
