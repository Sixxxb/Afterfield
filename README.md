# Afterfield

**Real-time 3D Gaussian Splatting SLAM, fully on iPhone.** Watch a Gaussian map grow while you scan, then walk into the space you just captured. Capture, online optimization, rendering, free-viewpoint navigation and recording all run on the device, with no server.

[中文说明](README.zh-CN.md) · [Technical log (v7)](README-v7.md) · [Docs](docs/)

<!-- DEMO VIDEO: replace with a 15–30 s GIF or an uploaded MP4 (drag it into the GitHub README editor to get a URL) -->
<p align="center">
  <img src="Demo/Afterfield-Live-Map.png" width="23%" alt="Live Gaussian map while scanning">
  <img src="Demo/Afterfield-Desk-Review.png" width="23%" alt="Desk reconstruction review">
  <img src="Demo/Afterfield-Walk-iPhone.png" width="23%" alt="Free walk inside the map">
  <img src="Demo/Afterfield-Play-iPhone.png" width="23%" alt="Driving a toy car on the fresh map">
</p>

## Highlights

- **Online 3DGS mapping on a phone.** ARKit gives pose, intrinsics, RGB and LiDAR depth. A Metal tile rasterizer trains oriented Gaussian surfels (2D-Gaussian-style) with photometric + depth loss and sparse Adam while you scan, at 384×288.
- **60 FPS display of a growing map.** iPhone 17 Pro: 136,637 Gaussians built in 28.5 s, 692 training steps, **59.6 FPS delivered**, P95 frame interval 17 ms ([log](Demo/live-scan-baseline-60.jsonl)).
- **Two renderers sharing one live map.** A detailed per-pixel surfel renderer with a learned 4×4 texture per surfel, and a lightweight EWA splat path. The app switches to EWA when the detailed path uses more than about ¾ of the frame budget. M4, 320k Gaussians, 1206×2622: **7.70 ms vs 4.12 ms** median GPU time including sort.
- **Occlusion-aware texturing.** Every texel checks depth and visibility when it samples a keyframe, so table edges don't pick up wall colour.
- **Interact with the map you just built.** Echo (tap a surface to check multi-view coverage), spatial FX (Wave, Vortex, Fold, with clap detection), Play (drive a toy car on the reconstruction), Edit (select, move, duplicate, erase objects), relighting, waypoints, and Walk/Orbit navigation.
- **Standard export.** Export a standard 3DGS `.ply` or record H.264 video.
- **Reproducible off-device.** A CPU twin of the mapping back end (`Tools/sim/splatsim.cpp`) replays RGB-D datasets such as ICL-NUIM and Redwood, and also captures exported from the app. Host-side checks cover gradients, sorting, EWA projection, frame pacing and culling.

## Pipeline

```mermaid
flowchart LR
  A[ARKit frame<br/>pose · RGB · LiDAR] --> B[Keyframe select<br/>8 cm / 8°]
  B --> C[Ingest + densify<br/>voxel hash, TSDF carve]
  C --> D[Online training<br/>tile raster · loss · sparse Adam]
  D --> E[(Gaussian map<br/>surfels + 4×4 texels)]
  E --> F[Display<br/>preprocess · radix sort · blend]
  F --> G[60 Hz MTKView]
  A -. loop-closure anchors .-> E
  F -. display load sets training budget .-> D
```

| Stage | Where |
|---|---|
| Tracking and keyframes (ARKit pose; ARAnchor-based loop-closure correction) | `Engine/ARSessionController.swift`, `Engine/SLAMEngine.swift` |
| Mapping: ingest, densify, train, prune, on its own queue | `Engine/MapTrainer.swift`, `Shaders/MapOps.metal`, `Rasterize.metal`, `Optimize.metal` |
| Differentiable rasterizer (training) | `Engine/TrainingRasterizer.swift`, `Shaders/SplatMath.h` |
| Display (detailed surfel and EWA paths, GPU radix sort) | `Engine/DisplayRenderer.swift`, `Shaders/Display.metal`, `RadixSort.metal` |
| Training/display GPU budget | `Engine/LiveTrainingBudget.swift`, `LiveRenderBudget.swift` |
| Scene tools and FX | `Engine/SpatialFX.swift`, `SpatialEditSession.swift`, `Playground*.swift`, `SurfaceEcho.swift` |

About 15k lines of Swift and Metal. No third-party dependencies.

## Measured results

All numbers are from real runs. Logs are in [`Demo/`](Demo/).

| Run | Device | Result |
|---|---|---|
| Baseline live scan | iPhone 17 Pro, thermal *fair* | 28.45 s, 136,637 Gaussians, 692 iters, **59.61 FPS**, P95 17 ms, max 33 ms |
| Renderer A/B, fixed map | Apple M4, 320k Gaussians, 1206×2622 @ 65% | detailed 7.70 ms (P95 9.02); EWA 4.12 ms (P95 4.88) |
| Hot device, EWA path | iPhone 17 Pro, thermal *serious*, 30 Hz | 29.26 FPS, P95 50 ms, 2.6% intervals > 50 ms (vs 14.4% detailed-only) |
| Long scan | iPhone 17 Pro | 56.6 s, 311,842 Gaussians, first map visible at 0.17 s |

Known limits: reflective surfaces and thin edges can stay blurry or missing. Areas without observations are left empty on purpose. Image quality has only been compared on matched viewpoints, not across different scans.

### In progress (v8.1, not yet measured on device)

The on-device logs showed that online training nearly stops after about 17 s once the display load fills the GPU budget. v8.1 changes:
- a training floor that scales down with the real late-frame rate,
- an asynchronous trainer that chains command buffers with `MTLSharedEvent` instead of `waitUntilCompleted` ([docs/async-trainer](docs/async-trainer/README.md)),
- sort reuse for near-static views and 256-Gaussian chunk frustum culling ([docs/DISPLAY-SORT-REUSE.md](docs/DISPLAY-SORT-REUSE.md)).

## Build

Requirements: Xcode 16+, an iPhone or iPad **with LiDAR** on iOS 17+.

1. Open `Afterfield.xcodeproj`.
2. In *Signing & Capabilities*, pick your own Team and change the Bundle Identifier.
3. Run on the device. The simulator is not supported because ARKit with depth needs real hardware.

With older Xcode you can regenerate the project: `brew install xcodegen && xcodegen generate`.

### Host-side checks (macOS)

```sh
bash Tools/run_checks.sh            # Metal syntax, sort, gradients, chunk culling, ...
bash Tools/ewacheck/check.sh        # EWA projection regression
bash Tools/pacingcheck/check.sh     # training/display budget logic
```

See `Tools/sim/README.md` to replay RGB-D datasets through the CPU twin.

## Roadmap

- Measure v8.1 on device and publish before/after logs
- Morton re-ordering during prune compaction (host check: chunk culling keeps 32% of chunks instead of 81%)
- Feed-forward initialization (VGGT / DUSt3R-style) for faster cold start
- Higher-fidelity offline refinement, distilled back into the on-device map

## Acknowledgements

Built on ideas from [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (Kerbl et al., 2023), [2D Gaussian Splatting](https://surfsplatting.github.io/) (Huang et al., 2024), EWA splatting (Zwicker et al., 2001), and Gaussian-splatting SLAM work such as SplaTAM and MonoGS. Archived research code under `Tools/depth-reference` used [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Apache-2.0).

## License

[MIT](LICENSE)
