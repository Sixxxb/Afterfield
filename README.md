

https://github.com/user-attachments/assets/dae93087-018f-4dad-a199-45d784394971

<div align="center">

<img src="media/icon.png" width="96" alt="Afterfield app icon">

# Afterfield

**Real-time 3D Gaussian Splatting SLAM, fully on iPhone.**

Scan a room and watch the Gaussian map grow as you move. Then walk into the space you just captured.<br>
Tracking, online training and rendering all run on the phone. Nothing goes to a server.

[![iOS 17+](https://img.shields.io/badge/iOS-17%2B-black?logo=apple)](#build)
[![Swift](https://img.shields.io/badge/Swift-5-F05138?logo=swift&logoColor=white)](SplatSLAM/)
[![Metal](https://img.shields.io/badge/Metal-hand--written%20shaders-8A8A8A?logo=apple)](SplatSLAM/Shaders/)
[![LiDAR](https://img.shields.io/badge/requires-LiDAR-B7F34A)](#build)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[**Launch video**](media/afterfield-keynote-16x9.mp4) · [9:16 version](media/afterfield-keynote-9x16.mp4) · [Results](#results) · [How it works](#how-it-works) · [Build](#build) · [Engineering log](docs/v9/PLAN.md) · [中文](README.zh-CN.md)

<!-- Launch video: replace the poster below with a GitHub video attachment (drag media/afterfield-keynote-16x9.mp4 into the web editor) to play it inline. -->

https://github.com/user-attachments/assets/6a07c512-50b0-4753-a7f1-d9df3095c893

<a href="media/afterfield-keynote-16x9.mp4"><img src="media/launch-poster.jpg" width="720" alt="Afterfield launch video: click to play"></a>

</div>

<table>
<tr>
<td width="42%" align="center"><img src="media/camera-vs-3dgs.gif" width="100%" alt="Wipe slider: iPhone camera on the left, Afterfield 3DGS render on the right, same pose"></td>
<td>

**Left of the slider:** the iPhone camera.<br>
**Right:** the Gaussian map rendered from the same pose.

One handheld scan of a dorm desk, recorded in one take:

- 58 s, 51 keyframes, 4.6 m camera path
- 188,866 Gaussians, trained while scanning
- PSNR **23.2 dB** / SSIM **0.83** against the camera frames
- rendered depth within **2.5 cm** of LiDAR

[Full-resolution MP4](media/camera-vs-3dgs.mp4) · [per-keyframe log](media/eval-dorm-scan.txt)

</td>
</tr>
</table>

## Highlights

- **Live 3DGS mapping on a phone.** Each new keyframe is seeded from LiDAR, trained by a differentiable Metal rasterizer, and shown at 60 Hz while you are still scanning. New Gaussians pop in with a short birth animation, so you can see where the map is growing.
- **Drift-aware tracking.** ARKit gives the visual-inertial pose. Afterfield refines each keyframe against the map (4-DoF track-before-map, which keeps gravity from ARKit), and closes loops with LiDAR point-to-plane ICP against old keyframes. A closure must pass a second-edge check and a photometric check before it is applied.
- **Reality ↔ Gaussian portal.** Hold a finger on the camera view to open a window into the live map, aligned to the real scene. Draw a circle in the air to open a rift into a procedural 200k-Gaussian jungle that stays anchored in your room.
- **Step inside.** *Orbit* flies a camera around the result, *Walk* turns the phone into the camera, and *Play* lets you drive a toy car across your own desk. Wave, Fold and Vortex effects bend the real surfaces.
- **Open formats.** Export a standard 3DGS `.ply`, or a dataset (keyframes, LiDAR depth, refined and raw ARKit poses) that trains as-is in gsplat, nerfstudio or Brush.

## Results

All numbers come from real captures on an iPhone 17 Pro. Logs and the scripts that produced them are in the repo.

### One scan, checked against the camera

| | |
|---|---|
| Capture | Handheld, 58 s, 4.6 m path, 51 keyframes, dorm desk under room light |
| Map | 188,866 Gaussians |
| Photometric | PSNR **23.2 dB**, SSIM **0.83** at 960×720 (training views, exported map re-rendered with the CPU twin) |
| Geometry | Rendered depth vs. LiDAR: **2.5 cm** mean absolute error |
| Pose | Refined vs. raw ARKit: median **12 mm / 0.57°** |

<p align="center">
  <img src="media/real-vs-render.jpg" width="49%" alt="Camera keyframe next to the 3DGS render from the same pose">
  <img src="media/trajectory-topdown.png" width="49%" alt="Top-down view of the Gaussian map with ARKit and refined trajectories">
</p>

### Loop closure and pose refinement

Replays of recorded scans through the real engine on a Mac ([`Tools/replay`](Tools/replay/)). Every 8th keyframe is held out. Full tables are in [docs/v9/PLAN.md](docs/v9/PLAN.md) §13–14.

| Change | Metric | Before | After |
|---|---|---:|---:|
| LiDAR ICP loop closure | PSNR on views that revisit an earlier area | 19.62 dB | **22.93 dB** |
| | Double surfaces in those views | 18.4 % | **14.9 %** |
| | SIFT reprojection error at revisits (median) | 21.3 px | **2.6 px** |
| 4-DoF instead of 6-DoF track-before-map | Held-out PSNR | 19.47 dB | **19.78 dB** |
| | SIFT error at revisits (p90) | 20.6 px | **3.9 px** |

### Speed

| | |
|---|---|
| Training iteration | **16.1 ms** at 150k Gaussians, 384×288 (backward pass 58 %, Adam 14 %) |
| Track-before-map | **24.6 ms** GPU per keyframe on device |
| Loop-closure ICP | 50–96 ms, on a background queue, never on the render path |
| Live display | **59.6 FPS** delivered while scanning (136k Gaussians, P95 frame interval 17 ms) |
| First map on screen | 0.17 s after *Start scan* |

Training and display share one GPU. An adaptive budget gives training whatever time each second the display does not need, so the frame rate holds while the map keeps learning.

**Known limits.** Screens, mirrors, glossy and black surfaces stay blurry or go missing. Areas the camera never saw are left empty on purpose. Quality drops past about 2 m from the camera and in scans longer than about 70 keyframes.

## How it works

```mermaid
flowchart LR
  A[ARKit frame<br/>pose · RGB · LiDAR] --> B[Keyframe gate<br/>8 cm / 8° · blur check]
  B --> T[Track-before-map<br/>4-DoF photometric]
  T --> C[Seed + densify<br/>voxel hash · TSDF carve]
  C --> D[Online training<br/>tile raster · RGB-D loss · sparse Adam]
  D --> E[(Gaussian map)]
  B -.-> L[Loop closure<br/>LiDAR ICP · 2nd-edge + photometric gate]
  L -. pose correction .-> T
  E --> F[Live display<br/>EWA splats · radix sort · sort reuse]
  F --> G[60 Hz MTKView]
  F -. GPU load sets training budget .-> D
```

| Stage | What happens | Code |
|---|---|---|
| Tracking | ARKit visual-inertial pose. Each keyframe is aligned to the current map in yaw and translation only, so ARKit's gravity is kept. | `Engine/SLAMEngine.swift`, `Engine/MapTrainer.swift` |
| Loop closure | When the camera comes back near an old keyframe, LiDAR point-to-plane ICP runs in the background. A closure is accepted only if a second old keyframe agrees and the corrected view renders better. It corrects new keyframes, then carves away the drifted layer. | `Engine/LoopClosure.swift` |
| Mapping | New Gaussians are seeded from LiDAR through a voxel hash. Multi-view checks and TSDF free-space carving remove floaters. | `Engine/MapTrainer.swift`, `Shaders/MapOps.metal`, `Engine/TSDFVolume.swift` |
| Optimization | Differentiable tile rasterizer at 384×288 on its own queue. Photometric + depth loss, sparse Adam that skips untouched Gaussians. | `Engine/TrainingRasterizer.swift`, `Shaders/Rasterize.metal`, `Shaders/Optimize.metal` |
| Display | Per-frame projection, GPU radix sort (reused across small camera motions) and EWA splatting while scanning; fitted-quad surfels in review. | `Engine/DisplayRenderer.swift`, `Engine/DisplaySortReuse.swift`, `Shaders/LegacyLive.metal`, `Shaders/Display.metal` |
| Effects | Birth animation, portal, jungle rift, toy car, surface effects | `Engine/RevealEffects.swift`, `Engine/RiftPortal.swift`, `Engine/JungleScene.swift`, `Engine/Playground*.swift`, `Engine/SpatialFX.swift` |

## Tech stack

- **Swift + Metal, about 19k lines** (13.5k Swift, 5.4k Metal/C headers). Training, sorting, rendering and effects are hand-written Metal compute and render shaders.
- **Apple frameworks only.** ARKit (pose, LiDAR depth, anchors), Metal / MetalKit, SwiftUI, Vision (hand gestures), AVFoundation (recording, microphone), Core Image. No third-party packages.
- **Same engine on the Mac.** [`Tools/replay`](Tools/replay/) compiles the app's own `MapTrainer` and shaders into a macOS command-line tool that replays a recorded scan and reports held-out PSNR, SSIM, depth error and timings. Every default in the app was chosen this way.
- **CPU twin.** [`Tools/sim/splatsim.cpp`](Tools/sim/) is a C++/OpenMP copy of the back end that shares the per-Gaussian math with the shaders (`Shaders/SplatMath.h`). It re-renders exported maps and replays ICL-NUIM, Redwood or app datasets.
- **Host-side checks** for gradients, sorting, EWA projection and frame pacing run without a phone ([`Tools/run_checks.sh`](Tools/run_checks.sh)).

## Repository layout

```
SplatSLAM/
  App/        SwiftUI screens, settings, gestures, in-app recorder
  Engine/     SLAM engine: tracking, loop closure, training, display, effects
  Shaders/    Metal kernels (rasterizer, optimizer, sort, TSDF, display) + shared headers
Tools/
  replay/     run the real engine on a recorded scan (macOS), evaluation scripts
  sim/        CPU twin of the back end
  democut/    scripts that made the media in this README
  *check/     host-side unit checks
docs/         design notes and the engineering log (v9/PLAN.md)
Demo/         device logs and screenshots behind the numbers above
media/        README media
```

## Build

You need Xcode 16 or later and an iPhone or iPad Pro **with LiDAR** on iOS 17 or later. The simulator is not supported, because ARKit depth needs real hardware.

1. Open `Afterfield.xcodeproj`.
2. In *Signing & Capabilities*, choose your own Team and change the Bundle Identifier.
3. Build and run on the device.

To regenerate the project with XcodeGen: `brew install xcodegen && xcodegen generate`.

**Scanning tips.** A tabletop or room corner 0.5–2 m away, under even light. Move slowly (about 0.2–0.3 m/s) in one orbit around the subject and finish where you started. Wait a few seconds after *Finish scan* before exploring.

### Evaluate on a Mac

In Settings, turn on *记录数据集* (record dataset), scan, then tap *导出数据集* (export dataset). The settings screen is in Chinese for now. Then:

```sh
bash Tools/replay/build.sh
AFTERFIELD_METALLIB=$PWD/Tools/replay/.build/replay.metallib \
  Tools/replay/.build/replay <dataset-dir> --holdout 8 --ipk 40   # held-out PSNR / SSIM / depth error
bash Tools/run_checks.sh                                         # gradient, sort and shader checks
```

To make a camera-vs-render slider like the one above from your own scan, see [`Tools/democut`](Tools/democut/README.md).

## Roadmap

- [x] Live 3DGS training and display on iPhone
- [x] LiDAR loop closure, 4-DoF track-before-map
- [x] Dataset recorder and Mac replay for objective evaluation
- [ ] Held-out evaluation published with every release
- [ ] Keyframe-anchored submaps, so a loop closure can move the old map too
- [ ] Display LOD and Morton-ordered chunks for scenes beyond 1M Gaussians
- [ ] Optional cloud refinement, compressed and sent back to the phone
- [ ] Open-vocabulary highlighting: say a word, light up the matching Gaussians

## Acknowledgements

Afterfield builds on ideas from [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (Kerbl et al., 2023), [2D Gaussian Splatting](https://surfsplatting.github.io/) (Huang et al., 2024), EWA splatting (Zwicker et al., 2001), and Gaussian-splatting SLAM work including [SplaTAM](https://spla-tam.github.io), [MonoGS](https://github.com/muskie82/MonoGS) and [RTG-SLAM](https://github.com/MisEty/RTG-SLAM). Archived research code under `Tools/depth-reference` used [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Apache-2.0); its weights are not included.

## License

[MIT](LICENSE)
