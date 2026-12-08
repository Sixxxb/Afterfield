# Afterfield

**Real-time 3D Gaussian Splatting SLAM, fully on iPhone.** Scan a room and watch a Gaussian map grow while you move. When you finish, walk into the space you just captured. Capture, online optimization and rendering all run on the phone. Nothing is sent to a server.

iOS 17+ · iPhone / iPad Pro with LiDAR · Swift + Metal · no third-party dependencies

[Demo video (9:16)](media/afterfield-demo-9x16.mp4) · [Technical walkthrough (16:9)](media/afterfield-tech-16x9.mp4) · [中文说明](README.zh-CN.md) · [Docs](docs/)

<p align="center">
  <img src="media/camera-vs-3dgs.gif" width="320" alt="Wipe slider: iPhone camera on the left, Afterfield 3DGS render on the right, same pose">
  <br>
  <sub>Left of the slider: the iPhone camera frame. Right: the Gaussian map rendered from the same pose. One 58 s handheld scan of a dorm room, 188,866 Gaussians. <a href="media/camera-vs-3dgs.mp4">MP4</a></sub>
</p>

## What it does

- **Live mapping.** Point the phone at a room and press *Start scan*. New Gaussians appear on screen while the map trains in the background.
- **Camera and map in one frame.** Hold a finger on the camera view to open a window into the live Gaussian map, aligned to the real scene. Draw a circle to open a rift into a procedural 200k-Gaussian jungle that stays anchored in the room.
- **Step inside.** *Orbit* flies a free camera around the result. *Walk* turns the phone into the camera. Waypoints bring you back to marked places.
- **Play with it.** Wave, Fold and Vortex effects act on real surfaces (clap to trigger a wave). *Play* lets you drive a toy car on your own desk. *Edit* selects, moves, duplicates and erases objects. *Light* relights the scene.
- **Take it with you.** Export a standard 3DGS `.ply`, or a COLMAP dataset with keyframes, LiDAR depth and poses that trains as-is in gsplat, nerfstudio or Brush.

## Results

Every number below comes from a real run. Logs and scripts are linked.

**One scan, checked against the camera** ([per-keyframe log](media/eval-dorm-scan.txt), [scripts](Tools/democut/))

| | |
|---|---|
| Scan | iPhone 17 Pro, handheld, 58 s, 4.6 m camera path, 51 keyframes |
| Map | 188,866 Gaussians |
| Photometric | PSNR **23.2 dB**, SSIM **0.83** at 960×720 against the camera frames (train views, exported map re-rendered with the CPU twin) |
| Geometry | Rendered depth vs. LiDAR: **2.5 cm** mean error |
| Pose refinement | Median 12 mm / 0.57° correction on top of ARKit |

<p align="center">
  <img src="media/real-vs-render.jpg" width="49%" alt="Camera keyframe next to the 3DGS render from the same pose">
  <img src="media/trajectory-topdown.png" width="49%" alt="Top-down view of the Gaussian map with ARKit and refined camera trajectories">
</p>

**Frame rate and renderer cost** (earlier builds, logs in [`Demo/`](Demo/))

| Run | Device | Result |
|---|---|---|
| Live scan | iPhone 17 Pro, thermal *fair* | 28.45 s, 136,637 Gaussians, 692 training steps, **59.61 FPS** delivered, P95 frame interval 17 ms |
| Renderer A/B, fixed map | Apple M4, 320k Gaussians, 1206×2622 | detailed surfels 7.70 ms vs. EWA 4.12 ms median GPU time, sort included |
| Hot device | iPhone 17 Pro, thermal *serious*, 30 Hz | EWA path 29.26 FPS, 2.6% of intervals > 50 ms (14.4% without it) |
| Long scan | iPhone 17 Pro | 56.6 s, 311,842 Gaussians, first map visible after 0.17 s |

Known limits: glossy surfaces, screens and thin edges can stay blurry or go missing. Areas the camera never saw are left empty on purpose.

## How it works

```mermaid
flowchart LR
  A[ARKit frame<br/>pose · RGB · LiDAR] --> B[Keyframe select]
  B --> C[Ingest + densify<br/>voxel hash · TSDF carve]
  C --> D[Online training<br/>tile raster · loss · sparse Adam]
  D --> E[(Gaussian map)]
  E --> F[Display<br/>preprocess · radix sort · blend]
  F --> G[60 Hz MTKView]
  B -. pose refine · loop closure .-> E
  F -. display load sets training budget .-> D
```

| Stage | What happens | Where |
|---|---|---|
| Tracking | ARKit visual-inertial pose, refined per keyframe against the map; ARAnchor-based loop-closure corrections | `Engine/ARSessionController.swift`, `Engine/SLAMEngine.swift` |
| Mapping | New Gaussians seeded from LiDAR through a voxel hash, multi-view checks and TSDF free-space carving remove floaters | `Engine/MapTrainer.swift`, `Shaders/MapOps.metal`, `Shaders/TSDF.metal` |
| Optimization | Differentiable tile rasterizer at 384×288 on its own queue, photometric + depth loss, sparse Adam | `Engine/TrainingRasterizer.swift`, `Shaders/Rasterize.metal`, `Shaders/Optimize.metal` |
| Display | Per-frame projection, GPU radix sort and alpha blending; EWA splats while scanning | `Engine/DisplayRenderer.swift`, `Shaders/Display.metal`, `Shaders/RadixSort.metal` |
| Budget | Training and display share one GPU; display cost decides how much training time each second gets | `Engine/LiveTrainingBudget.swift`, `Engine/LiveRenderBudget.swift` |
| Interaction | Effects, editing, toy car, waypoints, hand gestures | `Engine/SpatialFX.swift`, `Engine/SpatialEditSession.swift`, `Engine/Playground*.swift`, `App/HandGestureController.swift` |

## Tech stack

- **Swift + Metal**, about 15k lines. All GPU work (training, sorting, rendering, effects) is hand-written Metal compute and render shaders.
- **Apple frameworks only:** ARKit (pose, LiDAR depth), Metal / MetalKit, SwiftUI, Vision (hand gestures), AVFoundation (recording, microphone), Core Image. No third-party packages.
- **Off-device twin:** `Tools/sim/splatsim.cpp` is a C++/OpenMP copy of the mapping back end. It shares the per-Gaussian math with the Metal shaders (`Shaders/SplatMath.h`) and replays ICL-NUIM, Redwood or the app's own exports to measure PSNR, coverage and depth error.
- **Host-side checks:** gradient checks, sort, EWA projection, frame pacing and chunk culling run on a Mac without a phone (`Tools/run_checks.sh`).

## Build

Requirements: Xcode 16+, an iPhone or iPad **with LiDAR** on iOS 17+.

1. Open `Afterfield.xcodeproj`.
2. In *Signing & Capabilities*, choose your own Team and change the Bundle Identifier.
3. Run on the device. The simulator is not supported because ARKit depth needs real hardware.

With older Xcode you can regenerate the project: `brew install xcodegen && xcodegen generate`.

```sh
bash Tools/run_checks.sh            # Metal syntax, sort, gradients, chunk culling, ...
bash Tools/ewacheck/check.sh        # EWA projection regression
bash Tools/pacingcheck/check.sh     # training/display budget logic
```

To reproduce the comparison media from your own scan, see [`Tools/democut`](Tools/democut/README.md).

## Roadmap

- Held-out-view evaluation on device captures, published alongside each release
- Feed-forward initialization (VGGT / DUSt3R-style) for a faster cold start
- Higher-fidelity offline refinement in the cloud, compressed and sent back to the phone
- Open-vocabulary highlighting: say a word, light up the matching Gaussians

## Acknowledgements

Built on ideas from [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (Kerbl et al., 2023), [2D Gaussian Splatting](https://surfsplatting.github.io/) (Huang et al., 2024), EWA splatting (Zwicker et al., 2001), and Gaussian-splatting SLAM work such as [SplaTAM](https://spla-tam.github.io) and [MonoGS](https://github.com/muskie82/MonoGS). Archived research code under `Tools/depth-reference` used [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Apache-2.0).

## License

[MIT](LICENSE)
