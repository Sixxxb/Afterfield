<div align="center">

<img src="media/icon.png" width="96" alt="Afterfield 应用图标">

# Afterfield

**完全在 iPhone 上运行的实时 3D 高斯泼溅（3DGS）SLAM。**

扫描房间，看着高斯地图随你的移动一点点长出来，然后走进你刚刚拍下的空间。<br>
跟踪、在线训练和渲染全部在手机上完成，不上传任何数据到服务器。

[![iOS 17+](https://img.shields.io/badge/iOS-17%2B-black?logo=apple)](#编译运行)
[![Swift](https://img.shields.io/badge/Swift-5-F05138?logo=swift&logoColor=white)](SplatSLAM/)
[![Metal](https://img.shields.io/badge/Metal-hand--written%20shaders-8A8A8A?logo=apple)](SplatSLAM/Shaders/)
[![LiDAR](https://img.shields.io/badge/requires-LiDAR-B7F34A)](#编译运行)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[**发布视频**](media/afterfield-keynote-16x9.mp4) · [竖屏 9:16 版](media/afterfield-keynote-9x16.mp4) · [结果](#结果) · [工作原理](#工作原理) · [编译运行](#编译运行) · [工程日志](docs/v9/PLAN.md) · [English](README.md)

https://github.com/user-attachments/assets/cecc2435-432f-4f9a-93a4-6c896832b834

</div>

<table>
<tr>
<td width="46%" align="center"><a href="https://sixxxb.github.io/Afterfield/compare/"><img src="media/camera-vs-3dgs-grid.jpg" width="100%" alt="同一次扫描的四个视角：每条分割线左边是 iPhone 相机，右边是同一位姿下的 Afterfield 3DGS 渲染"></a><br><sub><a href="https://sixxxb.github.io/Afterfield/compare/"><b>自己拖动滑块对比 →</b></a></sub></td>
<td>

**分割线左侧：** iPhone 相机画面。<br>
**右侧：** 同一位姿下渲染出的高斯地图。<br>
书桌、书架和衣柜，全部来自同一次扫描。

宿舍书桌的一次手持扫描，一镜到底：

- 58 秒，51 个关键帧，相机轨迹 4.6 米
- 188,866 个高斯，边扫边训练
- 对比相机画面 PSNR **23.2 dB** / SSIM **0.83**
- 渲染深度与 LiDAR 相差 **2.5 cm** 以内

[可拖动对比页](https://sixxxb.github.io/Afterfield/compare/) · [动态滑窗视频](media/camera-vs-3dgs.mp4) · [逐关键帧日志](media/eval-dorm-scan.txt)

</td>
</tr>
</table>

## 亮点

- **手机上的实时 3DGS 建图。** 每个新关键帧由 LiDAR 播种，经可微 Metal 光栅器训练，在你还在扫描时就以 60 Hz 显示出来。新高斯出现时会有一段短暂的"诞生"动画，让你看到地图正在哪里生长。
- **抗漂移的跟踪。** ARKit 提供视觉惯性位姿。Afterfield 再把每个关键帧对齐到地图上（4 自由度 track-before-map，保留 ARKit 的重力方向），并用 LiDAR 点到面 ICP 与旧关键帧做回环。回环必须先通过第二条边一致性检查和光度检查，才会被采纳。
- **现实 ↔ 高斯传送门。** 在相机画面上长按，就能打开一扇窗，看到与真实场景对齐的实时高斯地图。在空中画一个圈，会打开一道通往程序生成的 20 万高斯丛林的裂隙，它会固定在你的房间里。
- **走进去看。** *Orbit* 让相机绕着结果飞行，*Walk* 把手机变成相机，*Play* 让你在自己的书桌上开一辆玩具车。Wave、Fold、Vortex 特效会让真实表面弯曲变形。
- **开放格式。** 可导出标准 3DGS `.ply`，也可导出数据集（关键帧、LiDAR 深度、优化后与原始 ARKit 位姿），能直接在 gsplat、nerfstudio 或 Brush 中训练。

## 结果

所有数字都来自 iPhone 17 Pro 上的真实采集。日志和生成这些数字的脚本都在仓库里。

### 一次扫描，与相机画面对比

| | |
|---|---|
| 采集 | 手持，58 秒，轨迹 4.6 米，51 个关键帧，宿舍书桌，室内灯光 |
| 地图 | 188,866 个高斯 |
| 光度 | PSNR **23.2 dB**，SSIM **0.83**，960×720（训练视角，导出地图用 CPU 孪生版本重新渲染） |
| 几何 | 渲染深度 vs. LiDAR：平均绝对误差 **2.5 cm** |
| 位姿 | 优化后 vs. 原始 ARKit：中位数 **12 mm / 0.57°** |

<p align="center">
  <img src="media/camera-vs-3dgs.gif" width="36%" alt="遍历所有关键帧的滑窗：左边相机，右边 3DGS">
  <img src="media/trajectory-topdown.png" width="62%" alt="高斯地图俯视图，叠加 ARKit 与优化后的轨迹">
</p>

### 回环与位姿优化

在 Mac 上用真实引擎回放录制的扫描（[`Tools/replay`](Tools/replay/)），每第 8 个关键帧留出作为测试视角。完整表格见 [docs/v9/PLAN.md](docs/v9/PLAN.md) §13–14。

| 改动 | 指标 | 之前 | 之后 |
|---|---|---:|---:|
| LiDAR ICP 回环 | 重访旧区域视角的 PSNR | 19.62 dB | **22.93 dB** |
| | 这些视角中的双层表面比例 | 18.4 % | **14.9 %** |
| | 重访处 SIFT 重投影误差（中位数） | 21.3 px | **2.6 px** |
| 4 自由度代替 6 自由度 track-before-map | 留出视角 PSNR | 19.47 dB | **19.78 dB** |
| | 重访处 SIFT 误差（p90） | 20.6 px | **3.9 px** |

### 速度

| | |
|---|---|
| 训练一步 | 15 万高斯、384×288 下 **16.1 ms**（反向传播占 58 %，Adam 占 14 %） |
| Track-before-map | 设备上每个关键帧 **24.6 ms** GPU 时间 |
| 回环 ICP | 50–96 ms，在后台队列运行，从不占用渲染路径 |
| 实时显示 | 扫描时实际 **59.6 FPS**（13.6 万高斯，P95 帧间隔 17 ms） |
| 首帧地图 | 按下 *Start scan* 后 0.17 秒 |

训练和显示共用一块 GPU。自适应预算会把每秒中显示用不到的时间都交给训练，所以帧率稳定，地图也在持续学习。

**已知局限。** 屏幕、镜子、反光和黑色表面会模糊或缺失。相机没看到的区域会刻意留空。距离相机超过约 2 米，或扫描超过约 70 个关键帧时，质量会下降。

## 工作原理

```mermaid
flowchart LR
  A[ARKit 帧<br/>位姿 · RGB · LiDAR] --> B[关键帧筛选<br/>8 cm / 8° · 模糊检查]
  B --> T[Track-before-map<br/>4-DoF 光度对齐]
  T --> C[播种 + 增密<br/>体素哈希 · TSDF 雕刻]
  C --> D[在线训练<br/>分块光栅化 · RGB-D 损失 · 稀疏 Adam]
  D --> E[(高斯地图)]
  B -.-> L[回环<br/>LiDAR ICP · 第二条边 + 光度门限]
  L -. 位姿修正 .-> T
  E --> F[实时显示<br/>EWA 泼溅 · 基数排序 · 排序复用]
  F --> G[60 Hz MTKView]
  F -. GPU 负载决定训练预算 .-> D
```

| 阶段 | 做什么 | 代码 |
|---|---|---|
| 跟踪 | ARKit 视觉惯性位姿。每个关键帧只在偏航和平移上对齐到当前地图，保留 ARKit 的重力方向。 | `Engine/SLAMEngine.swift`、`Engine/MapTrainer.swift` |
| 回环 | 相机回到旧关键帧附近时，后台运行 LiDAR 点到面 ICP。只有第二个旧关键帧也认可、且修正后的视角渲染得更好，回环才会被采纳。它修正新关键帧，然后雕刻掉漂移的那一层。 | `Engine/LoopClosure.swift` |
| 建图 | 新高斯通过体素哈希由 LiDAR 播种，多视角检查和 TSDF 自由空间雕刻去除漂浮物。 | `Engine/MapTrainer.swift`、`Shaders/MapOps.metal`、`Engine/TSDFVolume.swift` |
| 优化 | 384×288 的可微分块光栅器，在独立队列上运行。光度 + 深度损失，稀疏 Adam 跳过未被触及的高斯。 | `Engine/TrainingRasterizer.swift`、`Shaders/Rasterize.metal`、`Shaders/Optimize.metal` |
| 显示 | 每帧投影、GPU 基数排序（相机小幅移动时复用）、扫描时用 EWA 泼溅；回看时用拟合四边形面元。 | `Engine/DisplayRenderer.swift`、`Engine/DisplaySortReuse.swift`、`Shaders/LegacyLive.metal`、`Shaders/Display.metal` |
| 特效 | 诞生动画、传送门、丛林裂隙、玩具车、表面特效 | `Engine/RevealEffects.swift`、`Engine/RiftPortal.swift`、`Engine/JungleScene.swift`、`Engine/Playground*.swift`、`Engine/SpatialFX.swift` |

## 技术栈

- **Swift + Metal，约 1.9 万行**（Swift 1.35 万行，Metal/C 头文件 5.4 千行）。训练、排序、渲染和特效全部是手写的 Metal 计算与渲染着色器。
- **只用 Apple 框架。** ARKit（位姿、LiDAR 深度、锚点）、Metal / MetalKit、SwiftUI、Vision（手势）、AVFoundation（录制、麦克风）、Core Image。没有任何第三方依赖。
- **同一套引擎跑在 Mac 上。** [`Tools/replay`](Tools/replay/) 把 App 自己的 `MapTrainer` 和着色器编译成 macOS 命令行工具，回放录制的扫描，输出留出视角 PSNR、SSIM、深度误差和耗时。App 里的每个默认参数都是这样选出来的。
- **CPU 孪生版本。** [`Tools/sim/splatsim.cpp`](Tools/sim/) 是后端的 C++/OpenMP 副本，与着色器共享逐高斯的数学（`Shaders/SplatMath.h`）。它可以重新渲染导出的地图，回放 ICL-NUIM、Redwood 或 App 导出的数据集。
- **主机端检查**：梯度、排序、EWA 投影和帧节奏的检查不需要手机就能运行（[`Tools/run_checks.sh`](Tools/run_checks.sh)）。

## 目录结构

```
SplatSLAM/
  App/        SwiftUI 界面、设置、手势、应用内录屏
  Engine/     SLAM 引擎：跟踪、回环、训练、显示、特效
  Shaders/    Metal 内核（光栅器、优化器、排序、TSDF、显示）+ 共享头文件
Tools/
  replay/     在录制的扫描上运行真实引擎（macOS）、评测脚本
  sim/        后端的 CPU 孪生版本
  democut/    生成本 README 媒体素材的脚本
  *check/     主机端单元检查
docs/         设计笔记和工程日志（v9/PLAN.md）
Demo/         上述数字背后的设备日志和截图
media/        README 媒体素材
```

## 编译运行

需要 Xcode 16 或更高版本，以及一台 iOS 17 或更高版本、**带 LiDAR** 的 iPhone 或 iPad Pro。不支持模拟器，因为 ARKit 深度需要真机硬件。

1. 打开 `Afterfield.xcodeproj`。
2. 在 *Signing & Capabilities* 中选择你自己的 Team，并修改 Bundle Identifier。
3. 在真机上编译运行。

用 XcodeGen 重新生成工程：`brew install xcodegen && xcodegen generate`。

**扫描建议。** 选择 0.5–2 米外的桌面或房间一角，光线均匀。慢慢移动（约 0.2–0.3 m/s），绕主体走一圈，回到起点结束。按下 *Finish scan* 后等几秒再开始浏览。

### 在 Mac 上评测

在设置里打开 *记录数据集*，扫描，然后点 *导出数据集*。之后：

```sh
bash Tools/replay/build.sh
AFTERFIELD_METALLIB=$PWD/Tools/replay/.build/replay.metallib \
  Tools/replay/.build/replay <dataset-dir> --holdout 8 --ipk 40   # 留出视角 PSNR / SSIM / 深度误差
bash Tools/run_checks.sh                                         # 梯度、排序和着色器检查
```

想用自己的扫描做出上面那样的相机 vs. 渲染滑窗，见 [`Tools/democut`](Tools/democut/README.md)。

## 路线图

- [x] iPhone 上的实时 3DGS 训练与显示
- [x] LiDAR 回环，4 自由度 track-before-map
- [x] 数据集录制 + Mac 回放，做客观评测
- [ ] 每个版本发布时附上留出视角评测结果
- [ ] 以关键帧为锚的子地图，让回环也能移动旧地图
- [ ] 显示 LOD 和 Morton 排序分块，支持超过 100 万高斯的场景
- [ ] 可选的云端精修，压缩后传回手机
- [ ] 开放词汇高亮：说出一个词，点亮对应的高斯

## 致谢

Afterfield 借鉴了 [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)（Kerbl 等，2023）、[2D Gaussian Splatting](https://surfsplatting.github.io/)（Huang 等，2024）、EWA splatting（Zwicker 等，2001），以及 [SplaTAM](https://spla-tam.github.io)、[MonoGS](https://github.com/muskie82/MonoGS)、[RTG-SLAM](https://github.com/MisEty/RTG-SLAM) 等高斯泼溅 SLAM 工作的思路。`Tools/depth-reference` 下归档的研究代码使用了 [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)（Apache-2.0），仓库中不包含其权重。

更早版本的技术记录见 [README-v7.md](README-v7.md)。

## 许可证

[MIT](LICENSE)
