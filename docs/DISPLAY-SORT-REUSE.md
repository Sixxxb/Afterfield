# v8.1 显示路径：复用排序 + 分块视锥剔除

## 改了什么

| 功能 | 做法 | 位置 |
|---|---|---|
| 复用排序 | 视角几乎没动时跳过 剔除+紧凑+基数排序，按上一帧排好的槽位顺序，只对这些槽位里的高斯用当前位姿重新投影（`SP_DISPLAY_INDEX_REORDER`），间接派发，线程数 = 上一帧可见数 | `DisplaySortReuse.swift`，`DisplayRenderer.encodeSplats`，`Display.metal` / `LegacyLive.metal` 预处理尾部 |
| 分块视锥剔除 | 每 256 个连续高斯一个世界坐标 AABB（中心 ± 3.5σ + 2 cm 余量），每帧 6 平面测试后只给存活块各派一个 256 线程组（`SP_DISPLAY_INDEX_CHUNKED`） | `display_chunk_bounds` / `display_chunk_cull`，`DisplayChunkBounds` |
| 地图几何版本号 | 剪枝压缩、清空、数量变少、锚点校正后 +1；追加高斯和 Adam 小步不变。复用和包围盒都按它失效 | `GaussianMap.geometryVersion` |
| 开关与指标 | 设置 → 显示 里两个开关；live-metrics 增加 `displayReuseFraction`、`displayVisibleChunks`、`displayChunks` | `Settings`，`LiveScanMetrics` |

## 复用帧的误差边界

复用帧里每个被画的面片都用**当前**位姿和**当前**参数投影，所以几何和颜色是准的。只有两类误差：

1. 混合顺序来自上次排序时的位姿。旋转 ≤ 0.75°、平移 ≤ 1 cm（且 ≤ 2% 场景距离）时，只有近乎共面的重叠面片可能换序。
2. 上次排序之后进入视野或新追加的面片暂时缺席。最多连续复用 2 帧，即至少 20 Hz 完整排序。

只在投影是 (位姿, 参数) 纯函数时复用：编辑、空间特效、Play、Echo 波纹、表面粒子高亮都强制完整排序。

## 需要真机调的猜测值

- `maxRotation 0.75°`、`maxTranslation 1 cm`、`maxConsecutive 2`（`DisplaySortReuse`）
- 包围盒余量 `padding 2 cm`、全量刷新间隔 `refreshEvery 30` 帧（`DisplayChunkBounds`）
- 侧平面像素余量 4 px（覆盖低通滤波半径 ≈ 2.4 px）

## 主机检查

`Tools/chunkcullcheck/check.sh`（已加入 `run_checks.sh`）：20 万高斯、300 个随机机位，复现 GPU 端的可见性判定（2DGS 面片和 EWA 两条路径），确认被剔除的块里没有任何可见高斯，包括位置漂移不超过余量的情况。

| 存储顺序 | 平均可见高斯 | 剔除后仍需预处理 |
|---|---:|---:|
| 当前追加顺序（按关键帧批次） | 12% | 81% |
| Morton 空间顺序 | 14% | 32% |

结论：按现在的追加顺序，每个块的包围盒接近一个关键帧的整个视锥，剔除只能去掉背后的区域。若在剪枝压缩时按 Morton 码重排，同样的剔除可少做约 2/3 的预处理。

## 训练侧

`backward_adam` 已经是稀疏的：`tilesTouched == 0` 的高斯在 `sp_adam_one` 第一行返回，参数、矩和纹理都不动，步数计数也是逐高斯的（SparseAdam 语义）。剩余开销只是 N 个线程各读 4 字节，压缩派发预计每次迭代省不到 0.1 ms，这一版没有改。

## 还没验证

Swift 部分没有在 Xcode 里编译过（主机是 Linux），Metal 只过了仓库自带的 clang 语法检查。真机耗时和画面需要实测。
