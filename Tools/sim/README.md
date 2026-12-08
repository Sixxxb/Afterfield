# splatsim — 在电脑上复现手机建图（不用每次烧录）

`splatsim` 是 App 建图后端的 CPU 复刻：关键帧选择 → 训练分辨率采样 → 从关键帧渲染当前地图 → 加点（v2/v3 规则、
多级体素哈希、低置信度补点、远景补点）→ 持续训练（与 MapTrainer 相同的关键帧采样、tile 光栅前向/损失/无原子反向/
稀疏 Adam、随机背景、稀疏 tile 训练、LiDAR 遮挡剔除）→ 剪枝。每高斯的数学直接 `#include` App 里的
`SplatSLAM/Shaders/SplatMath.h`，逐像素循环、损失、Adam、加点与 Metal kernel 逐行对应（float 精度）。

它能告诉你手机 HUD 看不到的东西：训练视角和**未参与训练的视角**的 PSNR（含 640×480 原分辨率）、覆盖率、
深度误差、高斯数、tile 实例数、每 tile 实例分布、以及 GPU 工作量模型（像素×高斯求值次数、SIMD 归约次数）。
它**不能**测 GPU 速度（Metal 专属问题仍要看 App 里的“基准 / 剖析”）。

## 编译

```bash
# Linux
c++ -O3 -march=native -fopenmp -std=c++17 splatsim.cpp -o splatsim
# macOS（Apple clang 无 OpenMP 时单线程也能跑；brew install libomp 后可加 -Xpreprocessor -fopenmp -lomp）
clang++ -O3 -std=c++17 splatsim.cpp -o splatsim
```

## 数据

`prepare_dataset.py` 把 RGB-D 序列转成模拟器格式，并把深度模拟成 ARKit LiDAR（256×192、边缘混合深度、
边缘低置信度、噪声 σ = 3 mm + 0.4%·深度）：

```bash
# Augmented ICL-NUIM living room 1（合成，类 Replica），Open3D 托管在 GitHub：
R=https://github.com/isl-org/open3d_downloads/releases/download
mkdir -p icl && cd icl
curl -LO $R/augmented-icl-nuim/livingroom1-color.zip
curl -LO $R/augmented-icl-nuim/livingroom1-depth-clean.zip
curl -LO $R/augmented-icl-nuim/livingroom1-traj.txt
unzip -jq livingroom1-color.zip && unzip -jq livingroom1-depth-clean.zip && cd ..   # icl/00000.jpg + 00000.png …
python3 prepare_dataset.py icl icl out/icl_lr1 --count 900       # 轨迹默认读 icl/livingroom1-traj.txt

# Stanford Lounge（真实 Kinect 手持，类 ScanNet），1.8 GB：
curl -LO $R/20220301-data/LoungeRGBDImages.zip && unzip -q LoungeRGBDImages.zip -d lounge   # color/ depth/ lounge_trajectory.log
python3 prepare_dataset.py redwood lounge out/lounge --count 900
# App 导出的扫描（设置 → 数据集 → 导出数据集，zip 解压后）：真实 iPhone LiDAR + ARKit 位姿
python3 prepare_dataset.py splatslam <解压目录> out/myscan --count 2000
```

## 运行

```bash
./splatsim out/icl_lr1 --frames 200 --ipk 10                    # v3 加点 + 稠密训练，每个关键帧 10 次迭代
./splatsim out/icl_lr1 --frames 200 --app --ipk 40              # App v3.2 默认（补点 + 随机背景 + 稀疏 tile 训练 + 颜色加点阈值 0.2 + 浮空点清除）
./splatsim out/icl_lr1 --frames 200 --app40 --ipk 40            # App v4.0 默认（再加：6 mm / 不透明度 0.3 种子、新点多视角校验、TSDF 清除）
./splatsim out/icl_lr1 --frames 200 --app --ipk 40 --refine 600 --dump img   # 加“暂停后精修”，并保存对比图
./splatsim out/myscan --ply map.ply --eval-only                 # 手机导出的地图在它自己的关键帧上渲染得怎样
./splatsim --help
```

新功能在仿真器里默认是**关**的（方便做对照实验），`--app` 一次打开 App 的默认组合，后面再写的选项可以覆盖它。
App 按时间预算训练、仿真器按“每关键帧迭代数”训练：稀疏训练每次迭代约是稠密的 1/4，所以和稠密 `--ipk 10`
比较时，稀疏要用 `--ipk 40` 才是同样的总工作量（看输出里的 `WORK` 行）。

输出里 `EVAL` 一行是结论：`train views`（关键帧视角）、`held-out`（未参与训练的帧）、`covered`（只算地图覆盖到的像素）、
`@640x480`（原分辨率）。`WORK` 一行是每次迭代的工作量（tile 实例、前向 lane×实例、反向 SIMD-group 归约）。

App 导出的数据集里每一帧都是关键帧，没有留出帧：`EVAL` 行只给关键帧视角（以及 `@640x480` 原分辨率），
`--dump` 保存的是几个关键帧视角的对比图。要有留出视角，加 `--holdout-every 5`（每 5 帧留 1 帧不训练）。

原分辨率那一栏还给 `SSIM` 和 `detail`：detail = 渲染图的拉普拉斯能量 / 照片的拉普拉斯能量（覆盖区），
1.0 表示和照片一样多的细节，越小越糊。PSNR 对模糊不敏感（位姿有误差时，糊的图 PSNR 反而高），比较“细腻度”要看这两项。

`FLOAT` 一行是浮空点普查：对每个高斯，在（最多 80 个）关键帧里看它是否明显悬在 LiDAR 表面前方（自由空间），
满足“至少 2 个视角在自由空间、且多于在表面上的视角数的 2 倍”就算浮空点，并按来源（LiDAR / 低置信度兜底 / 远景）
和加点原因（未观测 / 表面在后 / 颜色 / 表面在前）分类。`--carve 16` 在每次裁剪时用同样的检测删掉浮空点（App 默认开），
`--infront 1` 在“地图表面在 LiDAR 前面”的像素补上真实表面，删掉浮空点后不留洞（App 默认开）。

### 位姿一致性

```bash
python3 pose_consistency.py <解压后的导出目录>
```

用 LiDAR 深度把关键帧 i 投到关键帧 j，比较深度，并用点到面 ICP 估计两帧之间还差多少刚体修正，
分“相邻关键帧”和“隔 15 帧以上的回访”两组统计，并换算成训练图上的像素数。ICP 在平面上会沿面滑动，
这个数偏大。更直接的是 `python3 reprojection_check.py <导出目录>`（需要 `pip install opencv-python`）：
SIFT 匹配点与“ARKit 位姿 + LiDAR 深度”预测位置之间的像素误差，就是多视角训练时会被平均成模糊的错位量。

## 拿手机数据来定位问题

1. 在 App 里扫一段（设置里“记录数据集”默认开），点 **导出 COLMAP 数据集**，把 zip 发到电脑。
2. `prepare_dataset.py splatslam` 转换，再 `splatsim <out> --ply map.ply --eval-only`：
   - 如果手机地图在模拟器里也渲染得差 → 加点/训练逻辑的问题，可以直接在模拟器里调；
   - 如果模拟器里重新建图（不带 `--ply`）质量正常、而手机地图差 → 手机上某个 GPU kernel 的问题。

## v4.0 加点研究用的选项和指标

`--app`（= `--app32`）是 v3.2 的默认组合，仍是正式基线；`--app40` 是 v4.0 的默认组合，等价于
`--app --voxel 6 --opacity 0.3 --verify 4 --verify-fallback 1 --tsdf 1 --tsdf-seed 0 --tsdf-depth-target 0 --tsdf-carve 0.8 --tsdf-carve-weight 3`。

| 选项 | 作用 |
|---|---|
| `--voxel MM --opacity X` | 最细体素和新高斯初始不透明度（v3.2：2.5 / 0.7；v4.0：6 / 0.3） |
| `--verify N` | 新种子投到最近 N 帧 LiDAR 上：在某一帧“看穿了的空间”里（比 3×3 邻域所有深度都近 1.5 cm + 1%·z），且反对的帧比支持的多，就不生成（= App 的 densify_from_depth 校验）；`--verify-fallback 1` 低置信度兜底点也校验；`--verify-defer 1` 没有任何帧能确认的种子推迟（只适合连续帧数据，见下） |
| `--tsdf 1 --tsdf-seed 0 --tsdf-depth-target 0 --tsdf-carve 0.8` | TSDF 只负责删点：每次裁剪删掉中心落在融合自由空间（tsdf > 0.8 μ、权重 ≥ `--tsdf-carve-weight`）里的高斯（= App 的 tsdf_carve）；`--tsdf 1` 单独用是旧的“TSDF 接管加点和深度监督”方案（消融 A1–A3） |
| `--surfel 1`、`--surfel-gate 1` | Surfel 方案的 C / D（按格子聚合 LiDAR 点、一格一个高斯，或按格子的多视角数做门控）：只有关键帧的数据上太稀，留作对照 |
| `--adc 1` | 3DGS 式按平均屏幕梯度分裂/克隆（实验 E） |
| `--seed N` | 随机数种子：同一配置换种子重跑，估计“跑一次”的波动（用户扫描上 PSNR 约 ±0.15 dB、SSIM ±0.005） |
| `--save-ply FILE` | 保存最终地图（App 的 PLY 格式），之后可以 `--ply FILE --eval-only` 用新指标重新评估 |

新增指标：
- `EVAL` 行的 `detail (kept K grain G)`：在半分辨率上把渲染图的拉普拉斯分成“和照片的拉普拉斯对得上的部分”
  （kept = 回归系数，1 = 照片的高频细节全在）和“剩下的部分”（grain = 残差能量 / 照片高频能量）。grain 就是
  颗粒感：许多小高斯各自贴一个像素、深度又不一致时产生的、照片里没有的高频。`fg-float` = 渲染表面比高置信度
  LiDAR 近 5 cm 以上的像素比例（前景悬浮），`flat-depth` = 无纹理区域的深度误差。
- `ACCURACY` 行：每个高斯中心到最近 LiDAR 点（所有帧，中/高置信度、非边缘，5 mm 下采样）的距离分位数、
  >1/2/5 cm 的比例（含按不透明度加权），按来源（LiDAR 种子 / 兜底种子）分开统计。
- `MAPSTATS` 行：三轴尺度 P10/50/90、孤立高斯比例、扁平高斯的法线误差（相对所有帧的参考 TSDF）。
- `VERIFY` / `TSDF` / `SURFEL` / `ADC` 行：各机制拒绝/删除/生成了多少。

只有关键帧的数据（App 导出的扫描）不能回放 App 在关键帧之间的 LiDAR 帧；凡是依赖“多帧观测同一处”的门控
（`--surfel-gate`、`--verify-defer`）在这种数据上会推迟大部分种子，要在连续帧数据（ICL、Lounge）上验证。

`python3 lidar_consistency.py out/myscan`（读 prepare_dataset.py 的输出）检查 LiDAR 本身：相邻关键帧的 LiDAR
按 ARKit 位姿互投后的深度差（含整帧偏移），以及只用 LiDAR 做 ICP 时它“要求”的位姿修正。


### v5.0：显示分辨率下的细节（`--app50`）

`--app50` = `--app40 --mixed-filter 2 --fallback-edge 0.05 --hr 960x720 --hr-share 0.5 --hr-depthw 0.1 --detail 400 --pose-refine 1 --pose-crop 1 --pose-lr 2e-4,2e-4`。

| 选项 | 作用 |
|---|---|
| `--hr WxH --hr-share S` | 关键帧另存 W×H 副本；比例 S 的迭代训练副本里一个训练分辨率大小的窗口（窗口中心按 32×32 HR 格子的误差抽样），光栅大小不变（= App 的 HR 裁剪） |
| `--hr-keep N` | 只有最新 N 个关键帧保留 HR 副本 |
| `--hr-depthw W` | 裁剪迭代的深度损失权重（LiDAR 只有 256×192，在 960×720 上是块状的最近邻放大；整图迭代仍用 `--depthw`） |
| `--detail N`、`--detail-every K`、`--detail-err E`、`--detail-tex T` | 细节点：每个关键帧每 K 次裁剪，在误差 > E、照片梯度 > T、alpha > 0.9 的像素的渲染表面上放小高斯（每 4×4 像素最多一个，每次最多 N 个，1.5 mm 体素去重；= App 的 detail_seeds） |
| `--pose-refine 1 --pose-crop 1` | 关键帧位姿精修（相机侧 6 自由度 Adam），裁剪迭代也给位姿梯度 |
| `--mixed-filter R`、`--fallback-edge F` | 飞点过滤（(2R+1)² 邻域有深度跳变且样本在两侧之间就不加点）、兜底点 3×3 平坦要求 |
| `--exposure 1` | 每关键帧曝光补偿 exp(a)·I + b |
| `--adc-abs 1` | 分裂/克隆用 AbsGS 式的绝对值梯度（tile 粒度） |
| `--mask-quantile Q` | 相对 tile 阈值：误差高于本关键帧 Q 分位的 tile 才训练 |
| `--lr-decay T,F`、`--blur-gate R` | 按高斯 Adam 步数衰减位置/尺度学习率；比相邻 ±3 关键帧最清楚的一帧模糊太多（拉普拉斯方差 < R 倍）的关键帧颜色权重降到 0.2（都没有收益，留作对照） |

数据集目录里如果有 `intrinsics.txt`（每帧一行 fx fy cx cy，OpenCV 约定），就按帧用内参（ARKit 的 fx 随自动对焦变化可达 1.5%）；
`prepare_dataset.py splatslam` 从 v5 导出的 frames.json 或 COLMAP 的 cameras.txt 生成它。`SINGLE_K=1` 忽略它。

环境变量：`TRAIN_FULL=1` 额外报告训练视角在评估分辨率下的指标（`TRAINFULL` 行，“对着一处看”时用户看到的就是它）；
`EVAL_PERVIEW=1` 打印每个训练/留出视角的数字；`EVAL_ALIGN_FULL=N` 在 `--eval-align` 之后再在评估分辨率下对齐 N 步。
