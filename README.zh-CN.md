# AFTERFIELD

在 iPhone 上看见高斯地图随着扫描长出来，再走进刚拍下的空间。采集、优化、漫游和录屏都在设备上完成。

[打开 Xcode 工程](Afterfield.xcodeproj) · [扫描时点选](Demo/Afterfield-Echo-Live.png) · [第二个角度确认](Demo/Afterfield-Echo-Confirmed.png) · [纯渲染扫描真机截图](Demo/Afterfield-Live-Map.png) · [新版桌面重建](Demo/Afterfield-Desk-Review.png) · [真机漫游起点](Demo/Afterfield-Walk-iPhone.png) · [移动后的同一份地图](Demo/Afterfield-Walk-room.png) · [Apple 接口调研与实验](docs/APPLE-SPATIAL.md) · [v7 技术记录](README-v7.md)

## 场景工具

扫描时可打开 **Play**，在新建的高斯地图上投放和驾驶微型车。完成扫描后，通过 **Edit** 选取、移动、旋转、复制或擦除物体，通过 **Light** 切换暖阳、夜景或手电。[操作与测试](docs/SCENE-TOOLS.md)

## 空间交互

开始扫描后，点底部的 **Effects** 打开空间特效。扫描时直接与正在生成的地图互动；完成扫描后，在高斯漫游视角也可以使用同一组控件。

| 模式 | 操作与反馈 |
|---|---|
| **Normal** | 显示原始地图。扫描时点选桌沿可用 Echo 检查覆盖。 |
| **Wave** | 轻点画面，或在首次选中时允许麦克风并拍手。青色波前和紫色尾缘从镜头前方 30 cm 向外掠过实物表面。最多叠加四道波。切出该模式会释放麦克风。 |
| **Vortex** | 按住想扭曲的位置约 0.35 秒，旋涡会在手指下逐渐收紧。松手后场景回弹。扫描时用当前 LiDAR 定位，漫游时用虚拟视线寻找已观测的最近表面，缺少深度时取视线前方 1.2 m。 |
| **Fold** | 面向房间深处切入，前方 1 m 以外的地面、桌面或墙体逐渐上卷。曲率滑条范围为 0–0.65，折线留在选中时的世界位置，可以绕过去看。 |

隐藏界面后仍能轻点发波或按住开漩涡。录屏沿用原有的无声视频输出。麦克风用于计算声音瞬态，导出的 PLY 保留扫描几何。[真机扫描中的三个效果](Demo/Afterfield-Spatial-FX-iPhone.png) · [同机位四种模式的 Metal 对照](Demo/Afterfield-Spatial-FX-Metal.png) · [实现和性能记录](docs/SPATIAL-FX.md)

## 扫描、标点、漫游

| 想做什么 | 操作 |
|---|---|
| 看着地图长出来 | 竖持带 LiDAR 的 iPhone，点 **Start scan**。扫描直接进入 **Live Gaussian Map**，新建面片直接显示重建颜色。缺少观测的位置保留背景。点 **Camera** 看实拍与测点，点 **Map** 回到建图。 |
| 检查桌沿是否还需要补扫 | 扫描时直接点纯高斯地图上的桌沿。Echo 在实测的三维位置发出短暂波纹，根据最近 16 张带原始 LiDAR 深度的关键帧检查这个位置。只有一个机位时，沿桌沿横移几步，将目标保持在镜头里；8 秒内测到第二个角度会再次亮起。两条视线须至少相差 8°。 |
| 标记一处地点 | 扫描时把画面中心对准能测到深度的表面，点 **⋯ → Mark center as place**。路标显示地点编号和到表面的距离，目标离开画面时有方向箭头。一次扫描最多八处。 |
| 自由漫游 | 点 **Finish scan** 后停在纯高斯视角，点 **Play orbit** 才开始绕拍。**Orbit** 模式下单指绕物旋转，双指平移，捏合调远近，双指扭转可扶正画面。点 **Walk** 后转动手机就能看向其他方向，保留手势移动到的位置。双指仍可平移、前进、后退或扭转。点菜单里的 **Level horizon** 一键扶正，双击画面回到手机当前取景位置。 |
| 回到已拍过的视角 | 点 **⋯ → Places → Place 1** 等已标地点，虚拟相机会回到标记时的取景位置。路标随本次地图保留，清除或结束 App 进程会丢失。 |
| 打开表面粒子和手势 | 在浏览时通过 **⋯ → Surface lights** 点亮面片，或打开 **Palm controls orbit**。将张开的手掌在后置镜头前停约一秒，触发绕拍播放/暂停，放下后可再次触发。点击画面隐藏或恢复控件。 |
| 保存视频或模型 | 右上圆形录屏键录制无声 H.264 MP4，**⋯ → Share recording** 分享。**Export 3D model** 导出标准 3DGS PLY，包含高斯基色、位置、尺度、旋转和透明度。App 内的局部纹理和灯效可以用录屏保留。 |

## 实时显示

纯地图扫描从第一张建图画面开始使用和回看相同的逐像素面片投影及 4×4 局部纹理。屏幕按 60 Hz 请求刷新，默认内部线性渲染比例为 0.60。若详细绘制持续占用超过约四分之三的显示帧预算，本次扫描会切换到 4-ok 来源的轻量 EWA，下一次扫描再从详细纹理开始。Play 的实时视角沿用轻量 EWA。两条路径共享同一张在线地图。实际送屏和相机观测频率分别记录。[扫描和回看同机位对照](Demo/live-texture-ab.png) · [纹理与耗时数据](Demo/live-texture-ab.json)

M4 同图对照用了 32 万个高斯、相同位姿、1206×2622 的目标画幅。在 65% 内部线性比例下，详细面片与轻量椭圆的 GPU 中位耗时分别为 **7.70 和 4.12 ms**，P95 为 **9.02 和 4.88 ms**，包含排序和合成。iPhone 上的跟踪、在线训练和热状态需要另行实测。

## 成像与画质

ARKit 提供位姿、相机内参、RGB 图、LiDAR 深度和置信度。Metal 光栅器使用有方向的高斯面片，计算视线与面片的交点，并用关键帧在线优化每个面片的 4×4 局部颜色纹理。每个纹素投影取色时都会检查深度和遮挡，避免桌子边缘串入后面墙面的颜色。

默认从每个 ARFrame 读取 RGB、内参、位姿和平滑 LiDAR，缺少平滑深度时回退到该帧的原始测量。恢复 v7 的 8 mm 最细体素，普通面片最小切向标准差为 6 mm。无观测远景和默认平滑链路的缺测位置留空。薄边、反光和未覆盖区域仍可能缺失。

整帧在线训练为 384×288。960×720 亮度与色度副本来自同一帧同一次曝光，用于训练 384×288 局部窗口。扫描链路已移除独立高清曝光、模型推理等待、预测几何和模型选区训练。旧模型和研究用 Swift 实现归档于 `Tools/depth-reference`。

## 本轮基线验证

iPhone 17 Pro 在 28.45 秒内建出 136,637 个高斯并执行 692 次训练。实际送屏 59.61 FPS，P95 间隔 17 ms，最长 33.34 ms。全程系统热状态为 fair。回看中部分反光物和物体边缘仍有模糊。[逐秒实测](Demo/live-scan-baseline-60.jsonl) · [本轮真机回看](Demo/Afterfield-baseline-review.png)

[固定地图与真机验收报告](docs/BASELINE.md) · [两个机位对照图](Demo/render-baseline-fixed-view.png) · [固定地图像素差](Demo/render-baseline-fixed-view.json)

## 之前版本的真机记录

iPhone 17 Pro 在系统报告严重热状态时做了两次纯地图扫描，均选择 30 Hz。以下帧间隔取自 Metal 实际送屏回调。两次手持取景及地图覆盖不同。

| 热机扫描 | 时长 / 地图面片数 | 实际平均 FPS | 帧间隔 P95 | 超过 50 ms 的间隔 |
|---|---|---:|---:|---:|
| 仅详细面片 | 29.40 秒 / 120,741 | 26.19 | 67 ms | 111 / 769（14.4%） |
| 启用轻量椭圆 | 27.17 秒 / 116,649 | 29.26 | 50 ms | 21 / 794（2.6%） |

两轮均关闭自动高清取帧和 Core ML。轻量扫描中，首个采样在 0.25 秒已可见地图，19 个关键帧、308 次训练更新；10 次 Echo 检查取得可靠深度，一次在后续移动中确认第二个角度。默认相机格式为 1920×1440、60 Hz，这段热机扫描实际收到约 29.7 个正常跟踪的相机帧/秒。机内渲染比例为屏幕宽高的约七成。最慢一次送屏间隔为 70.85 ms。[实际送屏帧率与地图规模曲线](Demo/live-frame-pacing.png) · [详细绘制实测](Demo/live-scan-thermal-detail.jsonl) · [轻量绘制实测](Demo/live-scan-ewa.jsonl) · [真机界面](Demo/Afterfield-Echo-Live.png)

短暂冷却后，系统仍处于严重热状态。另一次轻量扫描持续 20.20 秒，共 137,243 个高斯、592 帧，平均 29.30 FPS，P95 仍为 50 ms。超过 50 ms 的间隔有 11 / 591 个。[热机复测](Demo/live-scan-ewa-repeat.jsonl)

停止相机和应用约 3 分 10 秒后再次启动，系统全程仍报告严重热状态。期间实际送屏 549 帧 / 18.59 秒（29.53 FPS），建成 87,589 个高斯，12 次点选取得有效深度，3 次由后续机位自动确认第二个角度。此次测试仍属于热机结果，常温下持续 60 FPS 还缺真机验证。[复测原始记录](Demo/live-scan-after-cooldown.jsonl) · [确认时真机截图](Demo/Afterfield-Echo-Confirmed.png)

### 历史对照


- **上一版开启深度预测和自动高清曝光的真机实测**。iPhone 17 Pro 对桌面扫描 23.11 秒，实际显示 658 帧（28.47 FPS），首次看到地图的采样在 0.25 秒。28 个关键帧生成 128,679 个高斯面片，8 张独立曝光的 4032×3024 照片进入建图。内部线性渲染比例中位为 88.0%，最低为 68.8%。16 次预测及时返回，6 帧可供几何校验，改写位置数为 0，9 次高清纹理更新实际使用了模型选中的轮廓。设备在测试中处于轻度热状态。[桌面回看截图](Demo/Afterfield-Desk-Review.png) · [逐秒统计](Demo/live-scan-final.jsonl)
- 这次桌面扫描共取得 12 个同机位画质样本。视野覆盖率的中位数为 96.2%，最低仅 22.0%；已覆盖区域的 PSNR 中位数为 18.34 dB，RGB 绝对误差中位数为 0.090（取值范围 0–1）。两次手机扫描的场景、时长、轨迹和地图大小均不同，不能据此计算同场景画质提升幅度。
- 第一轮纯高斯扫描在 iPhone 17 Pro 上持续 56.61 秒。Metal 实际显示 1,629 帧，平均 28.78 FPS；启动后首次采样在 0.17 秒时已可见地图。累计 55 个关键帧、311,842 个高斯，自动接受 15 张 4032×3024 图像。40 次预测及时交给建图，14 个关键帧通过几何标定与条件检查，最终由模型改写距离的新增高斯数为 **0**。原先的自适应显示策略在这段扫描中的线性分辨率比例中位为 48.4%。[实际扫描画面](Demo/Afterfield-Live-Map.png) · [逐秒统计](Demo/live-scan-first-pass.jsonl)
- iPhone 17 Pro 已安装并打开 Release 版。在一份包含 292,218 个高斯面片的重建上，核对了 Walk 界面，并通过拖动和缩放观察到视角变化。两张真机截图展示同一地图。截图也能看到尚未覆盖的黑边和模糊区域。[漫游起点](Demo/Afterfield-Walk-iPhone.png) · [移动后的视角](Demo/Afterfield-Walk-room.png)
- 同一输入的 Mac Metal 回归中，在 384×288 合成场景的 3,072 条缺深度射线中，2,832 条恢复到了距真值 2.5 厘米以内。原算法在这些射线上恢复到正确位置的数量为 0。无视差、遮挡、深度跳变或互相矛盾的历史测量会阻止补洞。这个比例仅衡量受控测试场景。
- M4 上以 1179×2556 画幅检查了扫描点层的遮挡、画面旋转和零深度输入，5,632 个候选点的独立点层耗时中位数为 0.42 毫秒。地点回访误差和高清帧的清晰度收益仍待同轨迹对照。手势分类已经用真实手势照片在 Mac 的 Vision 框架上验证。
- 漫游已在真机操作。手掌控制和地点回访精度尚未逐项验收。

## 构建与复现

打开 Afterfield.xcodeproj，选择 Afterfield 和一台带 LiDAR 的 iOS 17 或更新版本真机。换用其他开发者账号时，在 Signing & Capabilities 选择自己的 Team 和可用的 Bundle Identifier。

```sh
bash Tools/run_checks.sh
bash Tools/ewacheck/check.sh
bash Tools/spatialfxcheck/check-state.sh
bash Tools/spatialfxcheck/check.sh
bash Tools/capturecheck/check.sh
bash Tools/spatialeditcheck/check.sh
bash Tools/playgroundcheck/check.sh
bash Tools/echocheck/check-display.sh
bash Tools/pacingcheck/check.sh
bash Tools/pacingcheck/check-display.sh
bash Tools/texelseedcheck/check.sh ../SplatSLAM_v7.0/SplatSLAM/Shaders
xcrun swiftc -O SplatSLAM/Engine/MathUtils.swift Tools/navigationcheck/main.swift -o /tmp/afterfield-navigationcheck
/tmp/afterfield-navigationcheck
xcrun swiftc -O SplatSLAM/Engine/MathUtils.swift SplatSLAM/Engine/SurfaceEcho.swift Tools/echocheck/main.swift -o /tmp/afterfield-echocheck
/tmp/afterfield-echocheck
```
