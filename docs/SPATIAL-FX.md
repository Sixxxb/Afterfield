# AFTERFIELD 空间交互

纯地图扫描和结束后的高斯漫游均提供 Normal、Wave、Vortex、Fold。Wave 从当前观看位置向外传播。Vortex 随手指选中的世界点收拢，释放时约 0.56 秒回落。Fold 以进入模式时的视角固定铰线，约 0.5 秒展开。恢复 Normal 即可查看原始地图。

## Metal 与输入

| 文件 | 作用 |
|---|---|
| [SpatialFX.metal](../SplatSLAM/Shaders/SpatialFX.metal)、[Display.metal](../SplatSLAM/Shaders/Display.metal)、[LegacyLive.metal](../SplatSLAM/Shaders/LegacyLive.metal) | 在显示预处理读取各自的临时高斯，修改世界位置、对数尺度、基色，黑洞和折叠还旋转切面。随后沿用原投影、裁剪、深度键、radix 排序和预乘透明合成。训练缓冲始终只读。 |
| [ShaderTypes.h](../SplatSLAM/Shaders/ShaderTypes.h)、[DisplayRenderer.swift](../SplatSLAM/Engine/DisplayRenderer.swift) | 活跃的空间形变选择 live_ewa_preprocess_fx 或 display_preprocess_fx。两条核均以 setBytes 在 **compute buffer 11** 读取 208 B、16 字节对齐的共享结构，每道波 32 B。Normal 及没有活跃波的空闲状态分派原管线。整个过程复用现有的 compute pass 和高斯缓冲。 |
| [SpatialFX.swift](../SplatSLAM/Engine/SpatialFX.swift)、[AudioShockwaveController.swift](../SplatSLAM/Engine/AudioShockwaveController.swift) | 最多四道活波。速度 3.2 m/s，振幅 0.04–0.16 m，厚度 0.22 m，衰减率 1.6/s。AVAudioEngine 仅在手动选择 Wave 时启动。1024 个采样的 RMS 与环境噪声基线用于检测瞬态。录音被拒绝或中断时仍可点击发波。 |
| [SLAMEngine.swift](../SplatSLAM/Engine/SLAMEngine.swift)、[SurfaceEcho.swift](../SplatSLAM/Engine/SurfaceEcho.swift)、[ARSessionController.swift](../SplatSLAM/Engine/ARSessionController.swift) | 扫描长按用当前 ARFrame 和深度配准。漫游使用虚拟相机，长按时在最近保留的 16 张实测深度图中选前景，异步结果只对仍按住的那次有效。 |
| [ContentView.swift](../SplatSLAM/App/ContentView.swift)、[SpatialFXControls.swift](../SplatSLAM/App/SpatialFXControls.swift)、[SceneNavigationView.swift](../SplatSLAM/App/SceneNavigationView.swift) | 选择模式、调曲率、手势与 VoiceOver。自由浏览继续支持单指转向、双指平移和捏合。切换相机视图或结束扫描后恢复 Normal。 |

半径 1.1 m 的黑洞会移动、缩放并旋转实测面片，在中心形成暖色吸积环。折叠将超过起折距离的部分沿圆弧弯到 90°，再沿切线延伸。声波波峰混入最高 72% 的青紫色，保留原材质，并随距离及时间衰减。实际 GPU 回读图使用一张固定的 TUM RGB-D 桌面与 41,443 个实测高斯，可以直接对比形变。iPhone 图为同次手持扫描中的不同时刻，包含完整操作界面。[同机位对照](../Demo/Afterfield-Spatial-FX-Metal.png) · [真机截图](../Demo/Afterfield-Spatial-FX-iPhone.png)

## 真机结果

iPhone 17 Pro，签名 Release，默认 0.60 内部线性渲染比例。显示计数来自 drawable.presentedTime。每种模式以实际派发的 shader 归类，统计同模式内相邻送屏的间隔，排除切换边界。模式闲置时用普通 shader，会计入 Normal。两次手持路径和地图规模均不相同。

| 实测 | 第一轮交互 | 最终彩色波峰 |
|---|---:|---:|
| 扫描时长 / 高斯数 | 40.10 s / 96,872 | 38.49 s / 138,904 |
| 实际送屏 / 平均帧率 | 2,365 / 58.98 FPS | 2,300 / 59.76 FPS |
| Normal / Wave / Vortex / Fold，各模式有效段 FPS | 59.81 / 59.99 / 59.01 / 58.18 | 59.73 / 59.99 / 59.99 / 59.70 |
| 送屏间隔 P95 / 最长 | 17 / 54.18 ms | 17 / 33.34 ms |
| 系统热状态 / 实际送屏用到的不同 ARFrame 每秒 | fair / 58.23 | serious / 29.93 |
| 在线关键帧 / 训练迭代 | 24 / 759 | 27 / 596 |

第一轮真机麦克风检测到 3 次声音瞬态并发出声波。最终轮通过显式测试启动参数调用与轻点相同的发波入口 11 次，并轮换三个模式。录音与测试流程都由用户选择启用；从主屏幕正常启动时由用户操作模式栏。最终扫描 2,299 个送屏间隔里有 6 个超过 25 ms，最长连续延迟为 1 个间隔。[第一轮原始记录](../Demo/spatial-fx-first-scan.jsonl) · [最终原始记录](../Demo/spatial-fx-live.jsonl)

## 回归与复现

- CPU 检查覆盖上限四波、过期回收、长按释放、滑条插值、RMS 瞬态检测、音频采样、冷却与共享 ABI。[状态检查](../Tools/spatialfxcheck/check-state.sh)
- 在已知白色桌面的 2,166 个明亮样本中，实测波峰附近的最大通道色差 P95 从第一轮的 0.056 提升到最终版的 0.553（通道范围 0–1）。单独渲染完全位于波壳外的表面，两条管线在 320×240 的 RGBA16F 目标上均逐位匹配普通渲染。冻结真实桌面后，使用固定等深顺序，屏幕上位于所有可能变动面片前后覆盖范围之外的 80,554 个像素也逐位相同。
- Apple GPU 直接读取生产预处理结果，对比共享源高斯的逐位内容，以及形变后的深度键、旋转切面和折叠的垂直延伸。[原生 Metal 检查](../Tools/spatialfxcheck/check.sh)
- 对 844,334 个固定高斯的两个真实机位和一套已知纹理夹具复跑普通渲染。包括旧版参考在内的 18 组固定顺序输出全部匹配既有 SHA-256。[输入与命令](../Tools/fixedview/README.md)
- 完整 Tools/run_checks.sh、原生 Echo/EWA、实测表面拾取与送屏统计检查通过。iOS 设备 Release 编译及签名通过。
