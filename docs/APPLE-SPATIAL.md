# iPhone 空间影像、深度预测与 AFTERFIELD

2026 年 11 月 28 日。目标是在一台 iPhone 17 Pro 上边扫描边建图，并允许观众离开原机位看桌沿、柱子和背景之间的视差。

本文记录先前版本的 Apple 接口实验。当前基线使用 ARKit 同帧 RGB、平滑 LiDAR 和 Metal 训练，已移除独立高清曝光及 Core ML 深度辅助。文中模型时延、开关和实机结果对应实验版本。[当前实现与测量](BASELINE.md)

## 实验版本使用的 Apple 接口

| 接口 | 在 AFTERFIELD 中的用途 | 已知边界 |
|---|---|---|
| ARKit 的 sceneDepth、confidenceMap、相机位姿和内参 | 生成高斯面片，用已有观测约束小孔洞；给实测表面打地点标记；让实拍中的新地图点有正确遮挡。 | LiDAR 在反光、远处、薄边缘和未覆盖区域可能缺测。时间平滑有助于显示稳定，在运动边界会有滞后。 |
| ARSession.captureHighResolutionFrame | 根据 tracked feature 的重合程度和拍摄基线自动取照片，并提供手动 **Capture detail**。只有这次拍摄自己的深度和标定都可用，才会向建图队列提交。高分辨率照片供纹理取色及局部裁剪监督。 | 请求异步，可能失败。实际像素数取决于设备格式。当前这份手机扫描没有做高清/普通同轨迹对照。 |
| ARAnchor 和 ARCamera | 每个地点保存实测的三维位置以及拍摄时的取景姿态。ARKit 修正锚点后，同时调整标记和回访机位。 | 锚点属于同一次扫描。跨天重访需要持久化地图、载入和重定位。 |
| Vision 的 VNDetectHumanHandPoseRequest | 用户在回看时手动开启，对现有后置相机流检测一只手。稳定张掌控制自动绕拍，最多每秒分析四张。 | 面片更新、清图和录制由触摸控制。严重热状态暂停推理。真实手照片的分类已测，还需在手机上评估距离、肤色、背光与误触。 |

[Apple 场景深度点云示例](https://developer.apple.com/documentation/arkit/displaying-a-point-cloud-using-scene-depth) · [ARKit 高分辨率取帧](https://developer.apple.com/documentation/arkit/arsession/capturehighresolutionframe%28completion%3A%29) · [ARAnchor](https://developer.apple.com/documentation/arkit/aranchor) · [Vision 手部关键点](https://developer.apple.com/documentation/vision/vndetecthumanhandposerequest)

## 空间照片和视频能补什么

Apple 空间照片包含左右眼图像；空间视频通过 AVFoundation 的双广角设备采集广角和超广角，并在 MV-HEVC 里记录两路视图。可以把录好的文件逐帧解码，利用双目视差估计近距离轮廓，再用更多机位解决遮挡。空间媒体还包含基线、视场及视差信息，需要在处理时使用对应标定。[Apple 空间影像格式](https://developer.apple.com/documentation/imageio/creating-spatial-photos-and-videos-with-spatial-metadata) · [Apple 空间视频采集](https://developer.apple.com/videos/play/wwdc2024/10166/) · [读取左右眼图像的示例](https://developer.apple.com/documentation/avfoundation/reading-multiview-3d-video-files)

截至本次核查，iOS 公开的 ARFrame 提供 capturedImage、相机和场景深度。没有查到能把系统空间视频的两张眼图直接作为这个 ARSession 同一帧输出的文档或头文件。切换到双目采集需要解决位姿来源、时间同步，以及超广角与主摄画面间的重投影。本版继续用 ARKit 建图。后续双目实验应从一段已录空间视频开始，先在近处桌沿对比双目匹配的有效像素和重投影误差。[Apple ARFrame](https://developer.apple.com/documentation/arkit/arframe) · [Apple 空间视频采集](https://developer.apple.com/videos/play/wwdc2024/10166/)

照片 App 的 Spatial Reframe 也值得区分。Apple 在 WWDC26 明确答复，目前没有公开接口可调用照片 App 的这套编辑流程。RealityKit 的 Spatial3DImage 可以从单张照片生成空间场景；Apple 文档将该类型标为 visionOS 26 起可用。它面向照片视差展示，无法直接给这份 iPhone 地图提供逐帧几何。[WWDC26 相机技术问答](https://developer.apple.com/videos/play/wwdc2026/8018/?time=2864) · [RealityKit Spatial3DImage](https://developer.apple.com/documentation/realitykit/imagepresentationcomponent/spatial3dimage)

## 已接入的 Core ML 深度辅助

深度辅助默认关闭。打开后实际调用 Apple 模型目录里的 Depth Anything V2 Small F16P6（约 19 MB）。它输出相对逆深度。系统在原始图像坐标中取样，使用空间上分开的高置信 LiDAR 点做拟合和留出验证，再核对两个有平移基线的历史视角。在前后景交界处，模型判断应使用哪一层，最终高斯的位置采用那一层的实际距离。首帧直接建图，后续每次只接受一个推理请求，等待上限 160 毫秒，回调按关键帧的编号和时间戳对应。Apple 给出的 Small F16 在 iPhone 16 Pro 单次推理为 26.21 毫秒，整套 AFTERFIELD 同时还要跟踪、训练和显示，适合先在少量关键帧上测量。[Apple Core ML 模型目录](https://developer.apple.com/machine-learning/models/)

这次也实际运行了 Apple 提供的 DepthAnythingV2SmallF16P6。M4 上用 518×392 输入，15 次热推理中位耗时 23.87 毫秒，P95 为 25.85 毫秒，不含预处理。在一张公开办公桌 RGB-D 图上，用 365 个避开边界的深度点标定预测逆深度，用剩余 244,290 个有效像素评测。全图绝对误差中位为 4.58 厘米；深度跳变附近平均误差为 14.83 厘米，P90 为 45.07 厘米。另五张 Redwood 样本的逐帧全图中位误差均值为 8.23 厘米。这是 Mac 上的独立模型实验，样本来自 RGB-D 数据集，无法据此估计这台 iPhone 的帧率或补洞收益。[公开办公桌样本](https://www.open3d.org/docs/latest/python_api/open3d.data.SampleTUMRGBDImage.html) · [Redwood 样本说明](https://www.open3d.org/docs/latest/python_api/open3d.data.SampleRedwoodRGBDImages.html)

Apple 的 Depth Pro 2 也发布了面向 Core ML 的视频深度模型。应单独评估连续帧缓存、热状态、目标 iOS 版本，以及研究权重的使用范围。此版本只打包前述 Depth Anything V2 Small。[Apple Depth Pro 2 模型卡](https://huggingface.co/apple/DepthPro2-coreml)

## 从模型输出到真实几何的验证

实际 iPhone 首轮扫描中，40 次预测成功附到同一次曝光的关键帧，14 帧可用于米制边界融合，最终符合所有条件且创建成功的几何修正数为零。在公开 TUM 办公桌单帧的局部层级选择测试里，临时移除历史视角核验后，124 个能对照真值的提议有 50 个变好，74 个变差。这个结果是保留多视角门控的理由。单帧适合指导原相机照片在哪些轮廓多做纹理训练。[真机计数](../Demo/live-scan-first-pass.jsonl) · [公开 TUM 样本](https://www.open3d.org/docs/latest/python_api/open3d.data.SampleTUMRGBDImage.html)

## 用预测选择纹理训练的区域

每帧最多在十二个区域寻找候选轮廓。模型需要在原始相机亮度边缘附近给出方向正确的前后深度跳变，LiDAR 也要实际测到两侧的距离。符合条件的机位和位置最多占现有高清训练裁剪的三分之一。在公开 TUM 实拍样本中，八个选中位置均在独立 RGB-D 轮廓的三像素范围内。固定初始地图、裁剪预算和训练步数，在 Redwood 合成房间的四帧上训练，再到第五帧验收。三组随机种子的轮廓 PSNR 平均从 20.436 升到 20.482 dB，整图从 17.717 降到 17.673 dB。这组结果只支持预算内的局部轮廓取舍。[TUM 样本](https://www.open3d.org/docs/latest/python_api/open3d.data.SampleTUMRGBDImage.html) · [Redwood 样本](https://www.open3d.org/docs/latest/python_api/open3d.data.SampleRedwoodRGBDImages.html)

## 在手机上量化实时性和外观

以实际呈现的 Metal drawable 数除以扫描时长，衡量纯高斯画面的持续帧率。带 `-capture-metrics` 记录帧间隔与关键帧计数；另加 `-sample-render-quality` 时，在平稳机位把同一次 ARFrame 的 RGB 和纯高斯图按相同裁切对齐，采样覆盖率、已覆盖区域的 RGB 误差与 PSNR，以及清晰轮廓附近的亮度梯度误差。采样间隔至少两秒，日志只存汇总值。采样取自 UI 合成前完成的纯高斯渲染目标，送屏帧数通过 drawable 的独立回调统计。覆盖率是透明度至少为 0.5 的采样点比例，单独看覆盖区域的颜色误差会漏掉黑洞。此测量包含新面片短暂的形成着色，衡量扫描者当前所见；自由漫游质量另需留出机位评估。

在相同地图与相同机位上，使用 Metal 将画面分别渲染到不同尺寸，统一放大到 1206×2622。在原生比例渲染中的 28,446 个高对比边缘像素上，以原生渲染的梯度总量为基准，48.4% 内部线性比例保留 87.7%，88.0% 比例保留 95.6%。该实验只衡量显示缩放带来的损失。桌面实拍扫描仍需结合覆盖率和相机参考来判断实际重建细节。[真机桌面回看](../Demo/Afterfield-Desk-Review.png) · [桌面扫描逐秒统计](../Demo/live-scan-final.jsonl)

## 验收下一步画质

优先复扫带细桌腿的茶桌。在固定的左、中、右机位拍参考图，桌腿后保留可辨识的背景，保留一路画面只做验收。比较轮廓横移后出现的重影、轮廓内外 3–5 像素的深度误差、纯渲染空洞面积和持续帧率，再评估调整模型的几何权重或引入离线双目的收益。让独立观测决定几何能否入图，可选的表面粒子只参与显示。
