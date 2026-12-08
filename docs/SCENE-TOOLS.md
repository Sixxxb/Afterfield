# AFTERFIELD 场景编辑与游乐场

## 原色和实时扫描

纯地图扫描从第一帧启用与回看一致的 4×4 局部纹理。详细渲染持续挤占 GPU 预算，或进入实时 Play 时，使用 4-ok 来源的 EWA 椭圆投影。Map 视角使用 ARKit 的姿态与内参，按 60 Hz 请求刷新，默认内部分辨率比例 0.60。

4-ok 与当前版均采用 ARKit 相机的全范围 ITU-R 601-4 YCbCr。v8 以前把 16 个可信纹素等权平均，再将基础色用于 EWA。新版按高斯覆盖权重计算基础色，把更多权重给中心附近的可信纹素，并重新计算局部残差。暗处锁定曝光时，根据可用 ISO 选择快门，保留相机测光的曝光量。[Apple ARFrame 相机格式](https://developer.apple.com/documentation/arkit/arframe/capturedimage) · [基础色对照图](../Demo/seed-color-fidelity.png) · [完整对照数据](../Demo/seed-color-fidelity.json)

| 同一组几何、排序、机位与透明度 | 修前 | 新版 |
|---|---:|---:|
| Redwood 保留视角 EWA RGB PSNR | 23.72 dB | 24.07 dB |
| TUM 同帧 EWA RGB PSNR | 21.46 dB | 22.00 dB |

比较在 Apple M4 上采用 RGB-D 输入和生产 Metal 着色器。反光、缺测与在线训练收敛程度仍会影响重建的颜色和细节。

## 场景编辑和光照

1. 点 **Finish scan**，在回看中点 **Edit**，等待地图冻结。用 **Pick** 点杯子或摆件。点选用当前高斯图与同机位深度，异步调用系统 Vision 的前景实例分割。
2. 点 **Copy** 生成偏移 15 cm 的副本。点 **Move**，单指沿相机平面拖动，双指旋转。点 **Erase** 隐藏，点 **Undo** 恢复。用 **Deselect** 取消选中。
3. 点 **Light** 保留当前编辑，选择原色、暖阳、夜景或手电。用 Ambient 调环境亮度。手电跟随当前视角。点 **Place light** 后点向有深度的表面可固定点光源，位置以光点标出。

Vision 同实例内的候选须位于点击点 35 cm 内且相机深度相差至多 25 cm。若分割未命中，自动回到 3D 球形笔刷，默认半径 18 cm，支持 10、18、28 cm。紧贴桌面的物体可能带上相邻桌面。已有组被再次点中时整组选中。编辑与光照共享当前快照。返回普通场景或进入游乐场时关闭快照并回到扫描地图。PLY 导出扫描的原始几何。[编辑 Metal 回读](../Demo/Afterfield-Spatial-Edit-Metal.png) · [真机选物](../Demo/Afterfield-Edit-iPhone.png) · [Apple Vision 前景实例](https://developer.apple.com/documentation/vision/vngenerateforegroundinstancemaskrequest)

训练冻结后，显示队列在独立缓冲创建几何快照。每点 4 B 元数据包含组号和标志，最多 31 个编辑组。克隆复用原纹理索引。SpatialEdit.metal 在投影前使用组变换和最短轴法线，照度作用于完整的 4×4 纹理。编辑核的 buffer 12、13、14 依次承载 2,656 B 的光照和组参数、每点元数据及源纹理索引。

## 游乐场

扫描或回看时点 **Play**，再点一处已建图的桌面。默认约 12 cm 的小车从点击位置上方落下。在外部视角中，拖动摇杆指挥小车朝画面里的指定方向转并驶出，推得越远越快，松手刹车。点 **Cockpit** 进入驾驶舱，操作改为上推前进、左右打方向、下拉倒车。驾驶舱与外部视角共享小车状态。点倍率调整 0.6×–2.0×，车身、车轮、投放高度、驾驶舱眼位与用于接触检测的范围一起缩放。**Boost** 跳跃，**Drop again** 重新投放。

扫描时 **Pause scan** 暂停采集与优化，**Resume scan** 在同一世界坐标继续建图。驾驶舱用车上的第一人称相机观看 3D 地图。外部视角渲染小车的像素遮挡，驾驶舱的俯仰轻量跟随路面，并直接使用场景视角。

Play 使用显示中已压缩、已排序的高斯。仅需场景深度时按前到后绘制 r32Float，累计不透明度首次达到一半时记录正向相机深度。薄边回退到覆盖加权深度，背景值为 100,000。车身片元比场景深度远 1.5 cm 以上时丢弃。实时相机分支按与原合成一致的旋转和裁剪换算触点。相机深度、上色和车身使用同一份焦距、主点和正 Z 定义。[Metal 在 Apple GPU 上的有序混合](https://developer.apple.com/documentation/Metal/tailor-your-apps-for-apple-gpus-and-tile-based-deferred-rendering)

四轮、车头和底部中心各有 GPU 探针，两槽缓冲异步回传。车辆根据测得的地形落地、倾斜、碰撞和坠落。M4 原生测试在两层高斯前后实际渲染小车，隐藏 664 个车身像素、保留 383 个，零错配。在 41,443 个高斯的 TUM 桌面图上，移到骰子后时，390 个被车身覆盖的像素有 293 个被挡住。[M4 台面和遮挡](../Demo/playground-desk-m4.png) · [遮挡与测量数据](../Demo/playground-desk-m4.json) · [真机小车](../Demo/Afterfield-Play-iPhone.png)

## Walk 与双指手势

Walk 每次收到新的正常追踪帧时，将手机的相对旋转合成到当前虚拟相机。手势平移或前进改变的位置会保留。定位中断、超时或无法连续解释的姿态跳变会重建参考姿态。Orbit 和 Walk 都支持两指同时平移、捏合或扭转。菜单的 **Level horizon** 可将画面滚转归零。编辑 Move 中的双指扭转用于转动选中的物体。

## 真机与回归

上一轮 iPhone 17 Pro 签名版扫描 18.83 秒，生成 70,834 个高斯，送屏 1,121 帧，平均 **59.54 FPS**，P95 间隔 **17 ms**，最长 50.01 ms。该轮录到正常地图和 Play 入口。真机回看另实拍到选物成功和小车投放。上述数据未覆盖小车行驶时的同步建图。[真机送屏记录](../Demo/scene-tools-live.jsonl)

当前工程的纹理启动、Walk 和新小车控制已通过 iOS Release 构建与签名。本轮保留手机上已有地图。Mac 回归校验了手机旋转的相对姿态、手势角度和重定位，以及从小尺寸到大尺寸的画面覆盖和碰撞变化。

工程现有检查以及曝光、编辑、原生 Metal 遮挡与车轮、EWA、Echo、空间特效和帧间隔回归均通过。普通投影用 844,334 个冻结高斯和已有纹理夹具重跑，18 组固定顺序原图均匹配既有 SHA-256。

主要文件包括：

- 取色与曝光。 [MapOps.metal](../SplatSLAM/Shaders/MapOps.metal) · [CaptureExposure.swift](../SplatSLAM/Engine/CaptureExposure.swift) · [ARSessionController.swift](../SplatSLAM/Engine/ARSessionController.swift)
- 模式、手势、显示与编辑冻结。 [ContentView.swift](../SplatSLAM/App/ContentView.swift) · [SceneTools.swift](../SplatSLAM/App/SceneTools.swift) · [SceneNavigationView.swift](../SplatSLAM/App/SceneNavigationView.swift) · [SLAMEngine.swift](../SplatSLAM/Engine/SLAMEngine.swift) · [DisplayRenderer.swift](../SplatSLAM/Engine/DisplayRenderer.swift) · [MapTrainer.swift](../SplatSLAM/Engine/MapTrainer.swift)
- 编辑与光照。 [SpatialEditSession.swift](../SplatSLAM/Engine/SpatialEditSession.swift) · [SpatialEdit.metal](../SplatSLAM/Shaders/SpatialEdit.metal) · [ShaderTypes.h](../SplatSLAM/Shaders/ShaderTypes.h)
- 小车、深度及光栅化。 [LivePlayground.swift](../SplatSLAM/Engine/LivePlayground.swift) · [PlaygroundGPU.swift](../SplatSLAM/Engine/PlaygroundGPU.swift) · [PlaygroundDriveGPU.swift](../SplatSLAM/Engine/PlaygroundDriveGPU.swift) · [PlaygroundCarController.swift](../SplatSLAM/Engine/PlaygroundCarController.swift) · [PlaygroundCarMesh.swift](../SplatSLAM/Engine/PlaygroundCarMesh.swift) · [Playground.metal](../SplatSLAM/Shaders/Playground.metal)
