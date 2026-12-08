import SwiftUI

struct SettingsView: View {
    @ObservedObject var engine: SLAMEngine
    @Environment(\.dismiss) private var dismiss
    @State private var draft = SLAMSettings()
    @State private var loaded = false

    private struct Resolution: Hashable {
        let width: Int
        let height: Int
        var title: String { "\(width)×\(height)" }
    }
    private let resolutions = [Resolution(width: 256, height: 192),
                               Resolution(width: 384, height: 288),
                               Resolution(width: 512, height: 384),
                               Resolution(width: 640, height: 480),
                               Resolution(width: 768, height: 576)]

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("训练分辨率", selection: Binding(
                        get: { Resolution(width: draft.trainWidth, height: draft.trainHeight) },
                        set: { draft.trainWidth = $0.width; draft.trainHeight = $0.height })) {
                        ForEach(resolutions, id: \.self) { r in Text(r.title).tag(r) }
                    }
                    Text("分辨率在下次「重置」后生效。最大高斯数 \(draft.capacity / 10_000) 万（按机型内存，启动时确定）；"
                         + "当前分辨率下 tile 实例上限 \(draft.effectiveMaxTrainInstances / 10_000) 万、最多保留 \(draft.effectiveMaxKeyframes) 个关键帧")
                        .font(.caption).foregroundStyle(.secondary)
                } header: { Text("训练（重置后生效）") }

                Section {
                    LabeledSlider(title: "最大迭代 it/s", value: $draft.maxItersPerSecond, range: 5...240, format: "%.0f")
                    LabeledSlider(title: "训练可用 GPU 比例", value: $draft.gpuBudget, range: 0.3...0.9, format: "%.2f")
                    Toggle("暂停后继续精修（所有关键帧）", isOn: $draft.refineWhenPaused)
                    Toggle("随机背景训练（防止用透明冒充暗色）", isOn: $draft.randomBackground)
                    Toggle("稀疏 tile 训练（只训练误差还大的 tile，每 8 次全图一次）", isOn: $draft.sparseTraining)
                    LabeledSlider(title: "稀疏训练：tile 误差阈值", value: floatBinding(\.sparseTileError),
                                  range: 0.01...0.1, format: "%.2f")
                    LabeledSlider(title: "深度损失权重", value: floatBinding(\.depthWeight), range: 0...1, format: "%.2f")
                    LabeledSlider(title: "位置学习率 ×1e-4", value: scaledBinding(\.lrPos, 1e4), range: 0.5...10, format: "%.1f")
                    Stepper("裁剪间隔 \(draft.pruneInterval) it", value: $draft.pruneInterval, in: 50...1000, step: 50)
                } header: { Text("优化") }

                Section {
                    LabeledSlider(title: "最细体素 mm（纹理区可达到）", value: scaledBinding(\.voxelMin, 1000),
                                  range: 1.0...10, format: "%.1f")
                    LabeledSlider(title: "体素 / 像素足迹", value: floatBinding(\.footprintFactor), range: 1...3, format: "%.1f")
                    Toggle("平面/弱纹理区域用大高斯（RTG 风格）", isOn: $draft.largePlanarGaussians)
                    LabeledSlider(title: "颜色误差加点阈值", value: floatBinding(\.densifyColorErr), range: 0.05...0.4, format: "%.2f")
                    Toggle("训练时剔除被 LiDAR 表面遮挡的高斯", isOn: $draft.cullOccluded)
                    Toggle("LiDAR 低置信度处也补点（暗色/反光表面）", isOn: Binding(
                        get: { draft.densifyFallbackConfidence >= 0 },
                        set: { draft.densifyFallbackConfidence = $0 ? 0 : -1 }))
                    LabeledSlider(title: "超出量程处补远景（m，0 = 关）", value: floatBinding(\.farFillDepth),
                                  range: 0...8, format: "%.1f")
                    Toggle("清除浮空点（多个关键帧的 LiDAR 都显示它悬在空中）", isOn: $draft.carveFloaters)
                    Toggle("浮空点后面补上真实表面（清除后不留洞）", isOn: $draft.densifyInfront)
                    Text("加点在训练分辨率上采样：纹理区用细体素、平坦区用粗体素；体素越细细节越多、高斯越多。修改后对之后新增的高斯生效")
                        .font(.caption).foregroundStyle(.secondary)
                } header: { Text("加点（Densification）") }

                Section {
                    LabeledSlider(title: "新高斯初始不透明度", value: floatBinding(\.initOpacity), range: 0.1...0.9, format: "%.2f")
                    Toggle("新点多视角校验（最近 4 个关键帧的 LiDAR 看穿的地方不加点）", isOn: $draft.seedVerify)
                    Toggle("校验也用于低置信度补点", isOn: $draft.seedVerifyFallback)
                        .disabled(!draft.seedVerify)
                    Toggle("TSDF 融合清除浮空点（多帧 LiDAR 一致认为是空的地方）", isOn: $draft.tsdfCarve)
                    HStack {
                        Button("v4.0 默认") {
                            draft.voxelMin = 0.006
                            draft.initOpacity = 0.3
                            draft.seedVerify = true
                            draft.seedVerifyFallback = true
                            draft.tsdfCarve = true
                        }
                        Spacer()
                        Button("v3.2 加点（对比用）") {
                            draft.voxelMin = 0.0025
                            draft.initOpacity = 0.7
                            draft.seedVerify = false
                            draft.tsdfCarve = false
                        }
                    }
                    .buttonStyle(.bordered)
                } header: { Text("v4.0：颗粒感与浮空点") } footer: {
                    Text("v4.0 默认：最细体素 6 mm、初始不透明度 0.3（少而大、先半透明，照片确认后才变实），新点先对最近 4 个关键帧的 LiDAR 做自由空间检查，TSDF 只负责删浮空点、不参与加点和深度监督。切换后可清除场景再扫描对比。")
                }

                Section {
                    Toggle("高分辨率裁剪训练（普通关键帧宽 \(draft.hrSize.0) 像素）", isOn: $draft.hrTraining)
                    LabeledSlider(title: "裁剪迭代比例", value: floatBinding(\.hrShare), range: 0...0.9, format: "%.2f")
                        .disabled(!draft.hrTraining)
                    Stepper("保留 HR 副本的关键帧 \(draft.hrMaxKeyframes)",
                            value: $draft.hrMaxKeyframes, in: 20...400, step: 20)
                        .disabled(!draft.hrTraining)
                    Toggle("细节点（HR 误差大且有纹理处补小高斯）", isOn: $draft.detailSeeds)
                        .disabled(!draft.hrTraining)
                    LabeledSlider(title: "细节点误差阈值", value: floatBinding(\.detailErr), range: 0.03...0.2, format: "%.2f")
                        .disabled(!draft.hrTraining || !draft.detailSeeds)
                    Toggle("细节点多视角确认（别的关键帧照片里同一处颜色也对得上才加）", isOn: Binding(
                        get: { draft.detailVerifyViews > 0 },
                        set: { draft.detailVerifyViews = $0 ? 3 : 0 }))
                        .disabled(!draft.hrTraining || !draft.detailSeeds)
                    Toggle("细节点贴在表面上（只在切平面内移动、保持扁平）", isOn: $draft.detailPlanar)
                        .disabled(!draft.hrTraining || !draft.detailSeeds)
                    Toggle("飞点过滤（深度跳变处两侧之间的 LiDAR 点不加点）", isOn: Binding(
                        get: { draft.mixedFilterRadius > 0 },
                        set: { draft.mixedFilterRadius = $0 ? 2 : 0 }))
                    Toggle("关键帧位姿精修（ARKit 位姿 + 6 自由度修正）", isOn: $draft.poseRefine)
                    Toggle("曝光补偿（每关键帧增益/偏置）", isOn: $draft.exposureComp)
                    Toggle("运动模糊门限（等更清晰的一帧再做关键帧）", isOn: $draft.kfBlurGate)
                    LabeledSlider(title: "允许模糊 px（以裁剪训练图为准）", value: floatBinding(\.kfMaxBlurPx), range: 0.5...5, format: "%.1f")
                        .disabled(!draft.kfBlurGate)
                    LabeledSlider(title: "锁定曝光时最长快门 ms（0 = 不限）", value: floatBinding(\.maxExposureMs),
                                  range: 0...33, format: "%.0f")
                    HStack {
                        Button("v5.1 默认") {
                            draft.hrTraining = true
                            draft.hrShare = 0.5
                            draft.detailSeeds = true
                            draft.detailErr = 0.08
                            draft.detailVerifyViews = 3
                            draft.detailPlanar = true
                            draft.poseRefine = true
                            draft.exposureComp = false
                            draft.kfBlurGate = true
                            draft.kfMaxBlurPx = 1.5
                            draft.maxExposureMs = 10
                            draft.mixedFilterRadius = 2
                            draft.densifyFallbackEdge = 0.05
                            draft.displayScale = max(draft.displayScale, 0.6)
                        }
                        Spacer()
                        Button("v4.0（对比用）") {
                            draft.hrTraining = false
                            draft.detailSeeds = false
                            draft.poseRefine = false
                            draft.exposureComp = false
                            draft.kfBlurGate = false
                            draft.maxExposureMs = 0
                            draft.mixedFilterRadius = 0
                            draft.densifyFallbackEdge = 0
                        }
                    }
                    .buttonStyle(.bordered)
                } header: { Text("v5.1：HR 裁剪与细节点（v7.0 默认关细节点）") } footer: {
                    Text("局部裁剪用原相机照片训练纹理，关键帧位姿可参与优化。细节点默认关闭。")
                }

                Section {
                    Toggle("每面片 4×4 局部纹理（GStex，替代细节点小球）", isOn: $draft.useSurfelTex)
                    LabeledSlider(title: "纹理学习率", value: floatBinding(\.lrTex), range: 0.002...0.05, format: "%.3f")
                        .disabled(!draft.useSurfelTex)
                    LabeledSlider(title: "2DGS 射线-平面深度失真权重（0 = 关）", value: floatBinding(\.distWeight),
                                  range: 0...0.5, format: "%.2f")
                    Toggle("覆盖加权归一化深度损失（消除低透明深度偏置）", isOn: $draft.normDepthLoss)
                    HStack {
                        Button("v7.0 默认（2DGS+纹理）") {
                            draft.useSurfelTex = true
                            draft.lrTex = 0.015
                            draft.distWeight = 0.15
                            draft.normDepthLoss = true
                            draft.detailSeeds = false
                            draft.hrTraining = true
                            draft.poseRefine = true
                            draft.voxelMin = 0.008
                            draft.densifyScaleFactor = 0.75
                            draft.initOpacity = 0.4
                        }
                        Spacer()
                        Button("纯 2DGS（关纹理对比）") {
                            draft.useSurfelTex = false
                            draft.distWeight = 0.15
                            draft.normDepthLoss = true
                            draft.detailSeeds = false
                        }
                    }
                    .buttonStyle(.bordered)
                } header: { Text("v7.0：2DGS 真平面求交 + 4×4 局部纹理") } footer: {
                    Text("高斯面片用射线与平面的交点渲染。每个面片的 4×4 局部纹理从相机取色，并在扫描时持续优化。")
                }

                Section {
                    Stepper("LiDAR 采样步长 \(draft.densifyStride)", value: uintBinding(\.densifyStride), in: 1...4)
                    Picker("深度置信度", selection: uintBinding(\.minConfidence)) {
                        Text("低").tag(0)
                        Text("中").tag(1)
                        Text("高").tag(2)
                    }
                    Toggle("使用平滑深度 (smoothedSceneDepth)", isOn: $draft.useSmoothedDepth)
                    LabeledSlider(title: "最大深度 m", value: floatBinding(\.maxDepth), range: 1...5, format: "%.1f")
                    LabeledSlider(title: "关键帧平移阈值 cm", value: scaledBinding(\.kfMinTranslation, 100), range: 2...30, format: "%.0f")
                    Toggle("建图时锁定曝光/白平衡", isOn: $draft.lockExposure)
                } header: { Text("LiDAR 与关键帧") }

                Section {
                    LabeledSlider(title: "显示渲染比例", value: floatBinding(\.displayScale), range: 0.25...1, format: "%.2f")
                    LabeledSlider(title: "叠加比例", value: floatBinding(\.blend), range: 0...1, format: "%.2f")
                    LabeledSlider(title: "深度着色上限 m", value: floatBinding(\.depthRangeMax), range: 1...8, format: "%.1f")
                    Toggle("视角几乎不动时复用上一帧排序", isOn: $draft.displaySortReuse)
                    Toggle("分块视锥剔除（每 256 个高斯一个包围盒）", isOn: $draft.displayChunkCull)
                } header: { Text("显示") }

                Section {
                    Toggle("记录数据集（关键帧 JPEG + LiDAR 深度 + ARKit 位姿）", isOn: $draft.recordDataset)
                    Button {
                        engine.exportDataset()
                    } label: {
                        HStack {
                            Text("导出数据集（COLMAP + 深度 + 地图）")
                            Spacer()
                            if engine.isExportingDataset { ProgressView() }
                        }
                    }
                    .disabled(engine.stats.keyframes == 0 || engine.isExportingDataset)
                    if let err = engine.datasetError {
                        Text(err).font(.caption).foregroundStyle(.red)
                    }
                } header: { Text("数据集（离线精修 / 电脑上重放）") } footer: {
                    Text("zip 里有：关键帧 JPEG + LiDAR 深度/置信度 + ARKit 位姿（frames.json）、COLMAP 文本模型（images/ + sparse/0，点云为当前高斯中心）、当前地图 map.ply。COLMAP 部分可直接在 msplat-ios / gsplat 里训练当画质基线；整个 zip 可用 Tools/sim 在电脑上重放这次扫描，不用再烧录。")
                }

                Section {
                    Text(engine.stats.selfTest)
                        .font(.system(size: 13, design: .monospaced))
                        .foregroundStyle(engine.stats.selfTestPassed ? Color.green : Color.red)
                    Button {
                        engine.profile()
                    } label: {
                        HStack {
                            Text("剖析一次训练迭代（各阶段 GPU 耗时）")
                            Spacer()
                            if engine.isProfiling { ProgressView() }
                        }
                    }
                    .disabled(engine.stats.gaussians == 0 || engine.isProfiling)
                    if !engine.profileText.isEmpty {
                        Text(engine.profileText)
                            .font(.system(size: 12, design: .monospaced))
                            .textSelection(.enabled)
                    }
                } header: { Text("诊断") } footer: {
                    Text("自检在启动时于本机 GPU 上验证扫描、排序、渲染和训练收敛；若有 ✗，请把这一行和剖析结果发给我。")
                }
            }
            .navigationTitle("设置")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("取消") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") {
                        engine.apply(settings: draft)
                        dismiss()
                    }
                }
            }
        }
        .onAppear {
            if !loaded {
                draft = engine.currentSettings
                loaded = true
            }
        }
        .onDisappear { engine.datasetItem = nil }
        .sheet(item: $engine.datasetItem) { item in
            ActivityView(items: [item.url])
        }
    }

    private func floatBinding(_ kp: WritableKeyPath<SLAMSettings, Float>) -> Binding<Double> {
        Binding(get: { Double(draft[keyPath: kp]) }, set: { draft[keyPath: kp] = Float($0) })
    }

    private func scaledBinding(_ kp: WritableKeyPath<SLAMSettings, Float>, _ scale: Double) -> Binding<Double> {
        Binding(get: { Double(draft[keyPath: kp]) * scale }, set: { draft[keyPath: kp] = Float($0 / scale) })
    }

    private func uintBinding(_ kp: WritableKeyPath<SLAMSettings, UInt32>) -> Binding<Int> {
        Binding(get: { Int(draft[keyPath: kp]) }, set: { draft[keyPath: kp] = UInt32(max(0, $0)) })
    }
}

private struct LabeledSlider: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let format: String

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                Spacer()
                Text(String(format: format, value)).monospacedDigit().foregroundStyle(.secondary)
            }
            Slider(value: $value, in: range)
        }
    }
}
