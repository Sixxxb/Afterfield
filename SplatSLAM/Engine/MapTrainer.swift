import Foundation
import Metal
import CoreVideo
import QuartzCore
import simd

/// SLAM back-end running on its own thread: ingests keyframes (texture-adaptive, voxel-bounded
/// densification seeded at training resolution), optimises the Gaussian map continuously (and keeps
/// refining after the user pauses), prunes, applies ARKit loop-closure corrections, records an
/// offline-training dataset, and runs the on-device self-test, benchmark and profiler.
final class MapTrainer {
    let ctx: MetalContext
    let map: GaussianMap
    let recorder = DatasetRecorder()
    private let settings: Locked<SLAMSettings>
    private var raster: TrainingRasterizer

    // trainer-thread state
    private var keyframes: [Keyframe] = []
    private var keyframeById: [Int: Keyframe] = [:]
    private var kfTransforms: [Int: simd_float4x4] = [:]     // transform each keyframe's Gaussians were built with
    private var earlyAnchorUpdates: [Int: simd_float4x4] = [:]
    private var maxKeyframeId = -1
    private var iteration = 0
    private var lastIterTime: TimeInterval = 0
    private var liveTrainingBudget = LiveTrainingBudget()
    private var rateWindowStart: TimeInterval = 0
    private var rateWindowCount = 0
    private var correctionCount = 0

    private var textureCache: CVMetalTextureCache?
    private var lastCommitted: MTLCommandBuffer?
    // v8.1 GPU timeline: every trainer command buffer waits (on the GPU) for the previous one's signal, so the
    // untracked Gaussian buffers stay ordered without the trainer thread blocking in waitUntilCompleted.
    private let timeline: MTLSharedEvent
    private var timelineValue: UInt64 = 0
    /// Work whose results the CPU must read before dependent work is encoded (keyframe ingest, prune).
    /// At most one at a time; resolved on the trainer thread by step() once its command buffer finished.
    private struct PendingResolve {
        let cb: MTLCommandBuffer
        let blocksTraining: Bool              // prune swaps the parameter buffers: no Adam step may be encoded meanwhile
        let isIngest: Bool
        let apply: (MTLCommandBuffer) -> Void
    }
    private var pendingResolve: PendingResolve?
    private var pruneDue = false
    /// snapshot of raster.counts copied at the end of the pending command buffer (later buffers may reuse slots)
    private let resolveCounts: MTLBuffer
    /// end of the previous training command buffer: wall time per iteration excludes queueing behind it
    private let lastTrainCompletion = Locked<CFTimeInterval>(0)
    private let kfTextures: KeyframeTexturePool
    private let scan: GPUScan
    private let voxelTable: MTLBuffer
    private let voxelEntries: Int
    private let ingestPSO, densifyPSO, voxelPSO, prunePSO, compactPSO, correctionPSO, carvePSO: MTLComputePipelineState
    private var carvedTotal = 0

    // v5 detail at display resolution: HR crops, detail seeds, keyframe pose refinement, exposure compensation
    private let ingestHrPSO, detailPSO: MTLComputePipelineState
    private let lidarValidPSO: MTLComputePipelineState
    /// 4 ring slots of per-threadgroup pose gradients (SP_POSE_STRIDE floats each), written by backward_adam
    private let posePartials: MTLBuffer
    private let poseGroups: Int                 // threadgroups per slot (capacity / backward_adam threadgroup width)
    private let adamGroupWidth: Int
    /// command buffer of the detail pass whose appended Gaussians are not counted yet (one at a time)
    private var detailCB: MTLCommandBuffer?
    private var detailAddedTotal = 0
    private var detailRejectedTotal = 0
    private var detailDeferredTotal = 0
    private var hrCropsTotal = 0
    /// first keyframe since the last reset: its pose and exposure stay fixed (gauge of the refinement)
    private var anchorKeyframeId = -1

    // v4.0: multi-view seed check (filtered LiDAR of the last SP_VERIFY_VIEWS keyframes) and TSDF carving
    private struct VerifyView {
        let slot: Int                    // index into verifyRing
        let worldToCam: simd_float4x4
        let intrinsics: SIMD4<Float>     // at LiDAR resolution
        let center: SIMD3<Float>
        let minConfidence: UInt32
        let usesRawDepth: Bool
        let order: Int                   // insertion counter (oldest is replaced)
    }
    private let lidarFilterPSO: MTLComputePipelineState
    private var verifyRing: [MTLTexture] = []
    private var verifyViews: [VerifyView] = []
    private var verifyOrder = 0
    private var verifyRejectedTotal = 0
    private var verifyFlushes = 0
    private let tsdf: TSDFVolume
    private var tsdfCarvedTotal = 0

    // cross-thread
    let mappingEnabled = Locked<Bool>(false)
    let playgroundPaused = Locked(false)
    /// GPU milliseconds per second consumed by the display (set by the renderer).
    let displayLoad = Locked<Double>(0)
    /// Recent fraction of live frames presented late (set by the renderer's presented handler).
    let displayLate = Locked<Double>(0)
    private let previewBox = Locked<(MTLTexture, Float)?>(nil)
    private let pending = Locked<PendingWork>(PendingWork())
    private let editPause = Locked<EditPause?>(nil)
    private let statsBox = Locked<TrainerStats>(TrainerStats())
    private let stopFlag = Locked<Bool>(false)
    private var thread: Thread?

    private struct EditPause {
        var onReady: (() -> Void)?
    }

    private struct PendingWork {
        var inputs: [KeyframeInput] = []
        var anchorUpdates: [Int: simd_float4x4] = [:]
        var resetRequested = false
        var exportRequest: ((URL?) -> Void)?
        var datasetRequest: ((URL?) -> Void)?
        var profileRequest: ((String) -> Void)?
    }

    private struct StepWork {
        var input: KeyframeInput?
        var anchorUpdates: [Int: simd_float4x4]
        var reset: Bool
        var export: ((URL?) -> Void)?
        var dataset: ((URL?) -> Void)?
        var profile: ((String) -> Void)?
    }

    init(ctx: MetalContext, settings: Locked<SLAMSettings>) {
        self.ctx = ctx
        self.settings = settings
        let cfg = settings.get()
        map = GaussianMap(ctx: ctx, capacity: cfg.capacity)
        raster = TrainingRasterizer(ctx: ctx, width: cfg.trainWidth, height: cfg.trainHeight,
                                    capacity: cfg.capacity, maxInstances: cfg.effectiveMaxTrainInstances)
        scan = GPUScan(ctx: ctx)
        var entries = 1 << 16
        while entries < cfg.capacity * 4 { entries <<= 1 }
        voxelEntries = entries
        voxelTable = ctx.makeBuffer(length: entries * 4, label: "voxel.hash")
        ingestPSO = ctx.pipeline("ingest_keyframe")
        densifyPSO = ctx.pipeline("densify_from_depth")
        voxelPSO = ctx.pipeline("voxel_rebuild")
        prunePSO = ctx.pipeline("prune_flags")
        compactPSO = ctx.pipeline("compact_scatter")
        correctionPSO = ctx.pipeline("apply_corrections")
        carvePSO = ctx.pipeline("carve_floaters")
        lidarFilterPSO = ctx.pipeline("lidar_filter_copy")
        ingestHrPSO = ctx.pipeline("ingest_hr")
        detailPSO = ctx.pipeline("detail_seeds")
        adamGroupWidth = raster.adamThreadgroupWidth
        poseGroups = (cfg.capacity + adamGroupWidth - 1) / adamGroupWidth
        posePartials = ctx.makeBuffer(length: 4 * poseGroups * Int(SP_POSE_STRIDE) * 4, label: "train.posePartials", shared: true)
        memset(posePartials.contents(), 0, posePartials.length)
        tsdf = TSDFVolume(ctx: ctx, maxBlocks: cfg.tsdfMaxBlocks)
        guard let event = ctx.device.makeSharedEvent() else { fatalError("Could not create the trainer timeline event") }
        event.label = "trainer.timeline"
        timeline = event
        resolveCounts = ctx.makeBuffer(length: Int(SP_COUNT_SLOTS) * 4, label: "train.resolveCounts", shared: true)
        lidarValidPSO = ctx.pipeline("lidar_valid_count")
        kfTextures = KeyframeTexturePool(device: ctx.device, cfg: cfg)
        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, ctx.device, nil, &cache)
        textureCache = cache
        previewBox.set((raster.preview, Float(raster.width) / Float(raster.height)))
        let tsdfCap = tsdf.maxBlocks
        statsBox.update {
            $0.instanceCapacity = cfg.effectiveMaxTrainInstances
            $0.tsdfMaxBlocks = tsdfCap
        }
    }

    // MARK: - public API (any thread)

    func start() {
        let t = Thread { [weak self] in self?.runLoop() }
        t.name = "SplatSLAM.trainer"
        t.qualityOfService = .userInitiated
        thread = t
        t.start()
    }

    func stop() { stopFlag.set(true) }

    /// Keyframes are copied out of ARKit's buffer pool, so a burst can queue up while the GPU is busy
    /// (ingest always runs before the next training iteration).
    static let maxPendingKeyframes = 8
    var canAcceptKeyframe: Bool { pending.get().inputs.count < MapTrainer.maxPendingKeyframes }

    /// Training preview texture (render in the top half, target in the bottom half) and the
    /// training image aspect ratio W/H.
    var preview: (MTLTexture, Float)? { previewBox.get() }

    func submit(_ input: KeyframeInput) {
        pending.update { w in
            if w.inputs.count >= MapTrainer.maxPendingKeyframes { w.inputs.removeFirst() }
            w.inputs.append(input)
        }
    }

    func submitAnchorUpdates(_ updates: [(Int, simd_float4x4)]) {
        pending.update { w in
            for (id, t) in updates { w.anchorUpdates[id] = t }
        }
    }

    func pauseForEditing(_ onReady: @escaping () -> Void) {
        editPause.set(EditPause(onReady: onReady))
    }

    func resumeAfterEditing() {
        editPause.set(nil)
    }

    func requestReset() {
        pending.update {
            $0.inputs.removeAll()
            $0.anchorUpdates.removeAll()
            $0.resetRequested = true
        }
    }

    func requestExport(_ completion: @escaping (URL?) -> Void) {
        pending.update { $0.exportRequest = completion }
    }

    /// COLMAP dataset (JPEG keyframes + ARKit poses + Gaussian centres) for msplat-ios & co.
    func requestDatasetExport(_ completion: @escaping (URL?) -> Void) {
        pending.update { $0.datasetRequest = completion }
    }

    func requestProfile(_ completion: @escaping (String) -> Void) {
        pending.update { $0.profileRequest = completion }
    }

    func stats() -> TrainerStats {
        var s = statsBox.get()
        s.gaussians = map.count
        return s
    }

    // MARK: - loop

    private func runLoop() {
        clearVoxels(wait: true)
        // Synthetic diagnostics would compete with the first live keyframes. Keep them available
        // to an Xcode run that explicitly requests them.
        if ProcessInfo.processInfo.arguments.contains("-mapping-diagnostics") {
            runSelfTest()
            runBenchmark()
        }
        while !stopFlag.get() {
            autoreleasepool { step() }
        }
        waitForInflight()
    }

    private func step() {
        if let pause = editPause.get() {
            guard pause.onReady != nil else {
                let requests = pending.update { work in
                    let requests = (work.exportRequest, work.datasetRequest)
                    work.exportRequest = nil
                    work.datasetRequest = nil
                    return requests
                }
                if let export = requests.0 { performExport(export) }
                if let export = requests.1 { performDatasetExport(export) }
                Thread.sleep(forTimeInterval: 0.005)
                return
            }
            // Drain the final exposures and pose corrections before publishing a frozen map.
            if pending.get().inputs.isEmpty && pending.get().anchorUpdates.isEmpty {
                waitForInflight()
                let ready = editPause.update { edit -> (() -> Void)? in
                    guard let callback = edit?.onReady else { return nil }
                    edit?.onReady = nil
                    return callback
                }
                ready?()
                return
            }
        }
        // v8.1: pick up a finished keyframe / prune and a finished detail pass without blocking
        resolvePending(wait: false)
        settleDetail(wait: false)
        // a keyframe and an anchor correction both need an exact map.count (no append still in flight)
        let mapSettled = pendingResolve == nil && detailCB == nil
        let ingestInFlight = pendingResolve?.isIngest == true
        let mappingAtStart = mappingEnabled.get()
        let work: StepWork = pending.update { w in
            let input: KeyframeInput? = (w.inputs.isEmpty || !mapSettled) ? nil : w.inputs.removeFirst()
            // Export a finished take only after its final queued keyframe has entered the map.
            let canExport = mappingAtStart || (input == nil && w.inputs.isEmpty && !ingestInFlight)
            let anchors = mapSettled ? w.anchorUpdates : [:]
            let result = StepWork(input: input, anchorUpdates: anchors, reset: w.resetRequested,
                                  export: canExport ? w.exportRequest : nil, dataset: canExport ? w.datasetRequest : nil, profile: w.profileRequest)
            if mapSettled { w.anchorUpdates = [:] }
            w.resetRequested = false
            if canExport {
                w.exportRequest = nil
                w.datasetRequest = nil
            }
            w.profileRequest = nil
            return result
        }
        if work.reset { performReset() }
        if !work.anchorUpdates.isEmpty { applyAnchorUpdates(work.anchorUpdates) }
        if let completion = work.export { performExport(completion) }
        if let completion = work.dataset { performDatasetExport(completion) }
        if let completion = work.profile { completion(performProfile()) }
        if let input = work.input {
            ingest(input)
            return
        }

        guard editPause.get() == nil else { return }
        let cfg = settings.get()
        let mapping = mappingEnabled.get()
        let refining = !mapping && !playgroundPaused.get() && cfg.refineWhenPaused && map.count > 0 && !keyframes.isEmpty
        if statsBox.get().refining != refining {
            statsBox.update { $0.refining = refining }
        }
        guard mapping || refining, map.count > 0, !keyframes.isEmpty else {
            Thread.sleep(forTimeInterval: 0.005)
            return
        }
        // v8.1: a prune swaps the parameter buffers when it finishes; nothing may train on the old set meanwhile
        if pendingResolve?.blocksTraining == true {
            Thread.sleep(forTimeInterval: 0.001)
            return
        }
        if pruneDue && pendingResolve == nil && detailCB == nil {
            pruneDue = false
            prune(cfg)
            return
        }

        let now = ProcessInfo.processInfo.systemUptime
        let thermal = ProcessInfo.processInfo.thermalState
        updateRateWindow(at: now, thermal: thermal)
        let thermalFactor: Double
        switch thermal {
        case .serious: thermalFactor = 0.5
        case .critical: thermalFactor = 0.2
        default: thermalFactor = 1
        }
        let stats = statsBox.get()
        let rate: Double
        if mapping {
            // v8.1: keep up to liveMaxInflight trainer command buffers queued (GPU-ordered by the timeline) so the
            // GPU does not idle while the next one is encoded. Poll instead of blocking so the next keyframe or
            // reset is picked up even while they finish.
            if gpuInflight >= max(1, cfg.liveMaxInflight) {
                Thread.sleep(forTimeInterval: 0.001)
                return
            }
            rate = liveTrainingBudget.rate(at: now, displayLoad: displayLoad.get(), lateFraction: displayLate.get(),
                                           estimatedGPU: stats.gpuMsPerIter, estimatedWall: stats.wallMsPerIter,
                                           share: cfg.gpuBudget, maximumRate: cfg.maxItersPerSecond,
                                           thermalFactor: thermalFactor)
            if rate <= 0 {
                Thread.sleep(forTimeInterval: 0.01)
                return
            }
        } else {
            if gpuInflight >= 2 {
                Thread.sleep(forTimeInterval: 0.001)
                return
            }
            // Offline refinement can use the original two-deep pipeline and broader GPU budget.
            let available = max(100.0, 1_000 * cfg.gpuBudgetPaused - displayLoad.get())
            rate = min(max(1, cfg.maxItersPerSecond) * thermalFactor,
                       stats.gpuMsPerIter > 0 ? max(2.0, available / stats.gpuMsPerIter) : .infinity)
        }
        let wait = lastIterTime + 1.0 / rate - now
        if wait > 0 {
            Thread.sleep(forTimeInterval: min(wait, 0.01))
            return
        }
        let before = iteration
        // no new detail pass while a keyframe or a prune waits for the append cursor to settle
        trainIteration(cfg, uniformSampling: !mapping, allowDetail: !pruneDue && pending.get().inputs.isEmpty)
        guard iteration != before else { return }
        lastIterTime = now
        rateWindowCount += 1
        if cfg.pruneInterval > 0 && iteration % cfg.pruneInterval == 0 { pruneDue = true }
    }

    private func updateRateWindow(at now: TimeInterval, thermal: ProcessInfo.ThermalState) {
        if rateWindowStart == 0 { rateWindowStart = now }
        if now - rateWindowStart >= 1.0 {
            let ips = Double(rateWindowCount) / (now - rateWindowStart)
            rateWindowStart = now
            rateWindowCount = 0
            let thermalText = MapTrainer.describe(thermal)
            let its = iteration
            // v5: HR / detail / pose-refinement summary for the HUD
            var corrMm: [Float] = [], corrDeg: [Float] = []
            var withHR = 0
            for k in keyframes {
                if k.hrY != nil { withHR += 1 }
                let c = k.refine.get().correction
                if c != matrix_identity_float4x4 {
                    corrMm.append(simd_length(c.translation) * 1000)
                    corrDeg.append(c.rotationAngle * 180 / .pi)
                }
            }
            corrMm.sort()
            corrDeg.sort()
            let detail = detailAddedTotal, crops = hrCropsTotal
            let detailRej = detailRejectedTotal, detailDef = detailDeferredTotal
            statsBox.update { s in
                s.itersPerSecond = ips
                s.iterations = its
                s.thermal = thermalText
                s.detailSeeds = detail
                s.detailRejected = detailRej
                s.detailDeferred = detailDef
                s.hrCrops = crops
                s.hrKeyframes = withHR
                s.poseCorrMm = corrMm.isEmpty ? 0 : corrMm[corrMm.count / 2]
                s.poseCorrDeg = corrDeg.isEmpty ? 0 : corrDeg[corrDeg.count / 2]
                s.poseRefined = corrMm.count
            }
        }
    }

    private static func describe(_ s: ProcessInfo.ThermalState) -> String {
        switch s {
        case .nominal: return "正常"
        case .fair: return "温热"
        case .serious: return "过热(降速)"
        case .critical: return "严重过热"
        @unknown default: return "未知"
        }
    }

    /// Blocking drain: only for reset, export, edit pause and diagnostics (never on the live path).
    private func waitForInflight() {
        lastCommitted?.waitUntilCompleted()
        lastCommitted = nil
        resolvePending(wait: true)
        settleDetail(wait: true)
    }

    // MARK: - v8.1 GPU timeline

    /// Trainer command buffer that starts on the GPU only after the previously committed one signalled.
    private func makeChainedCB(_ label: String) -> MTLCommandBuffer? {
        guard let cb = ctx.trainQueue.makeCommandBuffer() else { return nil }
        cb.label = label
        cb.encodeWaitForEvent(timeline, value: timelineValue)
        return cb
    }

    /// Signals the next timeline value after the buffer's work and commits. A failed buffer may never reach its
    /// signal, so its completion handler advances the timeline from the CPU (later buffers must not hang).
    @discardableResult
    private func commitChained(_ cb: MTLCommandBuffer) -> UInt64 {
        timelineValue += 1
        let value = timelineValue
        cb.encodeSignalEvent(timeline, value: value)
        let event = timeline
        cb.addCompletedHandler { buffer in
            if buffer.status == .error && event.signaledValue < value { event.signaledValue = value }
        }
        cb.commit()
        lastCommitted = cb
        return value
    }

    /// Trainer command buffers committed but not yet finished on the GPU.
    private var gpuInflight: Int { Int(timelineValue - min(timeline.signaledValue, timelineValue)) }

    /// Runs the pending ingest / prune result on this thread once its command buffer finished.
    /// Returns true when nothing is pending any more.
    @discardableResult
    private func resolvePending(wait: Bool) -> Bool {
        guard let p = pendingResolve else { return true }
        if wait { p.cb.waitUntilCompleted() } else if p.cb.status != .completed && p.cb.status != .error { return false }
        pendingResolve = nil
        p.apply(p.cb)
        return true
    }

    /// Copies raster.counts into resolveCounts at the end of `cb` (read by the resolve step).
    private func encodeCountsSnapshot(_ cb: MTLCommandBuffer) {
        guard let blit = cb.makeBlitCommandEncoder() else { return }
        blit.copy(from: raster.counts, sourceOffset: 0, to: resolveCounts, destinationOffset: 0,
                  size: min(raster.counts.length, resolveCounts.length))
        blit.endEncoding()
    }

    private func resolvedCount(_ slot: Int32) -> Int {
        Int(resolveCounts.contents().load(fromByteOffset: Int(slot) * 4, as: UInt32.self))
    }

    /// v5: the Gaussians a detail pass appended become part of the map once its command buffer completed
    /// (the append cursor lives in raster.counts; nothing else moves it between the pass and this read).
    private func settleDetail(wait: Bool) {
        guard let cb = detailCB else { return }
        if wait { cb.waitUntilCompleted() } else if cb.status != .completed && cb.status != .error { return }
        detailCB = nil
        guard cb.status == .completed else { return }
        let appended = Int(raster.counts.contents().load(fromByteOffset: Int(SP_COUNT_APPEND) * 4, as: UInt32.self))
        detailRejectedTotal += Int(raster.counts.contents().load(fromByteOffset: Int(SP_COUNT_DETAIL_REJECT) * 4, as: UInt32.self))
        detailDeferredTotal += Int(raster.counts.contents().load(fromByteOffset: Int(SP_COUNT_DETAIL_NOVIEW) * 4, as: UInt32.self))
        let before = map.count
        let now = min(appended, map.capacity)
        if now > before {
            map.setCount(now)
            detailAddedTotal += now - before
        }
    }

    private func applyCullSettings(_ cfg: SLAMSettings, to r: TrainingRasterizer) {
        r.cullMinValidFraction = cfg.cullMinValid
        r.cullRelMargin = cfg.cullRelMargin
        r.cullAbsMargin = cfg.cullAbsMargin
    }

    private func clearVoxels(wait: Bool) {
        guard let cb = makeChainedCB("clear voxels"), let enc = cb.makeComputeCommandEncoder() else { return }
        ctx.encodeFill(enc, buffer: voxelTable, value: 0, count: voxelEntries)
        enc.endEncoding()
        commitChained(cb)
        if wait { cb.waitUntilCompleted() }
    }

    /// Clears the voxel hash and re-inserts the voxels of all live Gaussians.
    private func rebuildVoxels(voxelMin: Float) {
        let n = map.count
        guard let cb = makeChainedCB("rebuild voxels"), let enc = cb.makeComputeCommandEncoder() else { return }
        ctx.encodeFill(enc, buffer: voxelTable, value: 0, count: voxelEntries)
        if n > 0 {
            enc.setBuffer(map.currentParams, offset: 0, index: 0)
            enc.setBuffer(voxelTable, offset: 0, index: 1)
            enc.setValue(UInt32(n), index: 2)
            enc.setValue(voxelMin, index: 3)
            enc.setValue(UInt32(voxelEntries - 1), index: 4)
            enc.setValue(max(0.0005, settings.get().detailVoxel), index: 5)
            enc.dispatch1D(voxelPSO, count: n)
        }
        enc.endEncoding()
        commitChained(cb)
    }

    // MARK: - keyframes

    private func makeTexture(_ cache: CVMetalTextureCache, _ pb: CVPixelBuffer, _ format: MTLPixelFormat,
                             plane: Int) -> CVMetalTexture? {
        let planar = CVPixelBufferIsPlanar(pb)
        let w = planar ? CVPixelBufferGetWidthOfPlane(pb, plane) : CVPixelBufferGetWidth(pb)
        let h = planar ? CVPixelBufferGetHeightOfPlane(pb, plane) : CVPixelBufferGetHeight(pb)
        var tex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, format, w, h, plane, &tex)
        return status == kCVReturnSuccess ? tex : nil
    }

    private func ingest(_ input: KeyframeInput) {
        let cfg = settings.get()
        // v8.1: no CPU wait. step() calls this only with no keyframe / prune result pending and no detail pass in
        // flight (they move the append cursor); the timeline runs it after the queued training buffers.
        guard let cache = textureCache,
              let yCV = makeTexture(cache, input.capturedImage, .r8Unorm, plane: 0),
              let cCV = makeTexture(cache, input.capturedImage, .rg8Unorm, plane: 1),
              let dCV = makeTexture(cache, input.depthMap, .r32Float, plane: 0),
              let fCV = makeTexture(cache, input.confidenceMap, .r8Uint, plane: 0),
              let yTex = CVMetalTextureGetTexture(yCV),
              let cTex = CVMetalTextureGetTexture(cCV),
              let dTex = CVMetalTextureGetTexture(dCV),
              let fTex = CVMetalTextureGetTexture(fCV) else { return }

        if cfg.recordDataset {
            recorder.record(id: input.id, pixelBuffer: input.capturedImage, depthMap: input.depthMap,
                            confidenceMap: input.confidenceMap, intrinsics: input.intrinsics,
                            timestamp: input.timestamp, scale: cfg.datasetScale)
        }

        let W = raster.width, H = raster.height
        let color = kfTextures.make(.rgba8Unorm, width: W, height: H, label: "kf\(input.id).color")
        let depth = kfTextures.make(.r16Float, width: W, height: H, label: "kf\(input.id).depth")
        let K = input.intrinsics.scaled(toWidth: W, height: H)
        let transform = earlyAnchorUpdates.removeValue(forKey: input.id) ?? input.arkitTransform
        let kf = Keyframe(id: input.id, color: color, depth: depth, arkitTransform: transform,
                          intrinsics: K, timestamp: input.timestamp)
        let depthW = dTex.width, depthH = dTex.height
        // v4.0: the keyframe's LiDAR goes into the TSDF (CPU copy into its frame buffers; GPU fusion below).
        // v8.1: safe without a wait: the previous keyframe's fusion finished before its result was resolved.
        let useTSDF = cfg.tsdfCarve && tsdf.loadFrame(depth: input.depthMap, confidence: input.confidenceMap)

        guard let cb = makeChainedCB("keyframe \(input.id)"), let enc = cb.makeComputeCommandEncoder() else { return }

        // 1. colour + depth at training resolution
        var ip = IngestParams()
        ip.outSize = SIMD2<UInt32>(UInt32(W), UInt32(H))
        ip.depthSize = SIMD2<UInt32>(UInt32(depthW), UInt32(depthH))
        ip.minConfidence = cfg.minConfidence
        ip.minDepth = cfg.minDepth
        ip.maxDepth = cfg.maxDepth
        enc.setTexture(yTex, index: 0)
        enc.setTexture(cTex, index: 1)
        enc.setTexture(dTex, index: 2)
        enc.setTexture(fTex, index: 3)
        enc.setTexture(color, index: 4)
        enc.setTexture(depth, index: 5)
        enc.setBytes(&ip, length: MemoryLayout<IngestParams>.stride, index: 0)
        enc.dispatch2D(ingestPSO, width: W, height: H)

        // 1b. (v5) HR copy for crop training: luma + half-resolution chroma (~1 MB at 960x720)
        if cfg.hrTraining {
            let (hw, hh) = cfg.hrSize
            let hy = kfTextures.make(.r8Unorm, width: hw, height: hh, label: "kf\(input.id).hrY")
            let hc = kfTextures.make(.rg8Unorm, width: hw / 2, height: hh / 2, label: "kf\(input.id).hrC")
            enc.setTexture(yTex, index: 0)
            enc.setTexture(cTex, index: 1)
            enc.setTexture(hy, index: 2)
            enc.setTexture(hc, index: 3)
            enc.dispatch2D(ingestHrPSO, width: hw, height: hh)
            kf.hrY = hy
            kf.hrC = hc
            kf.hrIntrinsics = input.intrinsics.scaled(toWidth: hw, height: hh)
            kf.hrErr.set([Float](repeating: -1, count: ((hw + 31) / 32) * ((hh + 31) / 32)))
        }

        // 2. render the current map from this keyframe (silhouette, depth, colour)
        let n = map.count
        applyCullSettings(cfg, to: raster)
        var cam = raster.makeCamera(pose: kf.pose, intrinsics: K, numGaussians: n)
        cam.useTex = cfg.useSurfelTex ? 1 : 0
        raster.encodeForward(enc, camera: cam, gaussians: map.currentParams, depth: depth, cull: cfg.cullOccluded,
                             texParams: map.currentTex)

        // 3. add Gaussians (≤ 1 per voxel) where the map does not explain the LiDAR + camera data
        ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_APPEND) * 4, value: UInt32(n), count: 1)
        let Kd = input.intrinsics.scaled(toWidth: depthW, height: depthH)
        let (c0, c1, c2) = kf.pose.camToWorld.rowsWithTranslation
        var dp = DensifyParams()
        dp.camRow0 = c0
        dp.camRow1 = c1
        dp.camRow2 = c2
        dp.depthIntrinsics = Kd.packed
        dp.trainIntrinsics = K.packed
        dp.depthSize = SIMD2<UInt32>(UInt32(depthW), UInt32(depthH))
        dp.trainSize = SIMD2<UInt32>(UInt32(W), UInt32(H))
        dp.stride = max(1, cfg.densifyStride)
        dp.minConfidence = cfg.minConfidence
        dp.capacity = UInt32(map.capacity)
        dp.ownerIndex = UInt32(input.id)
        dp.minDepth = cfg.minDepth
        dp.maxDepth = cfg.maxDepth
        dp.alphaThreshold = cfg.densifyAlpha
        dp.depthErrRel = cfg.densifyDepthRel
        dp.depthErrAbs = cfg.densifyDepthAbs
        dp.scaleFactor = cfg.densifyScaleFactor
        dp.normalFlatten = cfg.normalFlatten
        let o = min(max(cfg.initOpacity, 0.02), 0.98)
        dp.initOpacityLogit = log(o / (1 - o))
        dp.voxelMin = max(0.001, cfg.voxelMin)
        dp.voxelMask = UInt32(voxelEntries - 1)
        dp.colorErrThreshold = cfg.densifyColorErr
        dp.planarThreshold = cfg.largePlanarGaussians ? cfg.planarThreshold : 2.0
        dp.textureLow = cfg.textureLow
        dp.textureHigh = cfg.textureHigh
        dp.footprintFactor = cfg.footprintFactor
        dp.useFallback = cfg.densifyFallbackConfidence >= 0 ? 1 : 0
        dp.fallbackConfidence = UInt32(max(0, cfg.densifyFallbackConfidence))
        dp.farFillDepth = max(0, cfg.farFillDepth)
        dp.useInfront = cfg.densifyInfront ? 1 : 0
        dp.fallbackEdge = max(0, cfg.densifyFallbackEdge)
        dp.mixedRadius = cfg.mixedFilterRadius
        var vp = verifyParams(cfg, depthWidth: depthW, depthHeight: depthH,
                              rawRecovery: !cfg.useSmoothedDepth && input.usesRawDepth)
        let maxVerify = Int(SP_VERIFY_VIEWS)
        var verifyTextures: [MTLTexture?] = verifyViews.prefix(maxVerify).map { verifyRing[$0.slot] }
        while verifyTextures.count < maxVerify { verifyTextures.append(dTex) }    // unused slots (numViews)
        // v8.1: zeroed on the GPU (a CPU store could race a queued command buffer); before the densify bindings
        ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_VERIFY_REJECT) * 4, value: 0, count: 1)
        ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_VERIFY_CHECK) * 4, value: 0, count: 1)
        enc.setTexture(dTex, index: 0)
        enc.setTexture(fTex, index: 1)
        enc.setTexture(color, index: 2)
        enc.setTexture(yTex, index: 3)
        enc.setTexture(cTex, index: 4)
        enc.setBuffer(raster.outColor, offset: 0, index: 0)
        enc.setBuffer(raster.outDepth, offset: 0, index: 1)
        enc.setBuffer(map.currentParams, offset: 0, index: 2)
        enc.setBuffer(map.currentM, offset: 0, index: 3)
        enc.setBuffer(map.currentV, offset: 0, index: 4)
        enc.setBuffer(raster.counts, offset: 0, index: 5)
        enc.setBytes(&dp, length: MemoryLayout<DensifyParams>.stride, index: 6)
        enc.setBuffer(voxelTable, offset: 0, index: 7)
        enc.setBytes(&vp, length: MemoryLayout<VerifyParams>.stride, index: 8)
        enc.setBuffer(map.currentTex, offset: 0, index: 9)
        enc.setBuffer(map.currentTexM, offset: 0, index: 10)
        enc.setBuffer(map.currentTexV, offset: 0, index: 11)
        enc.setTextures(verifyTextures, range: 5..<(5 + maxVerify))
        let s = Int(dp.stride)
        enc.dispatch2D(densifyPSO, width: (W + s - 1) / s, height: (H + s - 1) / s)

        // 4. (v4.0) this keyframe's LiDAR joins the seed-check ring (after its own densification) and the TSDF
        let pushed = cfg.seedVerify && encodeVerifyPush(enc, cfg, depth: dTex, confidence: fTex, pose: kf.pose,
                                                         depthIntrinsics: Kd, usesRawDepth: input.usesRawDepth)
        if useTSDF { tsdf.encodeIntegrate(enc, camToWorld: kf.pose.camToWorld, depthIntrinsics: Kd.packed, cfg: cfg) }

        // 5. (v8.1) share of usable LiDAR pixels for the HUD, counted here instead of a CPU loop over the buffers
        let countLidar = fTex.width == depthW && fTex.height == depthH
        if countLidar {
            ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_LIDAR_VALID) * 4, value: 0, count: 1)
            var lv = LidarFilterParams()
            lv.size = SIMD2<UInt32>(UInt32(depthW), UInt32(depthH))
            lv.minConfidence = cfg.minConfidence
            lv.minDepth = cfg.minDepth
            lv.maxDepth = cfg.maxDepth
            enc.setTexture(dTex, index: 0)
            enc.setTexture(fTex, index: 1)
            enc.setBuffer(raster.counts, offset: 0, index: 0)
            enc.setBytes(&lv, length: MemoryLayout<LidarFilterParams>.stride, index: 1)
            enc.dispatch2D(lidarValidPSO, width: depthW, height: depthH)
        }
        enc.endEncoding()
        encodeCountsSnapshot(cb)

        // v8.1: no waitUntilCompleted. The keyframe joins the map when step() sees the buffer finished; training
        // meanwhile continues on the first `n` Gaussians (densify only appends behind them).
        let cvTextures = (yCV, cCV, dCV, fCV)       // CVMetalTextures must outlive the GPU work that samples them
        let lidarPixels = countLidar ? depthW * depthH : 0
        let verifyCount = Int(vp.numViews)
        pendingResolve = PendingResolve(cb: cb, blocksTraining: false, isIngest: true) { [unowned self] cb in
            withExtendedLifetime(cvTextures) {}
            self.finishIngest(cb, kf: kf, transform: transform, previousCount: n, verifyViews: verifyCount,
                              pushed: pushed, lidarPixels: lidarPixels, cfg: cfg)
        }
        commitChained(cb)
    }

    /// v8.1: second half of ingest, on the trainer thread after the keyframe's command buffer finished.
    private func finishIngest(_ cb: MTLCommandBuffer, kf: Keyframe, transform: simd_float4x4, previousCount n: Int,
                              verifyViews numViews: Int, pushed: Bool, lidarPixels: Int, cfg: SLAMSettings) {
        if cb.status != .completed {
            print("Keyframe command buffer failed: \(String(describing: cb.error))")
            kfTextures.recycle(kf)
            return
        }

        let appended = resolvedCount(SP_COUNT_APPEND)
        let newCount = min(appended, map.capacity)
        map.setCount(newCount)
        if numViews > 0 {
            let rej = resolvedCount(SP_COUNT_VERIFY_REJECT)
            let chk = resolvedCount(SP_COUNT_VERIFY_CHECK)
            verifyRejectedTotal += rej
            // most of this keyframe contradicts the stored views: a pose jump, not floaters -> do not let the
            // stale views veto the next keyframes (the holes left now are re-seeded by the next keyframe)
            if chk >= 2000 && Float(rej) > cfg.seedVerifyMaxReject * Float(chk) {
                verifyViews = pushed ? Array(verifyViews.prefix(1)) : []      // keep only this keyframe
                verifyFlushes += 1
            }
        }
        let lidarValid = lidarPixels > 0 ? Float(resolvedCount(SP_COUNT_LIDAR_VALID)) / Float(lidarPixels) : 0
        let rejected = verifyRejectedTotal, flushes = verifyFlushes
        let tsdfBlocks = tsdf.blockCount, tsdfOverflow = tsdf.overflowCount
        let kfGpuMs = (cb.gpuEndTime - cb.gpuStartTime) * 1000
        liveTrainingBudget.recordIngest(milliseconds: kfGpuMs, at: ProcessInfo.processInfo.systemUptime)

        if anchorKeyframeId < 0 { anchorKeyframeId = kf.id }
        keyframes.append(kf)
        keyframeById[kf.id] = kf
        kfTransforms[kf.id] = transform
        // v5 HR ring: only the newest hrMaxKeyframes keep their HR copy (v8.1: its textures go back to the pool)
        var withHR = 0
        for k in keyframes.reversed() where k.hrY != nil {
            withHR += 1
            if withHR > max(1, cfg.hrMaxKeyframes) {
                kfTextures.recycle(k.hrY)
                kfTextures.recycle(k.hrC)
                k.hrY = nil
                k.hrC = nil
            }
        }
        maxKeyframeId = max(maxKeyframeId, kf.id)
        if keyframes.count > cfg.effectiveMaxKeyframes {
            // evict a random older keyframe (keeps spatial coverage better than FIFO)
            let protectRecent = min(20, keyframes.count - 1)
            let victim = Int.random(in: 0..<(keyframes.count - protectRecent))
            let removed = keyframes.remove(at: victim)
            keyframeById[removed.id] = nil
            kfTextures.recycle(removed)
        }
        let kfCount = keyframes.count
        statsBox.update { st in
            st.keyframes = kfCount
            st.lastDensifyAdded = newCount - n
            st.lidarValid = lidarValid
            st.verifyRejected = rejected
            st.verifyFlushes = flushes
            st.tsdfBlocks = tsdfBlocks
            st.tsdfOverflow = tsdfOverflow
            st.keyframeGpuMs = kfGpuMs
        }
    }

    // MARK: - v4.0 multi-view seed check

    /// The views densification checks new seeds against: newest first, at most SP_VERIFY_VIEWS.
    private func verifyParams(_ cfg: SLAMSettings, depthWidth: Int, depthHeight: Int, rawRecovery: Bool) -> VerifyParams {
        var vp = VerifyParams()
        let views = cfg.seedVerify ? Array(verifyViews.prefix(Int(SP_VERIFY_VIEWS))) : []
        var r0 = [SIMD4<Float>](), r1 = [SIMD4<Float>](), r2 = [SIMD4<Float>](), kk = [SIMD4<Float>]()
        for v in views {
            let (a, b, c) = v.worldToCam.rowsWithTranslation
            r0.append(a); r1.append(b); r2.append(c); kk.append(v.intrinsics)
        }
        MapTrainer.fillRows(&vp.w2c0, r0)
        MapTrainer.fillRows(&vp.w2c1, r1)
        MapTrainer.fillRows(&vp.w2c2, r2)
        MapTrainer.fillRows(&vp.intrinsics, kk)
        vp.size = SIMD2<UInt32>(UInt32(depthWidth), UInt32(depthHeight))
        // all stored frames must have this LiDAR resolution (it never changes during a session)
        let sameSize = verifyRing.first.map { $0.width == depthWidth && $0.height == depthHeight } ?? false
        vp.numViews = sameSize ? UInt32(views.count) : 0
        // Temporally smoothed maps reuse previous observations. Only independent raw samples can fill holes.
        if rawRecovery && sameSize {
            for (i, view) in views.enumerated() where view.usesRawDepth && view.minConfidence >= max(1, cfg.minConfidence) {
                vp.recoveryViews |= UInt32(1) << i
            }
        }
        vp.checkFallback = cfg.seedVerifyFallback ? 1 : 0
        vp.tolAbs = cfg.seedVerifyTolAbs
        vp.tolRel = cfg.seedVerifyTolRel
        vp.minDepth = cfg.minDepth
        return vp
    }

    /// Stores the keyframe's filtered LiDAR depth in the ring (replacing the oldest of SP_VERIFY_VIEWS), unless
    /// the camera is within `seedVerifyBaseline` of the newest stored view. Encoded after densification.
    /// Returns whether the frame was stored.
    @discardableResult
    private func encodeVerifyPush(_ enc: MTLComputeCommandEncoder, _ cfg: SLAMSettings, depth: MTLTexture,
                                  confidence: MTLTexture, pose: CameraPose, depthIntrinsics Kd: Intrinsics,
                                  usesRawDepth: Bool) -> Bool {
        let center = pose.position
        if let newest = verifyViews.first, simd_length(center - newest.center) < cfg.seedVerifyBaseline { return false }
        if verifyRing.first.map({ $0.width != depth.width || $0.height != depth.height }) ?? true {
            verifyRing = (0..<Int(SP_VERIFY_VIEWS)).map { i in
                ctx.makeTexture(.r32Float, width: depth.width, height: depth.height, usage: [.shaderRead, .shaderWrite],
                                label: "verify.depth\(i)")
            }
            verifyViews.removeAll()
        }
        let slot: Int
        if verifyViews.count < Int(SP_VERIFY_VIEWS) {
            slot = (0..<Int(SP_VERIFY_VIEWS)).first { s in !verifyViews.contains { $0.slot == s } } ?? 0
        } else {
            let oldest = verifyViews.min { $0.order < $1.order }!
            slot = oldest.slot
            verifyViews.removeAll { $0.slot == slot }
        }
        var lp = LidarFilterParams()
        lp.size = SIMD2<UInt32>(UInt32(depth.width), UInt32(depth.height))
        lp.minConfidence = cfg.minConfidence
        lp.minDepth = cfg.minDepth
        lp.maxDepth = cfg.maxDepth
        enc.setTexture(depth, index: 0)
        enc.setTexture(confidence, index: 1)
        enc.setTexture(verifyRing[slot], index: 2)
        enc.setBytes(&lp, length: MemoryLayout<LidarFilterParams>.stride, index: 0)
        enc.dispatch2D(lidarFilterPSO, width: depth.width, height: depth.height)
        verifyOrder += 1
        verifyViews.insert(VerifyView(slot: slot, worldToCam: pose.worldToCam, intrinsics: Kd.packed, center: center,
                                      minConfidence: cfg.minConfidence, usesRawDepth: usesRawDepth, order: verifyOrder), at: 0)
        return true
    }

    // MARK: - v4.0 TSDF carving

    /// Gaussians whose centre lies in well-observed fused free space. v8.1: encoded into the prune command buffer
    /// (memory barrier after it, the parameters are untracked); the count is read on resolve. Returns whether encoded.
    private func encodeTSDFCarve(_ enc: MTLComputeCommandEncoder, _ cfg: SLAMSettings, count n: Int) -> Bool {
        guard cfg.tsdfCarve, cfg.tsdfCarveThreshold < 1, n > 0, tsdf.framesIntegrated > 0 else { return false }
        tsdf.encodeCarve(enc, params: map.currentParams, count: n, cfg: cfg)
        return true
    }

    private func sampleKeyframe(uniform: Bool) -> Keyframe {
        let n = keyframes.count
        if uniform { return keyframes[Int.random(in: 0..<n)] }
        // v8.1: recent keyframes that are still under-trained get a burst of attention. Under load
        // several keyframes can arrive between iterations; the old rule only boosted the newest one,
        // so a keyframe that was superseded before its ~40 iterations stayed blurry. Pick the least
        // trained of the last 8 (newest wins ties) until each has had its burst.
        var neediest: Keyframe?
        for k in keyframes[max(0, n - 8)..<n].reversed() where k.iterations < 40 {
            if k.iterations < (neediest?.iterations ?? Int.max) { neediest = k }
        }
        if let neediest, Float.random(in: 0..<1) < 0.6 { return neediest }
        let r = Float.random(in: 0..<1)
        if r < 0.5 { return keyframes[Int.random(in: max(0, n - 10)..<n)] }
        return keyframes[Int.random(in: 0..<n)]
    }

    // MARK: - optimisation

    private func trainIteration(_ cfg: SLAMSettings, uniformSampling: Bool, allowDetail: Bool = true) {
        settleDetail(wait: false)
        let kf = sampleKeyframe(uniform: uniformSampling)
        let n = map.count
        guard n > 0, let cb = makeChainedCB("train"), let enc = cb.makeComputeCommandEncoder() else { return }
        let slot = iteration % 4
        applyCullSettings(cfg, to: raster)
        let W = raster.width, H = raster.height
        let hrEligible = cfg.hrTraining && kf.hrY != nil && kf.hrC != nil &&
                         (kf.hrIntrinsics?.width ?? 0) >= W && (kf.hrIntrinsics?.height ?? 0) >= H
        let trainCrop = hrEligible && Float.random(in: 0..<1) < cfg.hrShare
        let ref = kf.refine.get()
        let pose = kf.pose
        var crop: (x0: Int, y0: Int, K: Intrinsics, hw: Int)?
        if trainCrop, let hrK = kf.hrIntrinsics {
            let (x0, y0) = pickCrop(kf, hrWidth: hrK.width, hrHeight: hrK.height)
            let K = Intrinsics(fx: hrK.fx, fy: hrK.fy, cx: hrK.cx - Float(x0), cy: hrK.cy - Float(y0), width: W, height: H)
            crop = (x0, y0, K, hrK.width)
        }
        var cam = raster.makeCamera(pose: pose, intrinsics: crop?.K ?? kf.intrinsics, numGaussians: n)
        cam.useTex = cfg.useSurfelTex ? 1 : 0
        if cfg.randomBackground {
            cam.background = SIMD4<Float>(Float.random(in: 0...1), Float.random(in: 0...1), Float.random(in: 0...1), 0)
        }
        let fullPass = crop != nil || !cfg.sparseTraining || iteration % max(1, cfg.sparseFullEvery) == 0
        let mask: [UInt8]? = fullPass ? nil : sparseMask(kf, cfg)
        let activeShare = mask.map { m in Float(m.reduce(0) { $0 + Int($1) }) / Float(max(1, m.count)) } ?? 1
        raster.encodeForward(enc, camera: cam, gaussians: map.currentParams, depth: crop == nil ? kf.depth : nil,
                             cull: crop == nil && cfg.cullOccluded, mask: mask, texParams: map.currentTex)
        let useExposure = cfg.exposureComp
        let gain = useExposure ? ref.gain : SIMD3<Float>(repeating: 1)
        let offset = useExposure ? ref.b : SIMD3<Float>(repeating: 0)
        let cropTarget = crop.flatMap { c -> TrainingRasterizer.CropTarget? in
            guard let y = kf.hrY, let cc = kf.hrC else { return nil }
            return TrainingRasterizer.CropTarget(hrY: y, hrC: cc, origin: SIMD2<UInt32>(UInt32(c.x0), UInt32(c.y0)),
                                                 depthScale: Float(kf.intrinsics.width) / Float(c.hw))
        }
        raster.encodeLoss(enc, keyframe: kf, slot: slot, colorWeight: cfg.colorWeight,
                          depthWeight: cropTarget != nil ? cfg.hrDepthWeight : cfg.depthWeight,
                          noDepthColorWeight: cfg.noDepthColorWeight, background: cam.background, mask: mask,
                          crop: cropTarget, exposure: useExposure ? (gain, offset) : nil,
                          normDepth: cfg.normDepthLoss)
        if crop == nil && iteration % 8 == 0 { raster.encodePreview(enc, keyframe: kf) }

        // v5 detail seeds on this crop's render (one pass in flight at a time; counted by settleDetail)
        var detailEncoded = false
        if let c = crop, let target = cropTarget, cfg.detailSeeds, detailCB == nil, allowDetail,
           pendingResolve == nil, n < map.capacity,
           (kf.hrCrops + 1) % max(1, cfg.detailEvery) == 0 {
            encodeDetail(enc, cfg, kf: kf, pose: pose, K: c.K, target: target, gain: gain, offset: offset, count: n)
            detailEncoded = true
        }

        // v5 keyframe pose refinement (the first keyframe of the map stays fixed)
        let refinePose = cfg.poseRefine && kf.id != anchorKeyframeId && kf.iterations >= cfg.poseWarmup
        var ap = cfg.adamParams
        ap.posePartials = refinePose ? 1 : 0
        // the loss compares gain * render + T * background: backward's T term uses background / gain
        var camB = cam
        camB.distWeight = cfg.distWeight > 0 ? cfg.distWeight / Float(W * H) : 0
        if useExposure {
            camB.background = SIMD4<Float>(cam.background.x / gain.x, cam.background.y / gain.y, cam.background.z / gain.z, 0)
        }
        let poseOffset = slot * poseGroups * Int(SP_POSE_STRIDE) * 4
        raster.encodeBackwardAndStep(enc, camera: camB, params: map.currentParams, adamM: map.currentM,
                                     adamV: map.currentV, adam: ap,
                                     posePartials: refinePose ? (posePartials, poseOffset) : nil,
                                     mask: mask, texParams: map.currentTex, texM: map.currentTexM, texV: map.currentTexV)
        enc.endEncoding()

        let box = statsBox
        let lastDone = lastTrainCompletion
        let rasterRef = raster
        let committed = CACurrentMediaTime()
        let poseBuf = posePartials
        let groups = min(poseGroups, (n + adamGroupWidth - 1) / adamGroupWidth)
        let lrT = Double(cfg.poseLrT), lrR = Double(cfg.poseLrR)
        let fixedExposure = kf.id == anchorKeyframeId
        let cropOrigin = crop.map { ($0.x0, $0.y0) }
        cb.addCompletedHandler { buffer in
            if buffer.status == .completed {
                let errs = rasterRef.tileErrors(slot: slot)
                if let co = cropOrigin {
                    let x0 = co.0, y0 = co.1
                    // HR error grid (32x32 HR cells) from the crop's tiles
                    kf.hrErr.update { cells in
                        guard let hk = kf.hrIntrinsics, !cells.isEmpty else { return }
                        let cellsX = (hk.width + 31) / 32
                        var sum = [Float](repeating: 0, count: cells.count), cnt = [Float](repeating: 0, count: cells.count)
                        for t in 0..<errs.count {
                            let hx = x0 + (t % rasterRef.tilesX) * 16 + 8, hy = y0 + (t / rasterRef.tilesX) * 16 + 8
                            let c = (hy / 32) * cellsX + hx / 32
                            if hx < hk.width && hy < hk.height && c < cells.count { sum[c] += errs[t]; cnt[c] += 1 }
                        }
                        for c in 0..<cells.count where cnt[c] > 0 { cells[c] = sum[c] / cnt[c] }
                    }
                } else {
                    // remember where this keyframe still has error (trained tiles only)
                    kf.tileErr.update { stored in
                        if stored.count != errs.count { stored = [Float](repeating: -1, count: errs.count) }
                        for t in 0..<errs.count where mask == nil || mask![t] != 0 { stored[t] = errs[t] }
                    }
                }
                if useExposure && !fixedExposure {
                    let g = rasterRef.exposureGradients(slot: slot)
                    kf.refine.update { $0.exposureStep(ga: g.ga, gb: g.gb) }
                }
                if refinePose && groups > 0 {
                    let p = poseBuf.contents().advanced(by: poseOffset).bindMemory(to: Float.self,
                                                                                    capacity: groups * Int(SP_POSE_STRIDE))
                    var g6 = [Double](repeating: 0, count: 6)
                    var touched: Double = 0
                    for q in 0..<groups {
                        for k in 0..<6 { g6[k] += Double(p[q * Int(SP_POSE_STRIDE) + k]) }
                        touched += Double(p[q * Int(SP_POSE_STRIDE) + 6])
                    }
                    if touched > 0 && g6.allSatisfy({ $0.isFinite }) {
                        kf.refine.update { $0.poseStep(g6, lrT: lrT, lrR: lrR) }
                    }
                }
                let gpuMs = (buffer.gpuEndTime - buffer.gpuStartTime) * 1000
                // v8.1: with two buffers queued, count only the time since the previous one finished
                let done = CACurrentMediaTime()
                let wallMs = (done - max(committed, lastDone.get())) * 1000
                lastDone.set(done)
                let inst = rasterRef.lastInstanceCount
                let t = (mask == nil && cropOrigin == nil) ? rasterRef.lossTotals(slot: slot) : nil
                box.update { s in
                    if let t = t {          // image statistics only from full low-resolution passes
                        let np = Float(rasterRef.width * rasterRef.height)
                        let mse = t.sq / (3 * np)
                        let covMse = t.covCount > 0 ? t.covSq / (3 * t.covCount) : 0
                        s.l1 = t.l1 / (3 * np)
                        s.psnr = mse > 0 ? -10 * log10(mse) : 99
                        s.psnrCovered = covMse > 0 ? -10 * log10(covMse) : 0
                        s.depthL1 = t.depthCount > 0 ? t.depthL1 / t.depthCount : 0
                        s.depthCovered = t.covDepthCount > 0 ? t.covDepth / t.covDepthCount : 0
                        s.coverage = t.alpha / np
                    }
                    if cropOrigin != nil {          // v5: PSNR of the HR crops (display-resolution fit)
                        let t2 = rasterRef.lossTotals(slot: slot)
                        let np = Float(rasterRef.width * rasterRef.height)
                        let mse = t2.sq / (3 * np)
                        let p = mse > 0 ? -10 * log10(mse) : 99
                        s.psnrHR = s.psnrHR == 0 ? p : 0.95 * s.psnrHR + 0.05 * p
                    }
                    s.gpuMsPerIter = s.gpuMsPerIter == 0 ? gpuMs : 0.9 * s.gpuMsPerIter + 0.1 * gpuMs
                    s.wallMsPerIter = s.wallMsPerIter == 0 ? wallMs : 0.9 * s.wallMsPerIter + 0.1 * wallMs
                    s.instances = inst
                    s.activeTiles = activeShare
                }
            } else {
                print("Training command buffer failed: \(String(describing: buffer.error))")
            }
        }
        commitChained(cb)
        if detailEncoded { detailCB = cb }
        iteration += 1
        kf.iterations += 1
        if crop != nil {
            kf.hrCrops += 1
            hrCropsTotal += 1
        }
    }

    /// v5: crop origin for a keyframe's HR copy, the centre drawn from its HR error grid (unknown cells first).
    private func pickCrop(_ kf: Keyframe, hrWidth hw: Int, hrHeight hh: Int) -> (Int, Int) {
        let W = raster.width, H = raster.height
        let cells = kf.hrErr.get()
        let cellsX = (hw + 31) / 32
        var cell = 0
        if !cells.isEmpty {
            var total: Float = 0
            for e in cells { total += e < 0 ? 0.2 : e + 0.005 }
            var r = Float.random(in: 0..<max(total, 1e-6))
            for (i, e) in cells.enumerated() {
                r -= e < 0 ? 0.2 : e + 0.005
                cell = i
                if r <= 0 { break }
            }
        }
        let cx = (cell % cellsX) * 32 + 16 + Int.random(in: -16...16)
        let cy = (cell / cellsX) * 32 + 16 + Int.random(in: -16...16)
        return (min(max(0, cx - W / 2), hw - W), min(max(0, cy - H / 2), hh - H))
    }

    /// v5: encodes detail_seeds on the current (crop) render; appends at counts[SP_COUNT_APPEND] from `count`.
    private func encodeDetail(_ enc: MTLComputeCommandEncoder, _ cfg: SLAMSettings, kf: Keyframe, pose: CameraPose,
                              K: Intrinsics, target: TrainingRasterizer.CropTarget, gain: SIMD3<Float>,
                              offset: SIMD3<Float>, count n: Int) {
        ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_APPEND) * 4, value: UInt32(n), count: 1)
        ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_DETAIL) * 4, value: 0, count: 1)
        ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_DETAIL_REJECT) * 4, value: 0, count: 2)
        let (c0, c1, c2) = pose.camToWorld.rowsWithTranslation
        var dp = DetailParams()
        dp.camRow0 = c0
        dp.camRow1 = c1
        dp.camRow2 = c2
        dp.cropIntrinsics = K.packed
        dp.expGain = SIMD4<Float>(gain, 0)
        dp.expOffset = SIMD4<Float>(offset, 0)
        dp.imageSize = SIMD2<UInt32>(UInt32(raster.width), UInt32(raster.height))
        dp.cropOrigin = target.origin
        dp.depthScale = target.depthScale
        dp.errThreshold = cfg.detailErr
        dp.texThreshold = cfg.detailTex
        dp.depthTol = cfg.detailDepthTol
        dp.voxel = max(0.0005, cfg.detailVoxel)
        dp.scale = cfg.detailScale
        dp.normalFlatten = cfg.normalFlatten
        let o = min(max(cfg.detailOpacity, 0.02), 0.98)
        dp.opacityLogit = log(o / (1 - o))
        dp.block = 4
        dp.maxSeeds = cfg.detailMax
        dp.capacity = UInt32(map.capacity)
        dp.ownerIndex = UInt32(kf.id)
        dp.voxelMask = UInt32(voxelEntries - 1)
        dp.minDepth = cfg.minDepth
        // v5.1 multi-view check: the nearest other keyframes (in insertion order) that still hold an HR copy
        let maxViews = Int(SP_DETAIL_VIEWS)
        var views: [Keyframe] = []
        if cfg.detailVerifyViews > 0, let me = keyframes.firstIndex(where: { $0 === kf }) {
            var d = 1
            while views.count < min(maxViews, cfg.detailVerifyViews) && (me - d >= 0 || me + d < keyframes.count) {
                for j in [me - d, me + d] where j >= 0 && j < keyframes.count && views.count < min(maxViews, cfg.detailVerifyViews) {
                    if keyframes[j].hrY != nil && keyframes[j].hrC != nil && keyframes[j].hrIntrinsics != nil { views.append(keyframes[j]) }
                }
                d += 1
            }
        }
        var r0 = [SIMD4<Float>](), r1 = [SIMD4<Float>](), r2 = [SIMD4<Float>](), kk = [SIMD4<Float>]()
        for v in views {
            let (a, b, c) = v.pose.worldToCam.rowsWithTranslation
            r0.append(a); r1.append(b); r2.append(c)
            kk.append(v.hrIntrinsics!.packed)
        }
        MapTrainer.fillRows(&dp.vRow0, r0)
        MapTrainer.fillRows(&dp.vRow1, r1)
        MapTrainer.fillRows(&dp.vRow2, r2)
        MapTrainer.fillRows(&dp.vIntrinsics, kk)
        dp.numViews = UInt32(views.count)
        dp.verifyNeed = cfg.detailVerifyNeed
        dp.verifyTol = cfg.detailVerifyTol
        dp.viewDepthScale = target.depthScale
        enc.setBuffer(raster.outColor, offset: 0, index: 0)
        enc.setBuffer(raster.outDepth, offset: 0, index: 1)
        enc.setBuffer(map.currentParams, offset: 0, index: 2)
        enc.setBuffer(map.currentM, offset: 0, index: 3)
        enc.setBuffer(map.currentV, offset: 0, index: 4)
        enc.setBuffer(raster.counts, offset: 0, index: 5)
        enc.setBytes(&dp, length: MemoryLayout<DetailParams>.stride, index: 6)
        enc.setBuffer(voxelTable, offset: 0, index: 7)
        enc.setBuffer(map.currentTex, offset: 0, index: 8)
        enc.setBuffer(map.currentTexM, offset: 0, index: 9)
        enc.setBuffer(map.currentTexV, offset: 0, index: 10)
        enc.setTexture(target.hrY, index: 0)
        enc.setTexture(target.hrC, index: 1)
        enc.setTexture(kf.depth, index: 2)
        for i in 0..<maxViews {            // unused slots get this keyframe's textures (numViews limits the loop)
            let v = i < views.count ? views[i] : nil
            enc.setTexture(v?.hrY ?? target.hrY, index: 3 + i)
            enc.setTexture(v?.hrC ?? target.hrC, index: 3 + maxViews + i)
            enc.setTexture(v?.depth ?? kf.depth, index: 3 + 2 * maxViews + i)
        }
        enc.dispatch2D(detailPSO, width: raster.width / 4, height: raster.height / 4)
    }

    /// One byte per tile: 1 where the keyframe's last measured error is high, unknown, or picked
    /// at random; nil when every tile would be active anyway.
    private func sparseMask(_ kf: Keyframe, _ cfg: SLAMSettings) -> [UInt8]? {
        let errs = kf.tileErr.get()
        guard errs.count == raster.numTiles, errs.count <= TrainingRasterizer.maxMaskBytes else { return nil }
        var mask = [UInt8](repeating: 1, count: errs.count)
        var off = 0
        for t in 0..<errs.count {
            let e = errs[t]
            if e >= 0 && e <= cfg.sparseTileError && Float.random(in: 0..<1) >= cfg.sparseExplore {
                mask[t] = 0
                off += 1
            }
        }
        return off == 0 ? nil : mask
    }

    /// v8.1: TSDF carve, floater carve, prune flags, scan and compaction in ONE command buffer (memory barriers
    /// where a stage rewrites the untracked parameters), previously four buffers with a CPU wait after each.
    /// The buffer swap happens on resolve. step() calls this only with nothing else pending, so map.count is exact.
    private func prune(_ cfg: SLAMSettings) {
        let n = map.count
        guard n > 0, let cb = makeChainedCB("prune"), let enc = cb.makeComputeCommandEncoder() else { return }
        let tsdfCarving = encodeTSDFCarve(enc, cfg, count: n)
        if tsdfCarving { enc.memoryBarrier(scope: .buffers) }
        let carving = encodeCarveFloaters(enc, cfg, count: n)
        if carving { enc.memoryBarrier(scope: .buffers) }
        var pp = PruneParams()
        pp.numGaussians = UInt32(n)
        pp.minOpacity = cfg.pruneMinOpacity
        pp.maxScale = cfg.pruneMaxScale
        enc.setBuffer(map.currentParams, offset: 0, index: 0)
        enc.setBuffer(map.keepFlags, offset: 0, index: 1)
        enc.setBytes(&pp, length: MemoryLayout<PruneParams>.stride, index: 2)
        enc.dispatch1D(prunePSO, count: n)

        scan.encode(enc, input: map.keepFlags, output: map.keepIndex, count: .cpu(UInt32(n)), counts: raster.counts,
                    totalSlot: UInt32(SP_COUNT_KEEP), clampSlot: UInt32(SP_COUNT_KEEP), clampMax: UInt32.max)

        let other = map.otherIndex
        enc.setBuffer(map.currentParams, offset: 0, index: 0)
        enc.setBuffer(map.currentM, offset: 0, index: 1)
        enc.setBuffer(map.currentV, offset: 0, index: 2)
        enc.setBuffer(map.params[other], offset: 0, index: 3)
        enc.setBuffer(map.adamM[other], offset: 0, index: 4)
        enc.setBuffer(map.adamV[other], offset: 0, index: 5)
        enc.setBuffer(map.keepFlags, offset: 0, index: 6)
        enc.setBuffer(map.keepIndex, offset: 0, index: 7)
        enc.setValue(UInt32(n), index: 8)
        enc.setBuffer(map.currentTex, offset: 0, index: 9)
        enc.setBuffer(map.currentTexM, offset: 0, index: 10)
        enc.setBuffer(map.currentTexV, offset: 0, index: 11)
        enc.setBuffer(map.texParams[other], offset: 0, index: 12)
        enc.setBuffer(map.texM[other], offset: 0, index: 13)
        enc.setBuffer(map.texV[other], offset: 0, index: 14)
        enc.dispatch1D(compactPSO, count: n)
        enc.endEncoding()
        encodeCountsSnapshot(cb)
        pendingResolve = PendingResolve(cb: cb, blocksTraining: true, isIngest: false) { [unowned self] cb in
            self.finishPrune(cb, cfg: cfg, previousCount: n, tsdfCarving: tsdfCarving, carving: carving)
        }
        commitChained(cb)
    }

    private func finishPrune(_ cb: MTLCommandBuffer, cfg: SLAMSettings, previousCount n: Int,
                             tsdfCarving: Bool, carving: Bool) {
        guard cb.status == .completed else {
            print("Prune command buffer failed: \(String(describing: cb.error))")
            return
        }
        if tsdfCarving {
            // whole prune pass now (carving + compaction share one buffer)
            let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1000
            let carved = tsdf.carvedLast        // nothing else touches the TSDF while a prune is pending
            tsdfCarvedTotal += carved
            let total = tsdfCarvedTotal
            statsBox.update { $0.tsdfCarveMs = ms; $0.tsdfCarved = total }
        }
        if carving {
            let carved = resolvedCount(SP_COUNT_CARVED)
            if carved > 0 {
                carvedTotal += carved
                let total = carvedTotal
                statsBox.update { $0.carved = total }
            }
        }
        let kept = resolvedCount(SP_COUNT_KEEP)
        if kept <= n {
            map.swapAfterCompaction(newCount: kept)
            rebuildVoxels(voxelMin: max(0.001, cfg.voxelMin))
        }
    }

    // MARK: - floaters (LiDAR free-space carving)

    /// Copies up to 16 rows into a fixed-size C array member (imported into Swift as a tuple).
    private static func fillRows<T>(_ tuple: inout T, _ rows: [SIMD4<Float>]) {
        withUnsafeMutableBytes(of: &tuple) { raw in
            let p = raw.bindMemory(to: SIMD4<Float>.self)
            for i in 0..<min(rows.count, p.count) { p[i] = rows[i] }
        }
    }

    /// Removes Gaussians that several keyframes' LiDAR shows to be floating in free space (ghosts of
    /// people who moved, seeds on depth-edge "flying pixels", duplicated layers). Runs before each prune
    /// on the 8 newest + 8 random keyframes. v8.1: encoded into the prune command buffer; returns whether encoded
    /// (the number removed is read from SP_COUNT_CARVED on resolve).
    private func encodeCarveFloaters(_ enc: MTLComputeCommandEncoder, _ cfg: SLAMSettings, count n: Int) -> Bool {
        let maxViews = Int(SP_CARVE_VIEWS)
        let want = min(max(cfg.carveViews, 2), maxViews)
        guard cfg.carveFloaters, n > 0, keyframes.count >= 2 else { return false }
        let newest = min(keyframes.count, max(1, want / 2))
        var views = Array(keyframes.suffix(newest))
        var pool = Array(keyframes.dropLast(newest))
        pool.shuffle()
        views.append(contentsOf: pool.prefix(max(0, want - views.count)))
        var cp = CarveParams()
        var r0 = [SIMD4<Float>](), r1 = [SIMD4<Float>](), r2 = [SIMD4<Float>](), kk = [SIMD4<Float>]()
        for kf in views {
            let (a, b, c) = kf.pose.worldToCam.rowsWithTranslation
            r0.append(a); r1.append(b); r2.append(c); kk.append(kf.intrinsics.packed)
        }
        MapTrainer.fillRows(&cp.w2c0, r0)
        MapTrainer.fillRows(&cp.w2c1, r1)
        MapTrainer.fillRows(&cp.w2c2, r2)
        MapTrainer.fillRows(&cp.intrinsics, kk)
        cp.size = SIMD2<UInt32>(UInt32(raster.width), UInt32(raster.height))
        cp.numViews = UInt32(views.count)
        cp.numGaussians = UInt32(n)
        cp.marginAbs = cfg.carveMarginAbs
        cp.marginRel = cfg.carveMarginRel
        cp.minViolations = UInt32(max(1, cfg.carveMinViolations))
        cp.supportRatio = cfg.carveSupportRatio
        ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_CARVED) * 4, value: 0, count: 1)
        var textures: [MTLTexture?] = views.map { $0.depth }
        while textures.count < maxViews { textures.append(views[0].depth) }
        enc.setBuffer(map.currentParams, offset: 0, index: 0)
        enc.setBytes(&cp, length: MemoryLayout<CarveParams>.stride, index: 1)
        enc.setBuffer(raster.counts, offset: 0, index: 2)
        enc.setTextures(textures, range: 0..<maxViews)
        enc.dispatch1D(carvePSO, count: n)
        return true
    }

    // MARK: - loop closure (ARKit anchor refinement)

    private func applyAnchorUpdates(_ updates: [Int: simd_float4x4]) {
        guard maxKeyframeId >= 0 else {
            for (id, t) in updates { earlyAnchorUpdates[id] = t }
            return
        }
        let slots = maxKeyframeId + 1
        var corrections = [KFCorrection](repeating: KFCorrection(), count: slots)
        var active = 0
        var largeCorrection = false
        for (id, newT) in updates {
            guard let oldT = kfTransforms[id] else {
                earlyAnchorUpdates[id] = newT        // keyframe not ingested yet
                continue
            }
            let delta = newT * oldT.inverse
            if simd_length(delta.translation) < 0.002 && delta.rotationAngle < 0.002 { continue }
            if simd_length(delta.translation) > 0.02 || delta.rotationAngle > 0.0175 { largeCorrection = true }
            kfTransforms[id] = newT
            keyframeById[id]?.arkitTransform = newT
            let (r0, r1, r2) = delta.rowsWithTranslation
            var c = KFCorrection()
            c.row0 = r0
            c.row1 = r1
            c.row2 = r2
            c.quat = delta.quaternionWXYZ
            c.active = 1
            corrections[id] = c
            active += 1
        }
        let n = map.count
        guard active > 0, n > 0,
              let buf = ctx.device.makeBuffer(bytes: corrections,
                                              length: corrections.count * MemoryLayout<KFCorrection>.stride,
                                              options: .storageModeShared) else { return }
        // v8.1: the parameter buffers are untracked; the timeline runs this after the queued Adam steps and before
        // the next ones, so nothing waits here. step() applies corrections only when map.count is exact (no
        // keyframe, prune or detail append in flight), which also leaves the TSDF idle for tsdf.reset() below.
        guard let cb = makeChainedCB("anchor corrections"), let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setBuffer(map.currentParams, offset: 0, index: 0)
        enc.setBuffer(buf, offset: 0, index: 1)
        enc.setValue(UInt32(n), index: 2)
        enc.setValue(UInt32(slots), index: 3)
        enc.dispatch1D(correctionPSO, count: n)
        enc.endEncoding()
        // v8.1: once the moved positions are on the GPU, the display drops its reused order and chunk bounds
        let movedMap = map
        cb.addCompletedHandler { _ in movedMap.noteGeometryMoved() }
        commitChained(cb)
        correctionCount += active
        let total = correctionCount
        statsBox.update { $0.corrections = total }
        // v4.0: the TSDF and the seed-check ring were built with the old poses; after a correction of more than
        // 2 cm / 1 deg their free space no longer matches the moved Gaussians -> start them again (carving pauses
        // until new keyframes have observed the free space tsdfCarveWeight times)
        if largeCorrection {
            tsdf.reset()
            verifyViews.removeAll()
        }
    }

    // MARK: - reset / export

    private func performReset() {
        waitForInflight()
        pruneDue = false
        for k in keyframes { kfTextures.recycle(k) }
        keyframes.removeAll()
        keyframeById.removeAll()
        kfTransforms.removeAll()
        earlyAnchorUpdates.removeAll()
        maxKeyframeId = -1
        iteration = 0
        lastIterTime = 0
        rateWindowStart = 0
        rateWindowCount = 0
        liveTrainingBudget = LiveTrainingBudget()
        displayLate.set(0)
        correctionCount = 0
        carvedTotal = 0
        verifyViews.removeAll()
        verifyRejectedTotal = 0
        verifyFlushes = 0
        tsdf.reset()
        tsdfCarvedTotal = 0
        anchorKeyframeId = -1
        detailAddedTotal = 0
        detailRejectedTotal = 0
        detailDeferredTotal = 0
        hrCropsTotal = 0
        map.setCount(0)
        recorder.reset()
        let cfg = settings.get()
        if cfg.trainWidth != raster.width || cfg.trainHeight != raster.height {
            raster = TrainingRasterizer(ctx: ctx, width: cfg.trainWidth, height: cfg.trainHeight,
                                        capacity: map.capacity, maxInstances: cfg.effectiveMaxTrainInstances)
            previewBox.set((raster.preview, Float(raster.width) / Float(raster.height)))
        }
        clearVoxels(wait: false)        // v8.1: ordered before the next keyframe by the timeline
        let previous = statsBox.get()
        var fresh = TrainerStats()
        fresh.instanceCapacity = cfg.effectiveMaxTrainInstances
        fresh.tsdfMaxBlocks = tsdf.maxBlocks
        fresh.selfTest = previous.selfTest
        fresh.selfTestPassed = previous.selfTestPassed
        fresh.benchmark = previous.benchmark
        fresh.profile = previous.profile
        statsBox.set(fresh)
    }

    private func performExport(_ completion: @escaping (URL?) -> Void) {
        waitForInflight()
        let gaussians = map.copyParameters()
        DispatchQueue.global(qos: .userInitiated).async {
            let fmt = DateFormatter()
            fmt.dateFormat = "yyyyMMdd_HHmmss"
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            let url = docs.appendingPathComponent("SplatSLAM_\(fmt.string(from: Date())).ply")
            do {
                try PLYExporter.write(gaussians, to: url)
                completion(url)
            } catch {
                print("PLY export failed: \(error)")
                completion(nil)
            }
        }
    }

    private func performDatasetExport(_ completion: @escaping (URL?) -> Void) {
        waitForInflight()
        // v5: keyframes still in memory export their refined pose (ARKit convention), the others ARKit's
        var transforms = kfTransforms
        for k in keyframes where k.refine.get().correction != matrix_identity_float4x4 {
            transforms[k.id] = k.pose.camToWorld * kFlipYZ
        }
        recorder.export(transforms: transforms, gaussians: map.copyParameters(), completion: completion)
    }

    // MARK: - profiling

    private struct TileStats {
        var visible = 0
        var p50 = 0
        var p90 = 0
        var maxTile = 0
        var rangeSum = 0          // sum of all tile range lengths; must equal the instance count
        var uncovered: Float = 0
    }

    private func timedRun(_ body: (MTLComputeCommandEncoder) -> Void) -> Double? {
        guard let cb = ctx.trainQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return nil }
        body(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return nil }
        return (cb.gpuEndTime - cb.gpuStartTime) * 1000
    }

    /// One training iteration with every stage in its own command buffer (GPU ms per stage), plus
    /// per-tile list statistics read back after the forward pass.
    private func profileStages(_ r: TrainingRasterizer, camera: RasterCamera, keyframe kf: Keyframe,
                               params: MTLBuffer, adamM: MTLBuffer, adamV: MTLBuffer, cfg: SLAMSettings,
                               cull: Bool, texParams: MTLBuffer? = nil, texM: MTLBuffer? = nil,
                               texV: MTLBuffer? = nil) -> (rows: [(String, Double)], stats: TileStats) {
        var rows: [(String, Double)] = []
        var cam = camera
        cam.useTex = (cfg.useSurfelTex && texParams != nil) ? 1 : 0
        _ = timedRun { r.encodeForward($0, camera: cam, gaussians: params, depth: kf.depth, cull: cull, texParams: texParams) }
        if cull {
            rows.append(("LiDAR 遮挡界", timedRun { r.encodeTileDepth($0, depth: kf.depth, cull: true) } ?? -1))
            cam.cullTiles = 1
        } else {
            cam.cullTiles = 0
        }
        let c = cam
        rows.append(("投影+剔除", timedRun { r.encodePreprocess($0, camera: c, gaussians: params) } ?? -1))
        rows.append(("前缀和+实例键", timedRun { r.encodeBinning($0, camera: c) } ?? -1))
        rows.append(("基数排序 3 轮", timedRun { r.encodeSort($0) } ?? -1))
        rows.append(("tile 范围+前向", timedRun { r.encodeRender($0, camera: c, texParams: texParams) } ?? -1))
        let stats = tileStatistics(r, n: Int(c.numGaussians))
        rows.append(("损失", timedRun {
            r.encodeLoss($0, keyframe: kf, slot: 0, colorWeight: cfg.colorWeight, depthWeight: cfg.depthWeight,
                         noDepthColorWeight: cfg.noDepthColorWeight, normDepth: cfg.normDepthLoss)
        } ?? -1))
        rows.append(("反向（2DGS+纹理）", timedRun { r.encodeBackward($0, camera: c, texParams: texParams) } ?? -1))
        rows.append(("梯度归约+Adam", timedRun {
            r.encodeAdam($0, camera: c, params: params, adamM: adamM, adamV: adamV, adam: cfg.adamParams,
                       texParams: texParams, texM: texM, texV: texV)
        } ?? -1))
        return (rows, stats)
    }

    private func tileStatistics(_ r: TrainingRasterizer, n: Int) -> TileStats {
        var st = TileStats()
        let tiles = r.numTiles
        let np = r.width * r.height
        guard n > 0 else { return st }
        let rb = ctx.makeBuffer(length: tiles * 8, label: "prof.ranges", shared: true)
        let tb = ctx.makeBuffer(length: n * 4, label: "prof.touched", shared: true)
        let fb = ctx.makeBuffer(length: np * 4, label: "prof.finalT", shared: true)
        guard let cb = ctx.trainQueue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { return st }
        blit.copy(from: r.ranges, sourceOffset: 0, to: rb, destinationOffset: 0, size: tiles * 8)
        blit.copy(from: r.tilesTouched, sourceOffset: 0, to: tb, destinationOffset: 0, size: n * 4)
        blit.copy(from: r.finalT, sourceOffset: 0, to: fb, destinationOffset: 0, size: np * 4)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let rp = rb.contents().bindMemory(to: UInt32.self, capacity: tiles * 2)
        var perTile = [Int](repeating: 0, count: tiles)
        for t in 0..<tiles {
            let a = rp[2 * t], b = rp[2 * t + 1]
            perTile[t] = b > a ? Int(b - a) : 0
            st.rangeSum += perTile[t]
        }
        perTile.sort()
        st.p50 = perTile[tiles / 2]
        st.p90 = perTile[min(tiles - 1, tiles * 9 / 10)]
        st.maxTile = perTile[tiles - 1]
        let tp = tb.contents().bindMemory(to: UInt32.self, capacity: n)
        var vis = 0
        for i in 0..<n where tp[i] > 0 { vis += 1 }
        st.visible = vis
        let fp = fb.contents().bindMemory(to: Float.self, capacity: np)
        var unc = 0
        for i in 0..<np where fp[i] > 0.5 { unc += 1 }
        st.uncovered = Float(unc) / Float(np)
        return st
    }

    private func formatProfile(title: String, rows: [(String, Double)], stats: TileStats, instances: Int,
                               r: TrainingRasterizer) -> String {
        let total = rows.reduce(0) { $0 + max($1.1, 0) }
        let perG = stats.visible > 0 ? Double(instances) / Double(stats.visible) : 0
        var text = title + " · \(r.width)×\(r.height)\n"
        text += "可见 \(stats.visible) · tile 实例 \(instances)" + String(format: "（每高斯 %.1f 个 tile）\n", perG)
        text += "每 tile 实例 中位 \(stats.p50) / P90 \(stats.p90) / 最大 \(stats.maxTile)"
        text += String(format: " · 范围合计/实例 %.2f", Double(stats.rangeSum) / Double(max(1, instances)))
        text += String(format: " · 未覆盖像素 %.0f%%\n", stats.uncovered * 100)
        for (name, ms) in rows {
            text += name + String(format: "  %.2f ms  (%.0f%%)\n", ms, max(ms, 0) / max(total, 1e-6) * 100)
        }
        text += String(format: "合计 %.2f ms/迭代", total)
        return text
    }

    private func performProfile() -> String {
        guard map.count > 0, let kf = keyframes.last else { return "需要先建图（至少 1 个关键帧）再剖析。" }
        waitForInflight()
        let cfg = settings.get()
        let n = map.count
        let r = raster
        applyCullSettings(cfg, to: r)
        let cam = r.makeCamera(pose: kf.pose, intrinsics: kf.intrinsics, numGaussians: n)
        let result = profileStages(r, camera: cam, keyframe: kf, params: map.currentParams, adamM: map.currentM,
                                   adamV: map.currentV, cfg: cfg, cull: cfg.cullOccluded,
                                   texParams: map.currentTex, texM: map.currentTexM, texV: map.currentTexV)
        let text = formatProfile(title: "剖析（最新关键帧）· 高斯 \(n)", rows: result.rows, stats: result.stats,
                                 instances: r.lastInstanceCount, r: r)
        statsBox.update { $0.profile = text }
        return text
    }

    // MARK: - startup benchmark (synthetic indoor scene, independent of the scan)

    private func runBenchmark() {
        statsBox.update { $0.benchmark = "基准测试中…" }
        let cfg = settings.get()
        let W = cfg.trainWidth, H = cfg.trainHeight
        let n = 150_000
        let r = TrainingRasterizer(ctx: ctx, width: W, height: H, capacity: n, maxInstances: cfg.maxTrainInstances)
        let fx = Float(W) * 0.78                       // ~65° horizontal FOV like the iPhone main camera
        let K = Intrinsics(fx: fx, fy: fx, cx: Float(W) * 0.5 - 0.5, cy: Float(H) * 0.5 - 0.5, width: W, height: H)
        // OpenCV camera at the origin looking along +z (y down): floor, desk top and back wall
        var gs: [GaussianParams] = []
        gs.reserveCapacity(n)
        let up = SIMD3<Float>(0, 0, 1)
        for _ in 0..<n {
            let u = Float.random(in: 0..<Float(W)), v = Float.random(in: 0..<Float(H))
            let dir = SIMD3<Float>((u - K.cx) / fx, (v - K.cy) / fx, 1)
            var t: Float = 3.5
            var normal = SIMD3<Float>(0, 0, 1)         // back wall: disk facing the camera
            if dir.y > 0.01 {
                let tf = 0.7 / dir.y
                if tf < t { t = tf; normal = SIMD3<Float>(0, -1, 0) }
                let td = 0.25 / dir.y
                let p = dir * td
                if td < t && p.z > 0.5 && p.z < 1.2 && abs(p.x) < 0.6 { t = td; normal = SIMD3<Float>(0, -1, 0) }
            }
            let p = dir * t
            let sigma = max(0.0025, 1.2 * p.z / fx)
            let q = simd_quatf(from: up, to: normal)
            var g = GaussianParams()
            g.posOpacity = SIMD4<Float>(p.x, p.y, p.z, log(0.7 / 0.3))
            g.scaleOwner = SIMD4<Float>(log(sigma), log(sigma), log(sigma * 0.25), 0)
            g.rotation = SIMD4<Float>(q.real, q.imag.x, q.imag.y, q.imag.z)
            g.color = SIMD4<Float>(Float.random(in: 0..<1), Float.random(in: 0..<1), Float.random(in: 0..<1), 0)
            gs.append(g)
        }
        let bytes = n * MemoryLayout<GaussianParams>.stride
        let texBytes = n * Int(SP_TEX_FLOATS) * 4
        guard let params = ctx.device.makeBuffer(bytes: gs, length: bytes, options: .storageModeShared) else { return }
        let mBuf = ctx.makeBuffer(length: bytes, label: "bench.m")
        let vBuf = ctx.makeBuffer(length: bytes, label: "bench.v")
        let tBuf = ctx.makeBuffer(length: texBytes, label: "bench.t")
        let tmBuf = ctx.makeBuffer(length: texBytes, label: "bench.tm")
        let tvBuf = ctx.makeBuffer(length: texBytes, label: "bench.tv")
        let color = ctx.makeTexture(.rgba8Unorm, width: W, height: H, usage: [.shaderRead], label: "bench.target",
                                    privateStorage: false)
        let depth = ctx.makeTexture(.r16Float, width: W, height: H, usage: [.shaderRead], label: "bench.depth",
                                    privateStorage: false)
        let grey = [UInt8](repeating: 128, count: W * H * 4)
        let zeros = [UInt16](repeating: 0, count: W * H)
        let region = MTLRegionMake2D(0, 0, W, H)
        grey.withUnsafeBytes { color.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: W * 4) }
        zeros.withUnsafeBytes { depth.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: W * 2) }
        let kf = Keyframe(id: -2, color: color, depth: depth, arkitTransform: kFlipYZ, intrinsics: K, timestamp: 0)
        var cam = r.makeCamera(pose: kf.pose, intrinsics: K, numGaussians: n)
        cam.useTex = cfg.useSurfelTex ? 1 : 0
        let adam = cfg.adamParams
        let words = bytes / 4
        let texWords = texBytes / 4
        _ = timedRun { enc in
            self.ctx.encodeFill(enc, buffer: mBuf, value: 0, count: words)
            self.ctx.encodeFill(enc, buffer: vBuf, value: 0, count: words)
            self.ctx.encodeFill(enc, buffer: tBuf, value: 0, count: texWords)
            self.ctx.encodeFill(enc, buffer: tmBuf, value: 0, count: texWords)
            self.ctx.encodeFill(enc, buffer: tvBuf, value: 0, count: texWords)
        }
        func iteration(_ enc: MTLComputeCommandEncoder) {
            r.encodeForward(enc, camera: cam, gaussians: params, texParams: tBuf)
            r.encodeLoss(enc, keyframe: kf, slot: 0, colorWeight: 1, depthWeight: 0)
            r.encodeBackwardAndStep(enc, camera: cam, params: params, adamM: mBuf, adamV: vBuf, adam: adam,
                                    texParams: tBuf, texM: tmBuf, texV: tvBuf)
        }
        guard let warm = timedRun({ iteration($0) }) else {
            statsBox.update { $0.benchmark = "基准：GPU 错误" }
            return
        }
        var times: [Double] = []
        if warm < 1500 {
            for _ in 0..<5 {
                if let t = timedRun({ iteration($0) }) { times.append(t) }
            }
        }
        let avg = times.isEmpty ? warm : times.reduce(0, +) / Double(times.count)
        let result = profileStages(r, camera: cam, keyframe: kf, params: params, adamM: mBuf, adamV: vBuf,
                                   cfg: cfg, cull: false, texParams: tBuf, texM: tmBuf, texV: tvBuf)
        let detail = formatProfile(title: "基准（合成室内场景）· 高斯 \(n)", rows: result.rows, stats: result.stats,
                                   instances: r.lastInstanceCount, r: r)
        print(detail)
        let fwd = result.rows.first(where: { $0.0.hasPrefix("tile") })?.1 ?? 0
        let bwd = result.rows.first(where: { $0.0.hasPrefix("反向") })?.1 ?? 0
        let line = "基准 150k 高斯 \(W)×\(H)：" + String(format: "%.1f ms/it（前向 %.1f · 反向 %.1f）", avg, fwd, bwd)
        statsBox.update { s in
            s.benchmark = line
            s.profile = detail
        }
    }

    // MARK: - on-device self-test

    private func runSelfTest() {
        var parts: [String] = []
        var allOK = true
        let checks: [(String, () -> (Bool, String))] = [
            ("扫描", { self.testScan() }),
            ("排序", { self.testSort() }),
            ("范围", { self.testRanges() }),
            ("渲染", { self.testRaster() }),
            ("训练", { self.testTraining() }),
            ("TSDF", { self.testTSDF() }),
            ("HR裁剪", { self.testCrop() }),
            ("位姿梯度", { self.testPoseGradient() }),
            ("2DGS失真", { self.testDepthDistortion() }),
            ("局部纹理", { self.testSurfelTexture() }),
        ]
        for (name, check) in checks {
            let (ok, detail) = check()
            parts.append(ok ? "\(name)✓\(detail)" : "\(name)✗\(detail)")
            if !ok { allOK = false }
            print("SelfTest \(name): \(ok ? "OK" : "FAIL") \(detail)")
        }
        let summary = "自检 " + parts.joined(separator: " ")
        statsBox.update { s in
            s.selfTest = summary
            s.selfTestPassed = allOK
        }
    }

    private func run(_ body: (MTLComputeCommandEncoder) -> Void) -> Bool {
        timedRun(body) != nil
    }

    private func testScan() -> (Bool, String) {
        let n = 100_003
        let input = ctx.makeBuffer(length: n * 4, label: "st.in", shared: true)
        let output = ctx.makeBuffer(length: n * 4, label: "st.out", shared: true)
        let counts = ctx.makeBuffer(length: 32, label: "st.counts", shared: true)
        let nbuf = ctx.makeBuffer(length: 16, label: "st.n", shared: true)
        let inp = input.contents().bindMemory(to: UInt32.self, capacity: n)
        for i in 0..<n { inp[i] = UInt32.random(in: 0...7) }
        nbuf.contents().storeBytes(of: UInt32(n), as: UInt32.self)
        let s = GPUScan(ctx: ctx)
        guard run({ s.encode($0, input: input, output: output, count: .gpu(nbuf, 0), counts: counts,
                             totalSlot: 1, clampSlot: 0, clampMax: UInt32.max) }) else { return (false, "(GPU 错误)") }
        let out = output.contents().bindMemory(to: UInt32.self, capacity: n)
        var acc: UInt32 = 0
        for i in 0..<n {
            if out[i] != acc { return (false, "(i=\(i))") }
            acc &+= inp[i]
        }
        let total = counts.contents().load(fromByteOffset: 4, as: UInt32.self)
        return (total == acc, total == acc ? "" : "(total)")
    }

    private func testSort() -> (Bool, String) {
        let n = 150_001
        let k = ctx.makeBuffer(length: n * 4, label: "st.k", shared: true)
        let v = ctx.makeBuffer(length: n * 4, label: "st.v", shared: true)
        let kt = ctx.makeBuffer(length: n * 4, label: "st.kt", shared: true)
        let vt = ctx.makeBuffer(length: n * 4, label: "st.vt", shared: true)
        let nbuf = ctx.makeBuffer(length: 16, label: "st.n", shared: true)
        let kp = k.contents().bindMemory(to: UInt32.self, capacity: n)
        let vp = v.contents().bindMemory(to: UInt32.self, capacity: n)
        for i in 0..<n {
            kp[i] = (UInt32.random(in: 0..<4096) << 12) | UInt32.random(in: 0..<4)
            vp[i] = UInt32(i)
        }
        nbuf.contents().storeBytes(of: UInt32(n), as: UInt32.self)
        let sorter = GPURadixSort(ctx: ctx)
        var result: (keys: MTLBuffer, values: MTLBuffer)?
        guard run({ result = sorter.encode($0, keys: k, values: v, tmpKeys: kt, tmpValues: vt,
                                           count: .gpu(nbuf, 0), passes: 3) }),
              let r = result else { return (false, "(GPU 错误)") }
        let sk = r.keys.contents().bindMemory(to: UInt32.self, capacity: n)
        let sv = r.values.contents().bindMemory(to: UInt32.self, capacity: n)
        for i in 1..<n {
            if sk[i] < sk[i - 1] { return (false, "(无序 i=\(i))") }
            if sk[i] == sk[i - 1] && sv[i] <= sv[i - 1] { return (false, "(不稳定 i=\(i))") }
        }
        return (true, "")
    }

    /// v4.0 TSDF fusion + carving on this GPU: a synthetic wall 1.55 m in front of the camera is integrated 4x;
    /// a Gaussian 5.5 cm in front of it (fused free space, weight 4) must be removed; one on the wall, one 3 cm
    /// behind it and one far behind it (never observed) must stay.
    private func testTSDF() -> (Bool, String) {
        let vol = TSDFVolume(ctx: ctx, maxBlocks: 2048)
        let w = 256, h = 192
        guard vol.loadFrame(depth: [Float](repeating: 1.55, count: w * h), confidence: [UInt8](repeating: 2, count: w * h),
                            width: w, height: h) else { return (false, "(帧)") }
        var cfg = SLAMSettings()
        cfg.minDepth = 0.15
        cfg.maxDepth = 4.5
        let K = SIMD4<Float>(200, 200, 127.5, 95.5)
        let pose = matrix_identity_float4x4                       // OpenCV camera at the origin, looking along +z
        guard run({ enc in
            for _ in 0..<4 { vol.encodeIntegrate(enc, camToWorld: pose, depthIntrinsics: K, cfg: cfg) }
        }) else { return (false, "(GPU 错误)") }
        let blocks = vol.blockCount
        let zs: [Float] = [1.495, 1.55, 1.58, 3.0]
        let buf = ctx.makeBuffer(length: zs.count * MemoryLayout<GaussianParams>.stride, label: "st.tsdf", shared: true)
        let gp = buf.contents().bindMemory(to: GaussianParams.self, capacity: zs.count)
        for (i, z) in zs.enumerated() {
            gp[i] = makeGaussian(SIMD3<Float>(0.05, 0.02, z), scale: 0.01, opacity: 0.5, color: SIMD3<Float>(0.5, 0.5, 0.5))
        }
        guard run({ vol.encodeCarve($0, params: buf, count: zs.count, cfg: cfg) }) else { return (false, "(GPU 错误)") }
        let removed = (0..<zs.count).map { gp[$0].posOpacity.w < -15 }
        let ok = removed == [true, false, false, false] && blocks > 0 && vol.overflowCount == 0
        return (ok, ok ? "" : "(块 \(blocks), 删除 \(removed.map { $0 ? 1 : 0 }))")
    }

    private func makeGaussian(_ p: SIMD3<Float>, scale: Float, opacity: Float, color: SIMD3<Float>) -> GaussianParams {
        var g = GaussianParams()
        g.posOpacity = SIMD4<Float>(p.x, p.y, p.z, log(opacity / (1 - opacity)))
        g.scaleOwner = SIMD4<Float>(log(scale), log(scale), log(scale), 0)
        g.rotation = SIMD4<Float>(1, 0, 0, 0)
        g.color = SIMD4<Float>(color.x, color.y, color.z, 0)
        return g
    }

    /// 20k random Gaussians through the real training pipeline (preprocess, scan, keys, sort, tile
    /// ranges): the GPU's tile ranges must exactly partition the sorted instance list. A 3-Gaussian
    /// scene cannot catch lost range writes (v1-v3 bug: tiles came out as [0, end) or empty).
    private func testRanges() -> (Bool, String) {
        let W = 384, H = 288, n = 20_000, maxI = 400_000
        let rr = TrainingRasterizer(ctx: ctx, width: W, height: H, capacity: n, maxInstances: maxI)
        var gs = [GaussianParams]()
        gs.reserveCapacity(n)
        for _ in 0..<n {
            let z = Float.random(in: 0.8...3.0)
            let p = SIMD3<Float>(Float.random(in: -0.65...0.65) * z, Float.random(in: -0.5...0.5) * z, z)
            gs.append(makeGaussian(p, scale: Float.random(in: 0.002...0.03), opacity: 0.6,
                                   color: SIMD3<Float>(0.5, 0.5, 0.5)))
        }
        guard let gbuf = ctx.device.makeBuffer(bytes: gs, length: n * MemoryLayout<GaussianParams>.stride,
                                               options: .storageModeShared) else { return (false, "(alloc)") }
        let K = Intrinsics(fx: 300, fy: 300, cx: Float(W) / 2, cy: Float(H) / 2, width: W, height: H)
        let cam = rr.makeCamera(pose: CameraPose(camToWorld: matrix_identity_float4x4), intrinsics: K, numGaussians: n)
        let tiles = rr.numTiles
        let keysOut = ctx.makeBuffer(length: maxI * 4, label: "st.sortedKeys", shared: true)
        let rangesOut = ctx.makeBuffer(length: tiles * 8, label: "st.ranges", shared: true)
        guard let cb = ctx.trainQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return (false, "(cb)") }
        rr.encodeForward(enc, camera: cam, gaussians: gbuf)
        enc.endEncoding()
        guard let blit = cb.makeBlitCommandEncoder() else { return (false, "(blit)") }
        blit.copy(from: rr.sortedKeys, sourceOffset: 0, to: keysOut, destinationOffset: 0, size: maxI * 4)
        blit.copy(from: rr.ranges, sourceOffset: 0, to: rangesOut, destinationOffset: 0, size: tiles * 8)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return (false, "(GPU 错误)") }
        let count = Int(rr.counts.contents().load(fromByteOffset: Int(SP_COUNT_INSTANCES) * 4, as: UInt32.self))
        guard count > n / 2, count <= maxI else { return (false, "(实例数 \(count))") }
        let keys = keysOut.contents().bindMemory(to: UInt32.self, capacity: maxI)
        let shift = rr.depthBits
        for i in 1..<count where keys[i] < keys[i - 1] { return (false, "(键无序 i=\(i))") }
        let rp = rangesOut.contents().bindMemory(to: UInt32.self, capacity: tiles * 2)
        var i = 0
        var sum = 0
        for t in 0..<tiles {
            let start = i
            while i < count && Int(keys[i] >> shift) == t { i += 1 }
            let a = Int(rp[2 * t]), b = Int(rp[2 * t + 1])
            if a != start || b != i { return (false, "(tile \(t): \(a)–\(b)，应为 \(start)–\(i))") }
            sum += b - a
        }
        if i != count || sum != count { return (false, "(范围合计 \(sum) / 实例 \(count))") }
        return (true, "")
    }

    /// Three Gaussians with analytically known pixel values (incl. depth ordering).
    private func testRaster() -> (Bool, String) {
        let size = 64
        let rr = TrainingRasterizer(ctx: ctx, width: size, height: size, capacity: 16, maxInstances: 4096)
        let gs = [
            makeGaussian(SIMD3<Float>(0, 0, 1), scale: 0.05, opacity: 0.95, color: SIMD3<Float>(1, 0, 0)),
            makeGaussian(SIMD3<Float>(0, 0, 2), scale: 0.10, opacity: 0.95, color: SIMD3<Float>(0, 1, 0)),
            makeGaussian(SIMD3<Float>(0.375, -0.375, 1.5), scale: 0.03, opacity: 0.9, color: SIMD3<Float>(0, 0, 1)),
        ]
        guard let gbuf = ctx.device.makeBuffer(bytes: gs, length: gs.count * MemoryLayout<GaussianParams>.stride,
                                               options: .storageModeShared) else { return (false, "(alloc)") }
        let K = Intrinsics(fx: 64, fy: 64, cx: 32, cy: 32, width: size, height: size)
        let cam = rr.makeCamera(pose: CameraPose(camToWorld: matrix_identity_float4x4), intrinsics: K,
                                numGaussians: gs.count)
        let staging = ctx.makeBuffer(length: size * size * 16, label: "st.color", shared: true)
        guard let cb = ctx.trainQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return (false, "(cb)") }
        rr.encodeForward(enc, camera: cam, gaussians: gbuf)
        enc.endEncoding()
        guard let blit = cb.makeBlitCommandEncoder() else { return (false, "(blit)") }
        blit.copy(from: rr.outColor, sourceOffset: 0, to: staging, destinationOffset: 0, size: size * size * 16)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return (false, "(GPU 错误)") }
        let px = staging.contents().bindMemory(to: SIMD4<Float>.self, capacity: size * size)
        let center = px[32 * size + 32]
        let blue = px[16 * size + 48]
        let corner = px[60 * size + 2]
        let okCenter = abs(center.x - 0.95) < 0.02 && abs(center.y - 0.0475) < 0.02 && center.z < 0.02
        let okBlue = abs(blue.z - 0.9) < 0.02 && blue.x < 0.02
        let okCorner = corner.w < 0.01
        if okCenter && okBlue && okCorner { return (true, "") }
        return (false, String(format: "(中心 %.2f,%.2f,%.2f 蓝 %.2f 角 %.2f)", center.x, center.y, center.z, blue.z, corner.w))
    }

    /// v5: a crop raster (64x48 window at (40, 24) of a 160x120 view, intrinsics shifted) must reproduce that
    /// window of the full render -- checks the crop camera that HR crop training and detail seeds rely on.
    private func testCrop() -> (Bool, String) {
        let fw = 160, fh = 120, cw = 64, ch = 48, x0 = 40, y0 = 24
        let full = TrainingRasterizer(ctx: ctx, width: fw, height: fh, capacity: 64, maxInstances: 16_384)
        let part = TrainingRasterizer(ctx: ctx, width: cw, height: ch, capacity: 64, maxInstances: 16_384)
        var gs: [GaussianParams] = []
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<40 {
            let p = SIMD3<Float>(Float.random(in: -0.6...0.6, using: &rng), Float.random(in: -0.45...0.45, using: &rng),
                                 Float.random(in: 1.2...2.5, using: &rng))
            gs.append(makeGaussian(p, scale: Float.random(in: 0.01...0.05, using: &rng), opacity: 0.8,
                                   color: SIMD3<Float>(Float.random(in: 0...1, using: &rng), Float.random(in: 0...1, using: &rng),
                                                       Float.random(in: 0...1, using: &rng))))
        }
        guard let gbuf = ctx.device.makeBuffer(bytes: gs, length: gs.count * MemoryLayout<GaussianParams>.stride,
                                               options: .storageModeShared) else { return (false, "(alloc)") }
        let K = Intrinsics(fx: 150, fy: 150, cx: 79.5, cy: 59.5, width: fw, height: fh)
        let Kc = Intrinsics(fx: K.fx, fy: K.fy, cx: K.cx - Float(x0), cy: K.cy - Float(y0), width: cw, height: ch)
        let pose = CameraPose(camToWorld: matrix_identity_float4x4)
        let camF = full.makeCamera(pose: pose, intrinsics: K, numGaussians: gs.count)
        let camC = part.makeCamera(pose: pose, intrinsics: Kc, numGaussians: gs.count)
        let sF = ctx.makeBuffer(length: fw * fh * 16, label: "st.full", shared: true)
        let sC = ctx.makeBuffer(length: cw * ch * 16, label: "st.crop", shared: true)
        guard let cb = ctx.trainQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return (false, "(cb)") }
        full.encodeForward(enc, camera: camF, gaussians: gbuf)
        part.encodeForward(enc, camera: camC, gaussians: gbuf)
        enc.endEncoding()
        guard let blit = cb.makeBlitCommandEncoder() else { return (false, "(blit)") }
        blit.copy(from: full.outColor, sourceOffset: 0, to: sF, destinationOffset: 0, size: fw * fh * 16)
        blit.copy(from: part.outColor, sourceOffset: 0, to: sC, destinationOffset: 0, size: cw * ch * 16)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return (false, "(GPU 错误)") }
        let pf = sF.contents().bindMemory(to: SIMD4<Float>.self, capacity: fw * fh)
        let pc = sC.contents().bindMemory(to: SIMD4<Float>.self, capacity: cw * ch)
        var maxErr: Float = 0, cover: Float = 0
        for y in 0..<ch {
            for x in 0..<cw {
                let a = pc[y * cw + x], b = pf[(y + y0) * fw + (x + x0)]
                maxErr = max(maxErr, simd_reduce_max(simd_abs(a - b)))
                cover += a.w
            }
        }
        let ok = maxErr < 2e-3 && cover > Float(cw * ch) * 0.05
        return (ok, ok ? "" : String(format: "(最大差 %.4f 覆盖 %.2f)", maxErr, cover / Float(cw * ch)))
    }

    /// v5: the pose gradient that backward_adam reduces per threadgroup must match a finite difference of the
    /// loss under a small camera translation (photometric + depth loss, 64x64, 60 Gaussians).
    private func testPoseGradient() -> (Bool, String) {
        let size = 64
        let rr = TrainingRasterizer(ctx: ctx, width: size, height: size, capacity: 128, maxInstances: 16_384)
        var gs: [GaussianParams] = []
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<60 {
            let p = SIMD3<Float>(Float.random(in: -0.5...0.5, using: &rng), Float.random(in: -0.5...0.5, using: &rng),
                                 Float.random(in: 1.0...2.0, using: &rng))
            gs.append(makeGaussian(p, scale: Float.random(in: 0.03...0.08, using: &rng), opacity: 0.7,
                                   color: SIMD3<Float>(Float.random(in: 0...1, using: &rng), Float.random(in: 0...1, using: &rng),
                                                       Float.random(in: 0...1, using: &rng))))
        }
        // target: the same map seen from a slightly shifted camera
        let K = Intrinsics(fx: 64, fy: 64, cx: 31.5, cy: 31.5, width: size, height: size)
        let color = ctx.makeTexture(.rgba8Unorm, width: size, height: size, usage: [.shaderRead], label: "st.pc",
                                    privateStorage: false)
        let depth = ctx.makeTexture(.r16Float, width: size, height: size, usage: [.shaderRead], label: "st.pd",
                                    privateStorage: false)
        guard let gbuf = ctx.device.makeBuffer(bytes: gs, length: gs.count * MemoryLayout<GaussianParams>.stride,
                                               options: .storageModeShared),
              let mbuf = ctx.device.makeBuffer(length: gbuf.length, options: .storageModePrivate),
              let vbuf = ctx.device.makeBuffer(length: gbuf.length, options: .storageModePrivate) else { return (false, "(alloc)") }
        var shifted = matrix_identity_float4x4
        shifted.columns.3 = SIMD4<Float>(0.01, -0.006, 0.004, 1)
        let target = renderToTextures(rr, gbuf, count: gs.count, pose: CameraPose(camToWorld: shifted), K: K, color: color, depth: depth)
        guard target else { return (false, "(目标)") }
        let kf = Keyframe(id: 1, color: color, depth: depth, arkitTransform: kFlipYZ, intrinsics: K, timestamp: 0)
        // loss at the identity pose and at +-h along camera x, analytic gradient from the partials
        func loss(_ w2c: simd_float4x4, partials: MTLBuffer?) -> Float? {
            let pose = CameraPose(camToWorld: w2c.inverse)
            let cam = rr.makeCamera(pose: pose, intrinsics: K, numGaussians: gs.count)
            guard let cb = ctx.trainQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return nil }
            ctx.encodeFill(enc, buffer: mbuf, value: 0, count: gbuf.length / 4)
            ctx.encodeFill(enc, buffer: vbuf, value: 0, count: gbuf.length / 4)
            rr.encodeForward(enc, camera: cam, gaussians: gbuf)
            rr.encodeLoss(enc, keyframe: kf, slot: 0, colorWeight: 1, depthWeight: 0.3)
            if let p = partials {
                // learning rates 0: the Adam pass only reports the pose gradient
                var ap = AdamParams()
                ap.beta1 = 0.9
                ap.beta2 = 0.999
                ap.eps = 1e-15
                ap.minLogScale = -20
                ap.maxLogScale = 5
                ap.posePartials = 1
                rr.encodeBackwardAndStep(enc, camera: cam, params: gbuf, adamM: mbuf, adamV: vbuf, adam: ap,
                                         posePartials: (p, 0))
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else { return nil }
            let t = rr.lossTotals(slot: 0)
            let np = Float(size * size)
            return t.l1 / (3 * np) + 0.3 * t.depthL1 / np
        }
        let groups = (gs.count + rr.adamThreadgroupWidth - 1) / rr.adamThreadgroupWidth
        let partials = ctx.makeBuffer(length: max(1, groups) * Int(SP_POSE_STRIDE) * 4, label: "st.pose", shared: true)
        guard loss(matrix_identity_float4x4, partials: partials) != nil else { return (false, "(GPU 错误)") }
        let p = partials.contents().bindMemory(to: Float.self, capacity: groups * Int(SP_POSE_STRIDE))
        var gv = SIMD3<Float>(repeating: 0)
        for q in 0..<groups { gv += SIMD3<Float>(p[q * 8 + 3], p[q * 8 + 4], p[q * 8 + 5]) }
        // finite differences of the (piecewise linear) L1 loss along the camera-side translation
        let h: Float = 0.002
        var fd = SIMD3<Float>(repeating: 0)
        for k in 0..<3 {
            var tp = matrix_identity_float4x4, tm = matrix_identity_float4x4
            tp.columns.3[k] = h
            tm.columns.3[k] = -h
            guard let lp = loss(tp, partials: nil), let lm = loss(tm, partials: nil) else { return (false, "(GPU 错误)") }
            fd[k] = (lp - lm) / (2 * h)
        }
        let cosine = simd_dot(gv, fd) / max(1e-12, simd_length(gv) * simd_length(fd))
        let ok = cosine > 0.7 && simd_length(fd) > 1e-6
        return (ok, String(format: "(cos %.2f)", cosine))
    }

    /// v7.0: true 2DGS ray-plane depth distortion must pull separated layers together, leave an isolated
    /// single layer strictly stationary (0.0 in float32), and keep overlapping surfels on the same tilted
    /// plane from separating or shrinking into balls.
    private func testDepthDistortion() -> (Bool, String) {
        let size = 32
        let rr = TrainingRasterizer(ctx: ctx, width: size, height: size, capacity: 16, maxInstances: 4096)
        let K = Intrinsics(fx: 32, fy: 32, cx: 15.5, cy: 15.5, width: size, height: size)
        let color = ctx.makeTexture(.rgba8Unorm, width: size, height: size, usage: [.shaderRead], label: "st.dc",
                                    privateStorage: false)
        let depth = ctx.makeTexture(.r16Float, width: size, height: size, usage: [.shaderRead], label: "st.dd",
                                    privateStorage: false)
        let kf = Keyframe(id: -2, color: color, depth: depth, arkitTransform: kFlipYZ, intrinsics: K, timestamp: 0)

        func stepDepths(_ initial: [GaussianParams]) -> ([Float], [Float])? {
            guard let gbuf = ctx.device.makeBuffer(bytes: initial, length: initial.count * MemoryLayout<GaussianParams>.stride,
                                                   options: .storageModeShared),
                  let mbuf = ctx.device.makeBuffer(length: gbuf.length, options: .storageModePrivate),
                  let vbuf = ctx.device.makeBuffer(length: gbuf.length, options: .storageModePrivate) else { return nil }
            var cam = rr.makeCamera(pose: kf.pose, intrinsics: K, numGaussians: initial.count)
            cam.distWeight = 1.0 / Float(size * size)
            var ap = AdamParams()
            ap.lrPos = 0.01
            ap.lrScale = 0.01
            ap.beta1 = 0.9
            ap.beta2 = 0.999
            ap.eps = 1e-15
            ap.minLogScale = -20
            ap.maxLogScale = 5
            guard run({ enc in
                self.ctx.encodeFill(enc, buffer: mbuf, value: 0, count: gbuf.length / 4)
                self.ctx.encodeFill(enc, buffer: vbuf, value: 0, count: gbuf.length / 4)
                rr.encodeForward(enc, camera: cam, gaussians: gbuf)
                rr.encodeLoss(enc, keyframe: kf, slot: 0, colorWeight: 0, depthWeight: 0)
                rr.encodeBackwardAndStep(enc, camera: cam, params: gbuf, adamM: mbuf, adamV: vbuf, adam: ap)
            }) else { return nil }
            let ptr = gbuf.contents().bindMemory(to: GaussianParams.self, capacity: initial.count)
            return ((0..<initial.count).map { ptr[$0].posOpacity.z },
                    (0..<initial.count).map { ptr[$0].scaleOwner.x })
        }

        let two = [
            makeGaussian(SIMD3<Float>(0, 0, 1.0), scale: 0.15, opacity: 0.5, color: SIMD3<Float>(0.5, 0.5, 0.5)),
            makeGaussian(SIMD3<Float>(0, 0, 1.6), scale: 0.15, opacity: 0.5, color: SIMD3<Float>(0.5, 0.5, 0.5)),
        ]
        let one = [
            makeGaussian(SIMD3<Float>(0, 0, 1.3), scale: 0.15, opacity: 0.5, color: SIMD3<Float>(0.5, 0.5, 0.5)),
        ]
        // Two overlapping surfels on the SAME 30-deg tilted plane (different centre z, identical ray-plane z)
        let qTilt = simd_quatf(angle: .pi / 6, axis: SIMD3<Float>(0, 1, 0))
        let tangent = qTilt.act(SIMD3<Float>(1, 0, 0))
        var co0 = makeGaussian(SIMD3<Float>(0, 0, 1.3) - 0.12 * tangent, scale: 0.18, opacity: 0.5, color: SIMD3<Float>(0.5, 0.5, 0.5))
        var co1 = makeGaussian(SIMD3<Float>(0, 0, 1.3) + 0.12 * tangent, scale: 0.18, opacity: 0.5, color: SIMD3<Float>(0.5, 0.5, 0.5))
        co0.rotation = SIMD4<Float>(qTilt.real, qTilt.imag.x, qTilt.imag.y, qTilt.imag.z)
        co1.rotation = co0.rotation

        guard let (z2, _) = stepDepths(two),
              let (z1, _) = stepDepths(one),
              let (zc, _) = stepDepths([co0, co1]) else { return (false, "(GPU 错误)") }
        let dzFront = z2[0] - 1.0
        let dzBack = z2[1] - 1.6
        let dzSingle = abs(z1[0] - 1.3)
        let dzCoplanar = max(abs(zc[0] - co0.posOpacity.z), abs(zc[1] - co1.posOpacity.z))
        let ok = dzFront > 1e-4 && dzBack < -1e-4 && dzSingle < 1e-6 && dzCoplanar < 1e-4
        return (ok, String(format: "(双层 %+.3f/%+.3f 单层 %.0e 同面 %.1e)", dzFront, dzBack, dzSingle, dzCoplanar))
    }

    /// v7.0: one single flat 2DGS surfel must learn a sharp left-red / right-blue split purely via its 4x4
    /// local residual texture (geometry & base colour frozen), proving GStex end-to-end on the device GPU.
    private func testSurfelTexture() -> (Bool, String) {
        let size = 32
        let rr = TrainingRasterizer(ctx: ctx, width: size, height: size, capacity: 8, maxInstances: 1024)
        let gs = [makeGaussian(SIMD3<Float>(0, 0, 1.0), scale: 0.35, opacity: 0.98, color: SIMD3<Float>(0.5, 0.5, 0.5))]
        guard let gbuf = ctx.device.makeBuffer(bytes: gs, length: MemoryLayout<GaussianParams>.stride, options: .storageModeShared) else {
            return (false, "(alloc)")
        }
        let mBuf = ctx.makeBuffer(length: MemoryLayout<GaussianParams>.stride, label: "st.tm0")
        let vBuf = ctx.makeBuffer(length: MemoryLayout<GaussianParams>.stride, label: "st.tv0")
        let tBytes = Int(SP_TEX_FLOATS) * 4
        let texP = ctx.makeBuffer(length: tBytes, label: "st.tp")
        let texM = ctx.makeBuffer(length: tBytes, label: "st.tm")
        let texV = ctx.makeBuffer(length: tBytes, label: "st.tv")
        let color = ctx.makeTexture(.rgba8Unorm, width: size, height: size, usage: [.shaderRead], label: "st.tc",
                                    privateStorage: false)
        let depth = ctx.makeTexture(.r16Float, width: size, height: size, usage: [.shaderRead], label: "st.td",
                                    privateStorage: false)
        var rgba = [UInt8](repeating: 0, count: size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let off = (y * size + x) * 4
                let left = x < size / 2
                rgba[off + 0] = left ? 230 : 25
                rgba[off + 1] = 40
                rgba[off + 2] = left ? 25 : 230
                rgba[off + 3] = 255
            }
        }
        let zeros = [UInt16](repeating: 0, count: size * size)
        let region = MTLRegionMake2D(0, 0, size, size)
        rgba.withUnsafeBytes { color.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: size * 4) }
        zeros.withUnsafeBytes { depth.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: size * 2) }
        let K = Intrinsics(fx: 32, fy: 32, cx: 15.5, cy: 15.5, width: size, height: size)
        let kf = Keyframe(id: -3, color: color, depth: depth, arkitTransform: kFlipYZ, intrinsics: K, timestamp: 0)
        var cam = rr.makeCamera(pose: kf.pose, intrinsics: K, numGaussians: 1)
        cam.useTex = 1
        var ap = AdamParams()
        ap.beta1 = 0.9; ap.beta2 = 0.999; ap.eps = 1e-15
        ap.minLogScale = -20; ap.maxLogScale = 5
        ap.lrTex = 0.05; ap.texDecay = 0; ap.texClamp = 0.75
        guard run({ enc in
            self.ctx.encodeFill(enc, buffer: mBuf, value: 0, count: MemoryLayout<GaussianParams>.stride / 4)
            self.ctx.encodeFill(enc, buffer: vBuf, value: 0, count: MemoryLayout<GaussianParams>.stride / 4)
            self.ctx.encodeFill(enc, buffer: texP, value: 0, count: Int(SP_TEX_FLOATS))
            self.ctx.encodeFill(enc, buffer: texM, value: 0, count: Int(SP_TEX_FLOATS))
            self.ctx.encodeFill(enc, buffer: texV, value: 0, count: Int(SP_TEX_FLOATS))
        }) else { return (false, "(GPU 错误)") }
        func step(_ enc: MTLComputeCommandEncoder, slot: Int) {
            rr.encodeForward(enc, camera: cam, gaussians: gbuf, texParams: texP)
            rr.encodeLoss(enc, keyframe: kf, slot: slot, colorWeight: 1, depthWeight: 0)
            rr.encodeBackwardAndStep(enc, camera: cam, params: gbuf, adamM: mBuf, adamV: vBuf, adam: ap,
                                     texParams: texP, texM: texM, texV: texV)
        }
        guard run({ step($0, slot: 0) }) else { return (false, "(GPU 错误)") }
        let l0 = rr.lossTotals(slot: 0).l1 / Float(3 * size * size)
        guard run({ enc in for _ in 0..<40 { step(enc, slot: 2) } }) else { return (false, "(GPU 错误)") }
        guard run({ step($0, slot: 1) }) else { return (false, "(GPU 错误)") }
        let l1 = rr.lossTotals(slot: 1).l1 / Float(3 * size * size)
        let ok = l1.isFinite && l0 > 0 && l1 < 0.55 * l0
        return (ok, String(format: "(单面片 L1 %.3f→%.3f)", l0, l1))
    }

    private func renderToTextures(_ rr: TrainingRasterizer, _ g: MTLBuffer, count: Int, pose: CameraPose, K: Intrinsics,
                                  color: MTLTexture, depth: MTLTexture) -> Bool {
        let cam = rr.makeCamera(pose: pose, intrinsics: K, numGaussians: count)
        let n = K.width * K.height
        let sc = ctx.makeBuffer(length: n * 16, label: "st.rc", shared: true)
        let sd = ctx.makeBuffer(length: n * 4, label: "st.rd", shared: true)
        guard let cb = ctx.trainQueue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return false }
        rr.encodeForward(enc, camera: cam, gaussians: g)
        enc.endEncoding()
        guard let blit = cb.makeBlitCommandEncoder() else { return false }
        blit.copy(from: rr.outColor, sourceOffset: 0, to: sc, destinationOffset: 0, size: n * 16)
        blit.copy(from: rr.outDepth, sourceOffset: 0, to: sd, destinationOffset: 0, size: n * 4)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { return false }
        let px = sc.contents().bindMemory(to: SIMD4<Float>.self, capacity: n)
        let pd = sd.contents().bindMemory(to: Float.self, capacity: n)
        var rgba = [UInt8](repeating: 0, count: n * 4)
        var dh = [Float16](repeating: 0, count: n)
        for i in 0..<n {
            let c = px[i]
            for k in 0..<3 { rgba[i * 4 + k] = UInt8(max(0, min(255, (c[k] * 255).rounded()))) }
            rgba[i * 4 + 3] = 255
            dh[i] = Float16(c.w > 0.5 ? pd[i] / c.w : 0)
        }
        let region = MTLRegionMake2D(0, 0, K.width, K.height)
        rgba.withUnsafeBytes { color.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: K.width * 4) }
        dh.withUnsafeBytes { depth.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: K.width * 2) }
        return true
    }

    /// 100 Gaussians must learn a flat target colour: checks forward, loss, backward and Adam
    /// end-to-end. Pass: the L1 loss drops by at least 30% within 80 steps (it typically halves;
    /// the image border stays partly uncovered, which bounds how far it can fall).
    private func testTraining() -> (Bool, String) {
        let size = 64
        let rr = TrainingRasterizer(ctx: ctx, width: size, height: size, capacity: 256, maxInstances: 16_384)
        var gs: [GaussianParams] = []
        for iy in 0..<10 {
            for ix in 0..<10 {
                let x = -0.45 + Float(ix) * 0.1, y = -0.45 + Float(iy) * 0.1
                gs.append(makeGaussian(SIMD3<Float>(x, y, 1), scale: 0.04, opacity: 0.5, color: SIMD3<Float>(0.5, 0.5, 0.5)))
            }
        }
        guard let params = ctx.device.makeBuffer(bytes: gs, length: 256 * MemoryLayout<GaussianParams>.stride,
                                                 options: .storageModeShared) else { return (false, "(alloc)") }
        let mBuf = ctx.makeBuffer(length: 256 * MemoryLayout<GaussianParams>.stride, label: "st.m")
        let vBuf = ctx.makeBuffer(length: 256 * MemoryLayout<GaussianParams>.stride, label: "st.v")
        let color = ctx.makeTexture(.rgba8Unorm, width: size, height: size, usage: [.shaderRead], label: "st.target",
                                    privateStorage: false)
        let depth = ctx.makeTexture(.r16Float, width: size, height: size, usage: [.shaderRead], label: "st.depth",
                                    privateStorage: false)
        let texel: [UInt8] = [51, 153, 230, 255]                  // target colour (0.2, 0.6, 0.9)
        let rgba: [UInt8] = (0..<(size * size * 4)).map { texel[$0 % 4] }
        let zeros = [UInt16](repeating: 0, count: size * size)
        let region = MTLRegionMake2D(0, 0, size, size)
        rgba.withUnsafeBytes { color.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: size * 4) }
        zeros.withUnsafeBytes { depth.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: size * 2) }
        let K = Intrinsics(fx: 64, fy: 64, cx: 31.5, cy: 31.5, width: size, height: size)
        let kf = Keyframe(id: -1, color: color, depth: depth, arkitTransform: kFlipYZ, intrinsics: K, timestamp: 0)
        let cam = rr.makeCamera(pose: kf.pose, intrinsics: K, numGaussians: gs.count)
        var adam = settings.get().adamParams
        adam.lrColor = 0.02
        adam.lrOpacity = 0.05
        adam.lrScale = 0.01
        adam.lrPos = 1e-3

        let words = 256 * MemoryLayout<GaussianParams>.stride / 4
        guard run({ enc in
            self.ctx.encodeFill(enc, buffer: mBuf, value: 0, count: words)
            self.ctx.encodeFill(enc, buffer: vBuf, value: 0, count: words)
        }) else { return (false, "(GPU 错误)") }
        func iterate(_ enc: MTLComputeCommandEncoder, slot: Int) {
            rr.encodeForward(enc, camera: cam, gaussians: params)
            rr.encodeLoss(enc, keyframe: kf, slot: slot, colorWeight: 1, depthWeight: 0)
            rr.encodeBackwardAndStep(enc, camera: cam, params: params, adamM: mBuf, adamV: vBuf, adam: adam)
        }
        guard run({ iterate($0, slot: 0) }) else { return (false, "(GPU 错误)") }
        let first = rr.lossTotals(slot: 0).l1
        guard let ms = timedRun({ enc in for _ in 0..<78 { iterate(enc, slot: 2) } }) else { return (false, "(GPU 错误)") }
        guard run({ iterate($0, slot: 1) }) else { return (false, "(GPU 错误)") }
        let last = rr.lossTotals(slot: 1).l1
        let a = first / Float(3 * size * size), b = last / Float(3 * size * size)
        let ok = last.isFinite && first > 0 && last < 0.7 * first
        let detail = String(format: "(L1 %.3f→%.3f, %.2f ms/步)", a, b, ms / 78)
        return (ok, ok ? detail : detail + "未下降")
    }
}
