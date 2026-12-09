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
    // v9 Phase 1: seeding depth / confidence from the TSDF (LiDAR resolution), reused every keyframe
    private var fusedDepthTex: MTLTexture?
    private var fusedConfTex: MTLTexture?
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
    /// v9 track-before-map: world-side ARKit -> map correction inherited by the next keyframe
    private var driftCorrection = matrix_identity_float4x4 {
        didSet { if !smoothDisplayDrift { driftForDisplay.set(driftCorrection) } }
    }
    /// v9.2 loop closure: the live view eases into driftCorrection (step() moves displayDrift towards it)
    private var smoothDisplayDrift = false
    private var displayDrift = matrix_identity_float4x4
    private var displayDriftTime: TimeInterval = 0
    private var displayPivot = SIMD3<Float>(repeating: 0)
    /// v9.2 loop closure: every keyframe's reduced LiDAR depth and ingest order (kept after a keyframe is evicted,
    /// with its last known pose); the latest closure's keyframe order for the cooldown
    private final class LoopEntry {
        let id: Int
        let order: Int
        let depth: LoopDepth
        weak var kf: Keyframe?
        var camToWorld: simd_float4x4
        init(id: Int, order: Int, depth: LoopDepth, kf: Keyframe, camToWorld: simd_float4x4) {
            self.id = id; self.order = order; self.depth = depth; self.kf = kf; self.camToWorld = camToWorld
        }
        var pose: simd_float4x4 {
            if let k = kf { camToWorld = k.pose.camToWorld }
            return camToWorld
        }
    }
    private var loopEntries: [LoopEntry] = []
    private var loopOrder = 0
    private let loopQueue = DispatchQueue(label: "afterfield.loopclosure", qos: .utility)
    private var loopJobBusy = false
    private var loopGeneration = 0
    private struct LoopCleanup { var ownerMin: Int; var ownerMax: Int; var oldIds: Set<Int>; var newFromOrder: Int
                                 var center: SIMD3<Float>; var prunesLeft: Int }
    private var loopCleanup: LoopCleanup?
    private(set) var loopCleanupPasses = 0
    private let loopResult = Locked<LoopJobResult?>(nil)
    /// v9.2: LiDAR ICP odometry edges (each keyframe against the previous two) for the loop pose graph
    private var loopEdges: [LoopPoseGraph.Edge] = []
    private(set) var loopOdometryMs: Double = 0
    private var lastLoopOrder = -1_000_000
    struct LoopRecord { var id = 0; var matchId = 0; var accepted = false; var reason = ""; var inliers = 0
                        var inlierRatio: Double = 0; var residualMm: Double = 0; var corrMm: Float = 0
                        var corrDeg: Float = 0; var distM: Float = 0; var angleDeg: Float = 0; var cpuMs: Double = 0
                        var graphMs: Double = 0; var photoMs: Double = 0; var photo = "" }
    /// v9.2: one record per ICP attempt (replay diagnostics)
    private(set) var loopLog: [LoopRecord] = []
    /// v9: the current world-side ARKit -> map correction, for any thread (the live view should render the map from
    /// driftForDisplay * ARKit camera transform so it lines up with what track-before-map built). Identity when off.
    let driftForDisplay = Locked(matrix_identity_float4x4)
    struct AlignRecord { var id = 0; var round = 0; var tried = false; var accepted = false; var loss0: Float = 0; var loss1: Float = 0
                         var coverage: Float = 0; var mature: Float = 0; var moveMm: Float = 0; var turnDeg: Float = 0
                         var gpuMs: Double = 0 }
    /// v9: one record per keyframe that went through track-before-map (replay diagnostics)
    private(set) var alignLog: [AlignRecord] = []
    /// v9 GPU-chained track-before-map: low-resolution rasterizers / targets per downscale factor, camera slots, state
    private var tbmRasters: [Int: TrainingRasterizer] = [:]
    private var tbmTargets: [Int: (color: MTLTexture, depth: MTLTexture)] = [:]
    private static let tbmMaxPasses = 72
    private lazy var tbmCamSlots: MTLBuffer = ctx.makeBuffer(
        length: MapTrainer.tbmMaxPasses * Int(SP_TBM_SLOTS_PER_STEP) * Int(SP_TBM_SLOT_BYTES), label: "tbm.cameras", shared: true)
    private lazy var tbmState: MTLBuffer = ctx.makeBuffer(length: MemoryLayout<TBMState>.stride, label: "tbm.state", shared: true)
    private lazy var tbmPosePartials: MTLBuffer = ctx.makeBuffer(length: poseGroups * Int(SP_POSE_STRIDE) * 4,
                                                                 label: "tbm.posePartials")
    private lazy var tbmStepPSO: MTLComputePipelineState = ctx.pipeline("tbm_pose_step")
    private lazy var tbmBestPSO: MTLComputePipelineState = ctx.pipeline("tbm_use_best")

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
    private var tsdfSnappedTotal = 0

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
                                    capacity: cfg.capacity, maxInstances: cfg.effectiveMaxTrainInstances,
                                    texCapacity: 0)   // v8.3: no surfel textures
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

    // MARK: - v9 evaluation (Tools/replay). Call only after stop() once `isStopped` is true.

    /// Training iterations finished so far (updated every iteration, unlike `stats().iterations`).
    let iterationsDone = Locked<Int>(0)
    /// Keyframes the trainer has taken off its queue (ingested or dropped).
    var pendingKeyframes: Int { pending.get().inputs.count }
    var isStopped: Bool { thread?.isFinished ?? true }

    /// The last view `evaluate` rendered: render RGB (float, black background) and target RGBA8, training resolution.
    private(set) var lastEvalImages: (render: [Float], target: [UInt8], width: Int, height: Int)?

    /// v9.2: a copy of every Gaussian (replay metrics; the trainer thread must be stopped)
    func gaussianSnapshot() -> [GaussianParams] {
        precondition(isStopped, "gaussianSnapshot() needs the trainer thread stopped")
        return map.copyParameters()
    }

    struct EvalResult {
        var id = 0
        var psnr: Float = 0           // all pixels, background black
        var psnrCovered: Float = 0    // pixels with rendered alpha > 0.5
        var coverage: Float = 0       // mean rendered alpha
        var depthCovered: Float = 0   // mean |rendered depth - LiDAR| (m) over covered pixels with depth
        var ssim: Float = 0           // luma SSIM (8x8 windows, step 4), all pixels
        var alignMoveMm: Float = 0    // v9: test-time pose alignment moved the camera this far (alignSteps > 0)
    }

    /// Renders the map from each input's pose at training resolution and compares it with the input's
    /// own image (same ingest kernel as training, so the target matches what training sees).
    /// v9: the view starts from the drift correction of the keyframe nearest in id (identity unless track-before-map
    /// ran); `alignSteps > 0` then aligns its pose to the map first (test-time pose alignment: map quality without
    /// pose error).
    func evaluate(_ inputs: [KeyframeInput], alignSteps: Int = 0) -> [EvalResult] {
        precondition(isStopped, "evaluate() needs the trainer thread stopped")
        guard let cache = textureCache else { return [] }
        let cfg = settings.get()
        let W = raster.width, H = raster.height
        let color = ctx.makeTexture(.rgba8Unorm, width: W, height: H, usage: [.shaderRead, .shaderWrite],
                                    label: "eval.color", privateStorage: false)
        let depth = ctx.makeTexture(.r16Float, width: W, height: H, usage: [.shaderRead, .shaderWrite],
                                    label: "eval.depth")
        let readback = ctx.makeBuffer(length: W * H * 16, label: "eval.readback", shared: true)
        var results: [EvalResult] = []
        for input in inputs {
            guard let yCV = makeTexture(cache, input.capturedImage, .r8Unorm, plane: 0),
                  let cCV = makeTexture(cache, input.capturedImage, .rg8Unorm, plane: 1),
                  let dCV = makeTexture(cache, input.depthMap, .r32Float, plane: 0),
                  let fCV = makeTexture(cache, input.confidenceMap, .r8Uint, plane: 0),
                  let yTex = CVMetalTextureGetTexture(yCV), let cTex = CVMetalTextureGetTexture(cCV),
                  let dTex = CVMetalTextureGetTexture(dCV), let fTex = CVMetalTextureGetTexture(fCV) else { continue }
            let K = input.intrinsics.scaled(toWidth: W, height: H)
            let kf = Keyframe(id: input.id, color: color, depth: depth, arkitTransform: input.arkitTransform,
                              intrinsics: K, timestamp: input.timestamp)
            if let near = keyframes.min(by: { abs($0.id - input.id) < abs($1.id - input.id) }) {
                kf.alignment = near.alignment
            }
            var moveMm: Float = 0
            if alignSteps > 0 && map.count > 0 {
                _ = timedRun { enc in
                    var ip = IngestParams()
                    ip.outSize = SIMD2<UInt32>(UInt32(W), UInt32(H))
                    ip.depthSize = SIMD2<UInt32>(UInt32(dTex.width), UInt32(dTex.height))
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
                }
                let start = kf.pose.camToWorld
                let a = alignToMap(kf, cfg: cfg, steps: alignSteps, gate: false)
                if a.accepted {
                    kf.alignment = a.camToWorld * CameraPose(arkitTransform: input.arkitTransform).camToWorld.inverse
                    moveMm = simd_length(a.camToWorld.translation - start.translation) * 1000
                }
            }
            let ok = timedRun { enc in
                var ip = IngestParams()
                ip.outSize = SIMD2<UInt32>(UInt32(W), UInt32(H))
                ip.depthSize = SIMD2<UInt32>(UInt32(dTex.width), UInt32(dTex.height))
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
                applyCullSettings(cfg, to: raster)
                var cam = raster.makeCamera(pose: kf.pose, intrinsics: K, numGaussians: map.count)
                cam.useTex = 0
                raster.encodeForward(enc, camera: cam, gaussians: map.currentParams, texParams: nil)
                raster.encodeLoss(enc, keyframe: kf, slot: 0, colorWeight: 1, depthWeight: 1)
            } != nil
            guard ok, let cb = ctx.trainQueue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { continue }
            blit.copy(from: raster.outColor, sourceOffset: 0, to: readback, destinationOffset: 0, size: W * H * 16)
            blit.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            let t = raster.lossTotals(slot: 0)
            var r = EvalResult()
            r.id = input.id
            let mse = t.sq / Float(3 * W * H)
            r.psnr = mse > 0 ? -10 * log10(mse) : 99
            let covMse = t.covCount > 0 ? t.covSq / (3 * t.covCount) : 0
            r.psnrCovered = covMse > 0 ? -10 * log10(covMse) : 0
            r.coverage = t.alpha / Float(W * H)
            r.depthCovered = t.covDepthCount > 0 ? t.covDepth / t.covDepthCount : 0
            r.alignMoveMm = moveMm
            // luma SSIM on the CPU
            var target = [UInt8](repeating: 0, count: W * H * 4)
            target.withUnsafeMutableBytes {
                color.getBytes($0.baseAddress!, bytesPerRow: W * 4, from: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0)
            }
            let rp = readback.contents().bindMemory(to: SIMD4<Float>.self, capacity: W * H)
            var a = [Float](repeating: 0, count: W * H), b = [Float](repeating: 0, count: W * H)
            for i in 0..<(W * H) {
                let c = rp[i]
                a[i] = 0.299 * c.x + 0.587 * c.y + 0.114 * c.z
                b[i] = (0.299 * Float(target[4 * i]) + 0.587 * Float(target[4 * i + 1]) + 0.114 * Float(target[4 * i + 2])) / 255
            }
            r.ssim = MapTrainer.ssim(a, b, width: W, height: H)
            var rgb = [Float](repeating: 0, count: W * H * 3)
            for i in 0..<(W * H) { rgb[3 * i] = rp[i].x; rgb[3 * i + 1] = rp[i].y; rgb[3 * i + 2] = rp[i].z }
            lastEvalImages = (rgb, target, W, H)
            results.append(r)
        }
        return results
    }

    // MARK: - v9 track-before-map

    struct AlignOutcome {
        var tried = false, accepted = false
        var loss0: Float = 0, loss1: Float = 0, coverage: Float = 0, mature: Float = 0
        var gpuMs: Double = 0
        var moveMm: Float = 0, turnDeg: Float = 0
        var camToWorld = matrix_identity_float4x4      // best pose found (OpenCV camera -> world)
    }

    /// Pose-only alignment of `kf` (colour and depth textures already written) to the current map, starting from
    /// kf.pose: forward + loss + backward + the Adam kernel in pose-only mode (no parameter or moment changes;
    /// only Gaussians with >= tbmMinStep Adam steps feed the pose gradient), Adam on the 6-vector with a cosine
    /// learning-rate decay, keeping the iterate with the lowest loss. Blocking: nothing may be in flight.
    /// `gate`: give up when the view barely overlaps the mature map, and accept only a clear, bounded improvement.
    private func alignToMap(_ kf: Keyframe, cfg: SLAMSettings, steps: Int, gate: Bool) -> AlignOutcome {
        var out = AlignOutcome()
        let n = map.count
        let start = kf.pose
        out.camToWorld = start.camToWorld
        guard n > 0, steps > 0 else { return out }
        let W = raster.width, H = raster.height
        let np = Float(W * H)
        applyCullSettings(cfg, to: raster)
        var ap = cfg.adamParams
        ap.posePartials = 1
        ap.poseOnly = 1
        ap.poseMinStep = cfg.tbmMinStep
        let groups = min(poseGroups, (n + adamGroupWidth - 1) / adamGroupWidth)
        let S = Int(SP_POSE_STRIDE)
        var ref = KeyframeRefine()
        var best: (loss: Float, C: simd_float4x4)?
        for it in 0...steps {
            let C = ref.correction
            let pose = CameraPose(camToWorld: (C * start.worldToCam).inverse)
            var cam = raster.makeCamera(pose: pose, intrinsics: kf.intrinsics, numGaussians: n)
            cam.useTex = cfg.useSurfelTex ? 1 : 0
            let last = it == steps
            guard let ms = timedRun({ enc in
                raster.encodeForward(enc, camera: cam, gaussians: map.currentParams, depth: kf.depth,
                                     cull: cfg.cullOccluded, texParams: map.currentTex)
                raster.encodeLoss(enc, keyframe: kf, slot: 0, colorWeight: cfg.colorWeight, depthWeight: cfg.depthWeight,
                                  noDepthColorWeight: cfg.noDepthColorWeight, background: cam.background,
                                  normDepth: cfg.normDepthLoss)
                if !last {
                    var camB = cam
                    camB.distWeight = 0
                    camB.useFreeze = 0
                    raster.encodeBackward(enc, camera: camB, texParams: map.currentTex)
                    raster.encodeAdam(enc, camera: camB, params: map.currentParams, adamM: map.currentM,
                                      adamV: map.currentV, adam: ap, posePartials: (posePartials, 0),
                                      texParams: map.currentTex, texM: map.currentTexM, texV: map.currentTexV)
                }
            }) else { break }
            out.gpuMs += ms
            let t = raster.lossTotals(slot: 0)
            let loss = t.l1 / (3 * np) + cfg.depthWeight * t.depthL1 / np
            if it == 0 {
                out.loss0 = loss
                out.coverage = t.alpha / np
            }
            if best == nil || loss < best!.loss { best = (loss, C) }
            if last { break }
            let p = posePartials.contents().bindMemory(to: Float.self, capacity: groups * S)
            var g6 = [Double](repeating: 0, count: 6)
            var touched: Double = 0
            for q in 0..<groups {
                for k in 0..<6 { g6[k] += Double(p[q * S + k]) }
                touched += Double(p[q * S + 6])
            }
            if it == 0 {
                out.mature = Float(touched)
                if gate && (out.coverage < cfg.tbmMinCoverage || touched < 500) {
                    out.loss1 = loss
                    return out
                }
                out.tried = true
            }
            guard touched > 0, g6.allSatisfy({ $0.isFinite }) else { break }
            let f = 0.1 + 0.45 * (1 + cos(Double.pi * Double(it) / Double(max(1, steps - 1))))
            ref.poseStep(g6, lrT: Double(cfg.tbmLrT) * f, lrR: Double(cfg.tbmLrR) * f)
        }
        guard let b = best else { return out }
        out.loss1 = b.loss
        out.camToWorld = (b.C * start.worldToCam).inverse
        out.moveMm = simd_length(out.camToWorld.translation - start.camToWorld.translation) * 1000
        let dq = simd_quatf(out.camToWorld.rotation3x3 * start.camToWorld.rotation3x3.transpose)
        out.turnDeg = dq.angle.isFinite ? min(dq.angle, 2 * .pi - dq.angle) * 180 / .pi : 0
        if gate {
            out.accepted = out.tried && out.loss1 < out.loss0 * (1 - cfg.tbmMinGain) &&
                           out.moveMm <= cfg.tbmMaxT * 1000 && out.turnDeg <= cfg.tbmMaxRDeg
        } else {
            out.accepted = out.loss1 < out.loss0
        }
        return out
    }

    /// v9: the low-resolution rasterizer and targets for downscale factor `f` (made on first use).
    private func tbmLevel(_ f: Int) -> (raster: TrainingRasterizer, color: MTLTexture, depth: MTLTexture) {
        let w = max(16, raster.width / f), h = max(16, raster.height / f)
        if let r = tbmRasters[f], r.width == w, r.height == h, let t = tbmTargets[f] { return (r, t.color, t.depth) }
        let cfg = settings.get()
        let r = TrainingRasterizer(ctx: ctx, width: w, height: h, capacity: map.capacity,
                                   maxInstances: max(1 << 20, cfg.effectiveMaxTrainInstances / f), texCapacity: 0)
        let c = ctx.makeTexture(.rgba8Unorm, width: w, height: h, usage: [.shaderRead, .shaderWrite], label: "tbm.color\(f)")
        let d = ctx.makeTexture(.r16Float, width: w, height: h, usage: [.shaderRead, .shaderWrite], label: "tbm.depth\(f)")
        tbmRasters[f] = r
        tbmTargets[f] = (c, d)
        return (r, c, d)
    }

    /// v9: encodes the whole pose-only alignment of a new keyframe (coarse level, then the main level), every pass's
    /// camera in tbmCamSlots and moved between passes by tbm_pose_step. Result in tbmState (read by applyAlignment).
    private func encodeAlignment(_ enc: MTLComputeCommandEncoder, cfg: SLAMSettings, kf: Keyframe, start: CameraPose,
                                 input: KeyframeInput, yTex: MTLTexture, cTex: MTLTexture, dTex: MTLTexture, fTex: MTLTexture) {
        let n = map.count
        let f = max(1, cfg.tbmScale)
        var levels: [(f: Int, steps: Int)] = []
        if cfg.tbmCoarseSteps > 0 { levels.append((2 * f, cfg.tbmCoarseSteps)) }
        levels.append((f, max(1, cfg.tbmSteps)))
        let totalPasses = levels.reduce(0) { $0 + $1.steps } + 1
        guard totalPasses < MapTrainer.tbmMaxPasses else { return }
        let w2c = start.worldToCam
        var ap = cfg.adamParams
        ap.posePartials = 1
        ap.poseOnly = 1
        ap.poseMinStep = cfg.tbmMinStep
        let groups = UInt32(min(poseGroups, (n + adamGroupWidth - 1) / adamGroupWidth))
        let slotsPer = Int(SP_TBM_SLOTS_PER_STEP)
        var pass = 0
        for (li, level) in levels.enumerated() {
            let (r, tColor, tDepth) = tbmLevel(level.f)
            // targets at this level's resolution (same ingest kernel as training)
            var ip = IngestParams()
            ip.outSize = SIMD2<UInt32>(UInt32(r.width), UInt32(r.height))
            ip.depthSize = SIMD2<UInt32>(UInt32(dTex.width), UInt32(dTex.height))
            ip.minConfidence = cfg.minConfidence
            ip.minDepth = cfg.minDepth
            ip.maxDepth = cfg.maxDepth
            enc.setTexture(yTex, index: 0)
            enc.setTexture(cTex, index: 1)
            enc.setTexture(dTex, index: 2)
            enc.setTexture(fTex, index: 3)
            enc.setTexture(tColor, index: 4)
            enc.setTexture(tDepth, index: 5)
            enc.setBytes(&ip, length: MemoryLayout<IngestParams>.stride, index: 0)
            enc.dispatch2D(ingestPSO, width: r.width, height: r.height)
            let K = input.intrinsics.scaled(toWidth: r.width, height: r.height)
            let target = Keyframe(id: kf.id, color: tColor, depth: tDepth, arkitTransform: kf.arkitTransform,
                                  intrinsics: K, timestamp: kf.timestamp)
            applyCullSettings(cfg, to: r)
            r.cameraSlots = tbmCamSlots
            // v9: a fixed sparse tile pattern (same every pass, so losses stay comparable): 1 = checkerboard (1/2),
            // 2 = every other tile in x and y (1/4). Instances in the other tiles are dropped before the sort.
            var mask: [UInt8]? = nil
            if cfg.tbmTileMask > 0 {
                var m = [UInt8](repeating: 0, count: r.numTiles)
                for t in 0..<r.numTiles {
                    let tx = t % r.tilesX, ty = t / r.tilesX
                    m[t] = (cfg.tbmTileMask == 1 ? (tx + ty) % 2 == 0 : (tx % 2 == 0 && ty % 2 == 0)) ? 1 : 0
                }
                mask = TrainingRasterizer.usable(m) ? m : nil
            }
            var activePixels = r.width * r.height
            if let m = mask { activePixels = (0..<r.numTiles).reduce(0) { $0 + (m[$1] != 0 ? r.tilePixels($1) : 0) } }
            let finalLevel = li == levels.count - 1
            let passes = level.steps + (finalLevel ? 1 : 0)
            if li > 0 {
                // continue from the best iterate of the coarser level
                var sp = TBMStepParams()
                sp.w0 = w2c.columns.0; sp.w1 = w2c.columns.1; sp.w2 = w2c.columns.2; sp.w3 = w2c.columns.3
                sp.slotFirst = UInt32(pass * slotsPer)
                sp.slotCount = UInt32(slotsPer)
                enc.setComputePipelineState(tbmBestPSO)
                enc.setBuffer(tbmState, offset: 0, index: 0)
                enc.setBuffer(tbmCamSlots, offset: 0, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<TBMStepParams>.stride, index: 2)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
            for it in 0..<passes {
                let step = it < level.steps
                r.cameraSlotCursor = pass * slotsPer
                var cam = r.makeCamera(pose: start, intrinsics: K, numGaussians: n)
                cam.useTex = 0
                r.encodeForward(enc, camera: cam, gaussians: map.currentParams, depth: tDepth, cull: cfg.cullOccluded,
                                mask: mask)
                r.encodeLoss(enc, keyframe: target, slot: 0, colorWeight: cfg.colorWeight, depthWeight: cfg.depthWeight,
                             noDepthColorWeight: cfg.noDepthColorWeight, background: cam.background, mask: mask,
                             normDepth: cfg.normDepthLoss)
                if step {
                    var camB = cam
                    camB.distWeight = 0
                    camB.useFreeze = 0
                    r.encodeBackward(enc, camera: camB, mask: mask)
                    r.encodeAdam(enc, camera: camB, params: map.currentParams, adamM: map.currentM, adamV: map.currentV,
                                 adam: ap, posePartials: (tbmPosePartials, 0))
                }
                var sp = TBMStepParams()
                sp.w0 = w2c.columns.0; sp.w1 = w2c.columns.1; sp.w2 = w2c.columns.2; sp.w3 = w2c.columns.3
                sp.groups = step ? groups : 0
                sp.numTiles = UInt32(r.numTiles)
                sp.slotFirst = UInt32((pass + 1) * slotsPer)
                sp.slotCount = step ? UInt32(slotsPer) : 0
                sp.first = pass == 0 ? 1 : 0
                sp.doStep = step ? 1 : 0
                sp.resetBest = (li > 0 && it == 0) ? 1 : 0
                sp.yawOnly = cfg.poseYawOnly ? 1 : 0
                let fr = 0.1 + 0.45 * (1 + cos(Float.pi * Float(it) / Float(max(1, level.steps - 1))))
                sp.lrT = cfg.tbmLrT * fr * Float(li == 0 && levels.count > 1 ? 2 : 1)
                sp.lrR = cfg.tbmLrR * fr * Float(li == 0 && levels.count > 1 ? 2 : 1)
                sp.invNumPixels = 1 / Float(max(1, activePixels))
                sp.depthWeight = cfg.depthWeight
                enc.setComputePipelineState(tbmStepPSO)
                enc.setBuffer(tbmPosePartials, offset: 0, index: 0)
                enc.setBuffer(r.lossPartials, offset: 0, index: 1)
                enc.setBuffer(tbmState, offset: 0, index: 2)
                enc.setBuffer(tbmCamSlots, offset: 0, index: 3)
                enc.setBytes(&sp, length: MemoryLayout<TBMStepParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                pass += 1
            }
            r.cameraSlots = nil
        }
    }

    /// v9 diagnostics: training pose of every keyframe in memory (ARKit convention: alignment, refinement), by id.
    func keyframeTransforms() -> [Int: simd_float4x4] {
        var out: [Int: simd_float4x4] = [:]
        for k in keyframes { out[k.id] = k.pose.camToWorld * kFlipYZ }
        return out
    }

    /// v9 diagnostics: GPU ms per stage of one pose-only alignment pass at downscale `f` (1 = training resolution),
    /// from the newest keyframe's pose. Trainer stopped only (Tools/replay --profile-tbm).
    func profileAlignmentPass(scale f: Int) -> [(String, Double)] {
        guard isStopped, let kf = keyframes.last, map.count > 0 else { return [] }
        let cfg = settings.get()
        let (r, tColor, tDepth): (TrainingRasterizer, MTLTexture, MTLTexture) = f <= 0 ? (raster, kf.color, kf.depth) : tbmLevel(f)
        let K = kf.intrinsics.scaled(toWidth: r.width, height: r.height)
        let target = Keyframe(id: kf.id, color: tColor, depth: tDepth, arkitTransform: kf.arkitTransform, intrinsics: K,
                              timestamp: kf.timestamp)
        applyCullSettings(cfg, to: r)
        var cam = r.makeCamera(pose: kf.pose, intrinsics: K, numGaussians: map.count)
        cam.useTex = 0
        var ap = cfg.adamParams
        ap.posePartials = 1
        ap.poseOnly = 1
        ap.poseMinStep = cfg.tbmMinStep
        var rows: [(String, Double)] = []
        let cull = cfg.cullOccluded
        if cull { rows.append(("tileDepth", timedRun { r.encodeTileDepth($0, depth: tDepth, cull: true) } ?? -1)); cam.cullTiles = 1 }
        for _ in 0..<2 {        // second round is the steady-state timing
            rows = rows.filter { $0.0 == "tileDepth" }
            rows.append(("preprocess", timedRun { r.encodePreprocess($0, camera: cam, gaussians: self.map.currentParams) } ?? -1))
            rows.append(("binning", timedRun { r.encodeBinning($0, camera: cam) } ?? -1))
            rows.append(("sort", timedRun { r.encodeSort($0) } ?? -1))
            rows.append(("render", timedRun { r.encodeRender($0, camera: cam) } ?? -1))
            rows.append(("loss", timedRun { r.encodeLoss($0, keyframe: target, slot: 0, colorWeight: cfg.colorWeight,
                                                         depthWeight: cfg.depthWeight) } ?? -1))
            var camB = cam
            camB.distWeight = 0
            rows.append(("backward", timedRun { r.encodeBackward($0, camera: camB) } ?? -1))
            rows.append(("adam(pose only)", timedRun { r.encodeAdam($0, camera: camB, params: self.map.currentParams,
                                                                     adamM: self.map.currentM, adamV: self.map.currentV,
                                                                     adam: ap, posePartials: (self.tbmPosePartials, 0)) } ?? -1))
        }
        rows.append(("instances", Double(r.lastInstanceCount)))
        return rows
    }

    /// v9: reads the GPU alignment result, applies the gates and the drift carry-over (trainer thread).
    @discardableResult
    private func applyAlignment(_ kf: Keyframe, start: CameraPose, gpuMs: Double, cfg: SLAMSettings, round: Int = 0) -> Bool {
        let st = tbmState.contents().load(as: TBMState.self)
        var a = AlignOutcome()
        a.gpuMs = gpuMs
        a.loss0 = st.loss0
        let ratio = st.ratio * st.bestLoss / max(st.levelLoss0, 1e-12)
        a.loss1 = st.loss0 * ratio
        a.coverage = st.coverage0
        a.mature = st.mature0
        a.tried = a.coverage >= cfg.tbmMinCoverage && a.mature >= 500 && ratio.isFinite
        let B = simd_float4x4(st.b0, st.b1, st.b2, st.b3)
        a.camToWorld = (B * start.worldToCam).inverse
        a.moveMm = simd_length(a.camToWorld.translation - start.camToWorld.translation) * 1000
        let dq = simd_quatf(a.camToWorld.rotation3x3 * start.camToWorld.rotation3x3.transpose)
        a.turnDeg = dq.angle.isFinite ? min(dq.angle, 2 * .pi - dq.angle) * 180 / .pi : 0
        a.accepted = a.tried && ratio < 1 - cfg.tbmMinGain && a.moveMm <= cfg.tbmMaxT * 1000 &&
                     a.turnDeg <= cfg.tbmMaxRDeg && a.camToWorld.translation.x.isFinite
        if a.accepted {
            let dk = a.camToWorld * CameraPose(arkitTransform: kf.arkitTransform).camToWorld.inverse
            kf.alignment = dk
            driftCorrection = MapTrainer.blendCorrection(driftCorrection, dk, alpha: min(max(cfg.tbmBlend, 0), 1),
                                                         pivot: a.camToWorld.translation)
        }
        alignLog.append(AlignRecord(id: kf.id, round: round, tried: a.tried, accepted: a.accepted, loss0: a.loss0, loss1: a.loss1,
                                    coverage: a.coverage, mature: a.mature, moveMm: a.moveMm, turnDeg: a.turnDeg,
                                    gpuMs: a.gpuMs))
        if alignLog.count > 2000 { alignLog.removeFirst(alignLog.count - 2000) }
        // HUD / metrics; one console line per keyframe (xcrun devicectl ... --console shows it)
        let log = alignLog
        let acc = log.filter { $0.accepted }
        statsBox.update { s in
            s.tbmTried = log.count
            s.tbmAccepted = acc.count
            s.tbmLastMs = gpuMs
            s.tbmMeanMs = log.map { $0.gpuMs }.reduce(0, +) / Double(max(1, log.count))
            s.tbmMoveMm = acc.isEmpty ? 0 : Double(acc.map { $0.moveMm }.reduce(0, +)) / Double(acc.count)
        }
        print(String(format: "Afterfield TBM kf %d r%d %@ cov %.2f loss %.4f->%.4f move %.1f mm %.2f deg GPU %.1f ms",
                     kf.id, round, a.accepted ? "ACC" : (a.tried ? "rej" : "---"), a.coverage, a.loss0, a.loss1,
                     a.moveMm, a.turnDeg, gpuMs))
        // another round when this one moved the pose and the loss was still dropping clearly
        return a.accepted && a.loss1 < a.loss0 * (1 - cfg.tbmEscalateGain)
    }

    /// v9: moves `from` toward `to` (world-side corrections) by `alpha`, the rotation pivoting at `pivot`.
    static func blendCorrection(_ from: simd_float4x4, _ to: simd_float4x4, alpha: Float,
                                pivot c: SIMD3<Float>) -> simd_float4x4 {
        let d = to * from.inverse
        let Rd = d.rotation3x3
        let td = d.translation
        let o = Rd * c + td - c
        let q = simd_quatf(Rd)
        let qs = simd_slerp(simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), q, alpha)
        let Rs = simd_float3x3(qs)
        let ts = c + alpha * o - Rs * c
        let ds = simd_float4x4(SIMD4<Float>(Rs.columns.0, 0), SIMD4<Float>(Rs.columns.1, 0), SIMD4<Float>(Rs.columns.2, 0),
                               SIMD4<Float>(ts, 1))
        return ds * from
    }

    static func ssim(_ a: [Float], _ b: [Float], width W: Int, height H: Int) -> Float {
        let c1: Float = 0.01 * 0.01, c2: Float = 0.03 * 0.03
        var total: Float = 0
        var n = 0
        var y = 0
        while y + 8 <= H {
            var x = 0
            while x + 8 <= W {
                var ma: Float = 0, mb: Float = 0
                for j in 0..<8 { for i in 0..<8 { let k = (y + j) * W + x + i; ma += a[k]; mb += b[k] } }
                ma /= 64; mb /= 64
                var va: Float = 0, vb: Float = 0, cov: Float = 0
                for j in 0..<8 { for i in 0..<8 {
                    let k = (y + j) * W + x + i
                    let da = a[k] - ma, db = b[k] - mb
                    va += da * da; vb += db * db; cov += da * db
                } }
                va /= 63; vb /= 63; cov /= 63
                total += ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
                n += 1
                x += 4
            }
            y += 4
        }
        return n > 0 ? total / Float(n) : 0
    }

    /// v9 Phase 2: share of Gaussians currently frozen (flag in adamM.scaleOwner.w). Trainer stopped only.
    func frozenFraction() -> Double {
        let n = map.count
        guard n > 0, isStopped else { return 0 }
        let bytes = n * MemoryLayout<GaussianParams>.stride
        let tmp = ctx.makeBuffer(length: bytes, label: "eval.adamM", shared: true)
        guard let cb = ctx.trainQueue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { return 0 }
        blit.copy(from: map.currentM, sourceOffset: 0, to: tmp, destinationOffset: 0, size: bytes)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let p = tmp.contents().bindMemory(to: GaussianParams.self, capacity: n)
        var frozen = 0
        for i in 0..<n where p[i].scaleOwner.w > 0.5 { frozen += 1 }
        return Double(frozen) / Double(n)
    }

    /// Exports the live map as PLY (same writer as the app's export).
    func exportPLY(to url: URL) -> Bool {
        let n = map.count
        guard n > 0 else { return false }
        let ptr = map.currentParams.contents().bindMemory(to: GaussianParams.self, capacity: n)
        do { try PLYExporter.write(Array(UnsafeBufferPointer(start: ptr, count: n)), to: url) } catch { return false }
        return true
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
        easeDisplayDrift()
        settleDetail(wait: false)
        if pendingResolve == nil && detailCB == nil { pollLoopResult() }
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
                                           thermalFactor: thermalFactor, adaptive: cfg.adaptiveTrainBudget)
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
        // v9: a track-before-map keyframe resolves in two buffers (alignment, then seeding)
        while pendingResolve != nil { resolvePending(wait: true) }
        lastCommitted?.waitUntilCompleted()
        lastCommitted = nil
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
        r.rowSkip = cfg.rasterRowSkip
        // v9 experiment: degree-1 view-dependent colour (buffers made on first use; they follow compaction swaps)
        if cfg.viewDependentColor && map.currentSH == nil { map.enableSH(ctx: ctx) }
        r.shBuffers = cfg.viewDependentColor ? map.currentSH : nil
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
        // 0. (v9.2) loop closure: LiDAR ICP against an old keyframe the camera came back to; moves the keyframes in
        // between and the drift correction before anything below uses them (track-before-map refines the residual)
        if cfg.loopClosure { loopClose(kf, input: input, cfg: cfg, textures: (yTex, cTex, dTex, fTex)) }
        let depthW = dTex.width, depthH = dTex.height
        // v4.0: the keyframe's LiDAR goes into the TSDF (CPU copy into its frame buffers; GPU fusion below).
        // v8.1: safe without a wait: the previous keyframe's fusion finished before its result was resolved.
        let useTSDF = cfg.tsdfCarve && tsdf.loadFrame(depth: input.depthMap, confidence: input.confidenceMap)

        guard var cb = makeChainedCB("keyframe \(input.id)"), var enc = cb.makeComputeCommandEncoder() else { return }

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

        // 1c. (v9) track-before-map: align the keyframe to the mature map before it seeds anything. Blocking
        // prototype (drains the timeline); the keyframe starts from the drift correction of the previous ones.
        if cfg.trackBeforeMap && cfg.tbmLegacy && map.count > 0 && !keyframes.isEmpty {
            enc.endEncoding()
            commitChained(cb)
            cb.waitUntilCompleted()
            waitForInflight()
            kf.alignment = driftCorrection
            let a = alignToMap(kf, cfg: cfg, steps: max(1, cfg.tbmSteps), gate: true)
            if a.accepted {
                let dk = a.camToWorld * CameraPose(arkitTransform: kf.arkitTransform).camToWorld.inverse
                kf.alignment = dk
                driftCorrection = MapTrainer.blendCorrection(driftCorrection, dk, alpha: min(max(cfg.tbmBlend, 0), 1),
                                                             pivot: a.camToWorld.translation)
            }
            alignLog.append(AlignRecord(id: kf.id, tried: a.tried, accepted: a.accepted, loss0: a.loss0, loss1: a.loss1,
                                        coverage: a.coverage, mature: a.mature, moveMm: a.moveMm, turnDeg: a.turnDeg,
                                        gpuMs: a.gpuMs))
            guard let cb2 = makeChainedCB("keyframe \(input.id) seed"), let enc2 = cb2.makeComputeCommandEncoder() else { return }
            cb = cb2
            enc = enc2
        } else if cfg.trackBeforeMap || cfg.loopClosure {
            kf.alignment = driftCorrection
        }

        // 2.-5. seed and fuse (v9: a nested function, so track-before-map can run it once the alignment finished)
        func encodeSeed(_ cb: MTLCommandBuffer, _ enc: MTLComputeCommandEncoder) {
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
            dp.pad1 = cfg.seedFaceCamera ? 1 : 0     // v8.3: no-normal seeds face the camera
            dp.pad0 = UInt32(max(0, min(2, cfg.flatPlanarCoarsen)))   // v8.4: flat planar seed coarsening
            dp.pad2 = UInt32(max(0, min(200, cfg.colorSeedDepthTol * 1000)).rounded())   // v8.4.3
            var vp = verifyParams(cfg, depthWidth: depthW, depthHeight: depthH,
                                  rawRecovery: !cfg.useSmoothedDepth && input.usesRawDepth)
            let maxVerify = Int(SP_VERIFY_VIEWS)
            var verifyTextures: [MTLTexture?] = verifyViews.prefix(maxVerify).map { verifyRing[$0.slot] }
            while verifyTextures.count < maxVerify { verifyTextures.append(dTex) }    // unused slots (numViews)
            // v8.1: zeroed on the GPU (a CPU store could race a queued command buffer); before the densify bindings
            ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_VERIFY_REJECT) * 4, value: 0, count: 1)
            ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_VERIFY_CHECK) * 4, value: 0, count: 1)
            // v9 Phase 1: fuse this keyframe into the TSDF first and seed from the fused depth (holes filled, mode 2 also
            // denoised). Off (fusedSeeding 0): raw LiDAR, and the TSDF is updated after densify as before.
            var seedDepth: MTLTexture = dTex, seedConf: MTLTexture = fTex
            let fusedSeed = useTSDF && cfg.fusedSeeding > 0
            if fusedSeed {
                tsdf.encodeIntegrate(enc, camToWorld: kf.pose.camToWorld, depthIntrinsics: Kd.packed, cfg: cfg)
                if fusedDepthTex?.width != depthW || fusedDepthTex?.height != depthH {
                    fusedDepthTex = ctx.makeTexture(.r32Float, width: depthW, height: depthH, usage: [.shaderRead, .shaderWrite],
                                                    label: "seed.fusedDepth")
                    fusedConfTex = ctx.makeTexture(.r8Uint, width: depthW, height: depthH, usage: [.shaderRead, .shaderWrite],
                                                   label: "seed.fusedConf")
                }
                if let fd = fusedDepthTex, let fc = fusedConfTex {
                    tsdf.encodeFusedDepth(enc, depth: dTex, confidence: fTex, outDepth: fd, outConfidence: fc,
                                          camToWorld: kf.pose.camToWorld, depthIntrinsics: Kd.packed, cfg: cfg)
                    seedDepth = fd
                    seedConf = fc
                }
            }
            enc.setTexture(seedDepth, index: 0)
            enc.setTexture(seedConf, index: 1)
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
            if useTSDF && !fusedSeed { tsdf.encodeIntegrate(enc, camToWorld: kf.pose.camToWorld, depthIntrinsics: Kd.packed, cfg: cfg) }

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

        // 1d. (v9) GPU-chained track-before-map: the alignment passes run in this buffer; seeding follows in a second
        // buffer once it finished (no CPU wait: training keeps going in between, on the map as it was).
        if cfg.trackBeforeMap && !cfg.tbmLegacy && map.count > 0 && !keyframes.isEmpty {
            kf.alignment = driftCorrection
            let keep = (yCV, cCV, dCV, fCV)
            // v9.2: a large revisit drift needs more than one round: while a round is accepted and still improving
            // clearly, another round starts from its result (up to tbmRounds; each round is one buffer)
            var round = 0
            func launchAlignment(_ cbA: MTLCommandBuffer, _ encA: MTLComputeCommandEncoder) {
                let start = kf.pose
                encodeAlignment(encA, cfg: cfg, kf: kf, start: start, input: input, yTex: yTex, cTex: cTex, dTex: dTex, fTex: fTex)
                encA.endEncoding()
                pendingResolve = PendingResolve(cb: cbA, blocksTraining: false, isIngest: true) { [unowned self] done in
                    withExtendedLifetime(keep) {}
                    guard done.status == .completed else {
                        print("Keyframe alignment buffer failed: \(String(describing: done.error))")
                        self.kfTextures.recycle(kf)
                        return
                    }
                    let again = self.applyAlignment(kf, start: start, gpuMs: (done.gpuEndTime - done.gpuStartTime) * 1000,
                                                    cfg: cfg, round: round)
                    round += 1
                    if again && round < max(1, cfg.tbmRounds),
                       let cbR = self.makeChainedCB("keyframe \(input.id) align \(round)"),
                       let encR = cbR.makeComputeCommandEncoder() {
                        launchAlignment(cbR, encR)
                        return
                    }
                    guard let cb2 = self.makeChainedCB("keyframe \(input.id) seed"),
                          let enc2 = cb2.makeComputeCommandEncoder() else { return }
                    encodeSeed(cb2, enc2)
                }
                commitChained(cbA)
            }
            launchAlignment(cb, enc)
            return
        }
        encodeSeed(cb, enc)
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
        let seedFilled = cfg.fusedSeeding > 0 ? tsdf.filledLast : 0, seedFused = cfg.fusedSeeding > 0 ? tsdf.fusedLast : 0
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
            st.seedFilledTotal += seedFilled
            st.seedFusedTotal += seedFused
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

    private func sampleKeyframe(uniform: Bool, replayShare: Float = 0) -> Keyframe {
        let n = keyframes.count
        if uniform { return keyframes[Int.random(in: 0..<n)] }
        // v8.4: a fixed share of iterations replays any stored keyframe, so regions seen earlier keep being optimised
        // jointly with the new ones (the burst below took ~60 % for the newest 8, the rest was half recent again:
        // old regions got ~20 % and drifted apart from new ones -- the seams where two scan passes meet)
        if replayShare > 0, Float.random(in: 0..<1) < replayShare { return keyframes[Int.random(in: 0..<n)] }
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
        let kf = sampleKeyframe(uniform: uniformSampling, replayShare: cfg.kfReplayShare)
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
        if cfg.freezeConverged {
            var wake = 1
            while wake < max(1, cfg.freezeWake) { wake <<= 1 }
            camB.useFreeze = 1
            camB.freezeWakeMask = UInt32(wake - 1)
            camB.freezeIter = UInt32(truncatingIfNeeded: iteration)
        }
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
        let poseMaxT = cfg.poseMaxT, poseMaxR = cfg.poseMaxRDeg * .pi / 180, poseYawOnly = cfg.poseYawOnly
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
                        let up: SIMD3<Float>? = poseYawOnly ? {
                            let c1 = kf.pose.worldToCam.columns.1
                            return SIMD3<Float>(c1.x, c1.y, c1.z)
                        }() : nil
                        kf.refine.update { $0.poseStep(g6, lrT: lrT, lrR: lrR, maxT: poseMaxT, maxR: poseMaxR, upAxis: up) }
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
        iterationsDone.set(iteration)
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
        if encodeLoopCleanup(enc, cfg, count: n) { enc.memoryBarrier(scope: .buffers) }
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
        if let sh = map.currentSH {
            // v9 experiment: the SH colour moves with its Gaussian (texture bindings, unused since v8.3)
            enc.setBuffer(sh.p, offset: 0, index: 9)
            enc.setBuffer(sh.m, offset: 0, index: 10)
            enc.setBuffer(sh.v, offset: 0, index: 11)
            enc.setBuffer(map.shP[other], offset: 0, index: 12)
            enc.setBuffer(map.shM[other], offset: 0, index: 13)
            enc.setBuffer(map.shV[other], offset: 0, index: 14)
            enc.setValue(UInt32(SP_SH_FLOATS), index: 15)
        } else {
            enc.setBuffer(map.currentTex, offset: 0, index: 9)
            enc.setBuffer(map.currentTexM, offset: 0, index: 10)
            enc.setBuffer(map.currentTexV, offset: 0, index: 11)
            enc.setBuffer(map.texParams[other], offset: 0, index: 12)
            enc.setBuffer(map.texM[other], offset: 0, index: 13)
            enc.setBuffer(map.texV[other], offset: 0, index: 14)
            enc.setValue(UInt32(0), index: 15)
        }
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
            tsdfSnappedTotal += tsdf.snappedLast
            let total = tsdfCarvedTotal, snapped = tsdfSnappedTotal
            statsBox.update { $0.tsdfCarveMs = ms; $0.tsdfCarved = total; $0.tsdfSnapped = snapped }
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
    /// v9.3: after an accepted loop closure, the keyframes between the old one and the closing one seeded a copy of
    /// the revisited surfaces at drifted poses. For the next few prunes, the corrected new keyframes and the old
    /// keyframes near the revisit (which agree with each other) carve those keyframes' Gaussians that they see
    /// through: in front of their LiDAR surface by more than the margin in >= loopCleanupMinViolations views.
    private func encodeLoopCleanup(_ enc: MTLComputeCommandEncoder, _ cfg: SLAMSettings, count n: Int) -> Bool {
        guard var job = loopCleanup, n > 0 else { return false }
        job.prunesLeft -= 1
        loopCleanup = job.prunesLeft > 0 ? job : nil
        let maxViews = Int(SP_CARVE_VIEWS)
        var orderById: [Int: Int] = [:]
        for e in loopEntries { orderById[e.id] = e.order }
        let fresh = keyframes.filter { (orderById[$0.id] ?? -1) >= job.newFromOrder }.suffix(maxViews / 2)
        let old = keyframes.filter { job.oldIds.contains($0.id) }
            .sorted { simd_length($0.pose.camToWorld.translation - job.center) < simd_length($1.pose.camToWorld.translation - job.center) }
        var views = Array(fresh)
        views.append(contentsOf: old.prefix(maxViews - views.count))
        guard views.count >= 2 else { return false }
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
        cp.marginAbs = cfg.loopCleanupMargin
        cp.marginRel = cfg.carveMarginRel
        cp.minViolations = UInt32(max(1, cfg.loopCleanupMinViolations))
        cp.supportRatio = cfg.loopCleanupSupportRatio
        cp.ownerFilter = 1
        cp.ownerMin = UInt32(job.ownerMin)
        cp.ownerMax = UInt32(job.ownerMax)
        cp.behindBand = cfg.loopCleanupBehind
        if !cfg.carveFloaters {
            ctx.encodeFill(enc, buffer: raster.counts, offset: Int(SP_COUNT_CARVED) * 4, value: 0, count: 1)
        }
        var textures: [MTLTexture?] = views.map { $0.depth }
        while textures.count < maxViews { textures.append(views[0].depth) }
        enc.setBuffer(map.currentParams, offset: 0, index: 0)
        enc.setBytes(&cp, length: MemoryLayout<CarveParams>.stride, index: 1)
        enc.setBuffer(raster.counts, offset: 0, index: 2)
        enc.setTextures(textures, range: 0..<maxViews)
        enc.dispatch1D(carvePSO, count: n)
        loopCleanupPasses += 1
        return true
    }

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

    // MARK: - v9.2 loop closure (LiDAR ICP against an old keyframe)

    // v9.3 asynchronous loop closure (default): the keyframe's reduced LiDAR depth and the candidate search run at
    // ingest (~1 ms); the ICP and its gates run on a background queue; step() picks the result up, runs the
    // fresh-view photometric gate (one small render) and corrects the closing keyframe, the ones ingested since and
    // the drift correction. Neither the display nor the keyframe ingest waits for the ICP.
    private struct LoopCandidate { let id: Int; let order: Int; let depth: LoopDepth; let pose: simd_float4x4; let d: Float; let a: Float }
    private struct LoopJobResult { var kfId: Int; var order: Int; var matchOrder: Int; var pred: simd_float4x4
                                   var measured: simd_float4x4?; var rec: LoopRecord; var t0: CFTimeInterval; var generation = 0 }

    private func loopClose(_ kf: Keyframe, input: KeyframeInput, cfg: SLAMSettings,
                           textures: (y: MTLTexture, c: MTLTexture, d: MTLTexture, f: MTLTexture)) {
        if cfg.loopMoveOld { loopCloseSync(kf, input: input, cfg: cfg, textures: textures); return }
        if loopCleanup != nil { pruneDue = true }       // v9.3: one drifted-layer carve per keyframe after a closure
        let t0 = CACurrentMediaTime()
        guard let depth = LoopDepth(depthMap: input.depthMap, confidence: input.confidenceMap,
                                    intrinsics: input.intrinsics, step: 2,
                                    minConfidence: UInt8(clamping: max(cfg.minConfidence, 1)),
                                    minDepth: cfg.minDepth, maxDepth: min(cfg.maxDepth, 4)) else { return }
        let order = loopOrder
        loopOrder += 1
        let pred = CameraPose(arkitTransform: driftCorrection * kf.arkitTransform).camToWorld
        defer {
            loopEntries.append(LoopEntry(id: kf.id, order: order, depth: depth, kf: kf, camToWorld: pred))
            if loopEntries.count > 400 {
                let gone = loopEntries.remove(at: Int.random(in: 0..<(loopEntries.count - 50)))
                loopEdges = loopEdges.filter { $0.i != gone.id && $0.j != gone.id }
            }
        }
        guard !loopJobBusy, order - lastLoopOrder > cfg.loopCooldown else { return }
        let c = pred.translation
        let fwd = SIMD3<Float>(pred.columns.2.x, pred.columns.2.y, pred.columns.2.z)
        var cands: [(LoopCandidate, Float)] = []
        for e in loopEntries where order - e.order >= cfg.loopMinGap {
            let p = e.pose
            let d = simd_length(p.translation - c)
            guard d < cfg.loopMaxDist else { continue }
            let f = SIMD3<Float>(p.columns.2.x, p.columns.2.y, p.columns.2.z)
            let a = acos(min(max(simd_dot(f, fwd), -1), 1)) * 180 / .pi
            guard a < cfg.loopMaxAngleDeg else { continue }
            cands.append((LoopCandidate(id: e.id, order: e.order, depth: e.depth, pose: p, d: d, a: a),
                          d / cfg.loopMaxDist + a / cfg.loopMaxAngleDeg))
        }
        cands.sort { $0.1 < $1.1 }
        let list = cands.prefix(6).map { $0.0 }
        guard let first = list.first else { return }
        loopJobBusy = true
        let kfId = kf.id
        let box = loopResult
        let generation = loopGeneration
        loopQueue.async {
            var rec = LoopRecord(id: kfId, matchId: first.id, distM: first.d, angleDeg: first.a)
            let measured = MapTrainer.loopMeasure(depth: depth, pred: pred, cands: list, cfg: cfg, rec: &rec)
            box.set(LoopJobResult(kfId: kfId, order: order, matchOrder: first.order, pred: pred, measured: measured,
                                  rec: rec, t0: t0, generation: generation))
        }
    }

    /// Background: ICP against the best candidate, the accept gates and the second-edge agreement. Returns the
    /// measured camera->world pose of the new keyframe, or nil (rec.reason says why).
    private static func loopMeasure(depth: LoopDepth, pred: simd_float4x4, cands: [LoopCandidate], cfg: SLAMSettings,
                                    rec: inout LoopRecord) -> simd_float4x4? {
        let cand = cands[0]
        let c = pred.translation
        func moveAt(_ d: simd_float4x4, _ p: SIMD3<Float>) -> Float {
            let m = d * SIMD4<Float>(p, 1)
            return simd_length(SIMD3<Float>(m.x, m.y, m.z) - p)
        }
        guard let r = LoopICP.align(source: depth, target: cand.depth, initial: (cand.pose.inverse * pred).asDouble) else {
            rec.reason = "icp failed"; return nil
        }
        rec.inliers = r.inliers
        rec.inlierRatio = r.inlierRatio
        rec.residualMm = r.medianResidual * 1000
        let measured = cand.pose * r.transform.asFloat
        let delta = measured * pred.inverse
        rec.corrMm = moveAt(delta, c) * 1000
        rec.corrDeg = delta.rotationAngle * 180 / .pi
        if r.inliers < cfg.loopMinInliers { rec.reason = "few inliers"; return nil }
        if r.inlierRatio < Double(cfg.loopMinInlierRatio) { rec.reason = "inlier ratio"; return nil }
        if r.medianResidual > Double(cfg.loopMaxResidual) { rec.reason = "residual"; return nil }
        if r.conditioning <= 1e-3 { rec.reason = "degenerate"; return nil }
        if rec.corrMm > cfg.loopMaxT * 1000 || rec.corrDeg > cfg.loopMaxRDeg { rec.reason = "implausible"; return nil }
        if rec.corrMm < cfg.loopMinCorrection * 1000 && rec.corrDeg < 0.5 { rec.reason = "small"; return nil }
        var second = false
        for other in cands.dropFirst() where abs(other.order - cand.order) >= 3 {
            guard let r2 = LoopICP.align(source: depth, target: other.depth, initial: (other.pose.inverse * pred).asDouble),
                  r2.inliers >= cfg.loopMinInliers, r2.inlierRatio >= Double(cfg.loopMinInlierRatio),
                  r2.medianResidual <= Double(cfg.loopMaxResidual), r2.conditioning > 1e-3 else { continue }
            let dd = (other.pose * r2.transform.asFloat) * measured.inverse
            second = true
            if moveAt(dd, c) > cfg.loopAgreeT || dd.rotationAngle * 180 / .pi > cfg.loopAgreeRDeg {
                rec.reason = String(format: "disagrees with kf %d by %.0f mm %.2f deg", other.id, moveAt(dd, c) * 1000,
                                    dd.rotationAngle * 180 / .pi)
                return nil
            }
            break
        }
        if cfg.loopRequireTwoEdges && !second { rec.reason = "no second edge"; return nil }
        rec.reason = second ? "2 edges" : "1 edge"
        return measured
    }

    /// step(): applies a finished background measurement (map settled: no keyframe / prune / detail in flight).
    private func pollLoopResult() {
        guard loopJobBusy, let res = loopResult.get() else { return }
        loopResult.set(nil)
        loopJobBusy = false
        guard res.generation == loopGeneration else { return }
        let cfg = settings.get()
        var rec = res.rec
        let tApply = CACurrentMediaTime()
        func finish(_ reason: String) {
            rec.reason = reason
            rec.cpuMs = (tApply - res.t0) * 1000           // ingest to result (mostly background ICP)
            rec.photoMs += (CACurrentMediaTime() - tApply) * 1000
            loopLog.append(rec)
            if loopLog.count > 500 { loopLog.removeFirst() }
            let log = loopLog
            statsBox.update { s in
                s.loopTried = log.count
                s.loopAccepted = log.filter { $0.accepted }.count
                s.loopLastMs = rec.cpuMs
                if rec.accepted { s.loopLastMm = Double(rec.corrMm); s.loopLastDeg = Double(rec.corrDeg) }
            }
            print(String(format: "Afterfield LOOP kf %d -> kf %d %@ (%@) inl %d %.2f res %.1f mm corr %.1f mm %.2f deg ICP %.1f ms apply %.1f ms",
                         rec.id, rec.matchId, rec.accepted ? "ACC" : "rej", reason, rec.inliers, rec.inlierRatio,
                         rec.residualMm, rec.corrMm, rec.corrDeg, rec.cpuMs, rec.photoMs))
        }
        guard let measured = res.measured, cfg.loopClosure else { finish(rec.reason); return }
        guard let kf = keyframeById[res.kfId] else { finish("keyframe gone"); return }
        // the keyframe may have been moved since (track-before-map): correct it from where it is now
        let now = kf.pose.camToWorld
        let dk = measured * now.inverse
        if cfg.loopFreshCheck {
            // old part of the map only (keyframes up to 5 after the matched one), at the current vs the corrected pose
            let oldIds = Set(loopEntries.filter { $0.order <= res.matchOrder + 5 }.map { $0.id })
            waitForInflight()
            var params = map.copyParameters()
            for k in params.indices {
                let o = params[k].scaleOwner.w
                if !(o >= 0) || !oldIds.contains(Int(o + 0.5) >> Int(SP_LEVEL_BITS)) { params[k].posOpacity.w = -30 }
            }
            let oldMap = params.isEmpty ? nil : ctx.device.makeBuffer(bytes: params, length: params.count * MemoryLayout<GaussianParams>.stride,
                                                                       options: .storageModeShared)
            let saved = kf.alignment
            let s0 = photoScores([kf], cfg: cfg, params: oldMap)[0]
            kf.alignment = dk * saved
            let s1 = photoScores([kf], cfg: cfg, params: oldMap)[0]
            kf.alignment = saved
            rec.photo = String(format: "fresh %.4f->%.4f", s0, s1)
            if !(s1 < s0 * (1 - cfg.loopFreshMinGain)) { finish(rec.reason + ", view not better " + rec.photo); return }
        }
        // correct the closing keyframe and every keyframe ingested after it (their Gaussians move with them)
        var updates: [Int: simd_float4x4] = [:]
        for e in loopEntries where e.order >= res.order {
            updates[e.id] = dk
            if let k = e.kf { k.alignment = dk * k.alignment } else { e.camToWorld = dk * e.camToWorld }
        }
        if applyWorldCorrections(updates) {
            tsdf.reset()
            verifyViews.removeAll()
        }
        driftCorrection = dk * driftCorrection
        rec.accepted = true
        lastLoopOrder = res.order
        if cfg.loopCleanup {
            let drifted = loopEntries.filter { $0.order > res.matchOrder + 5 && $0.order < res.order }.map { $0.id }
            let oldIds = Set(loopEntries.filter { $0.order <= res.matchOrder + 5 }.map { $0.id })
            if let lo = drifted.min(), let hi = drifted.max() {
                loopCleanup = LoopCleanup(ownerMin: lo, ownerMax: hi, oldIds: oldIds, newFromOrder: res.order,
                                          center: measured.translation, prunesLeft: max(1, cfg.loopCleanupPrunes))
                pruneDue = true
            }
        }
        finish(rec.reason + ", new keyframes only " + rec.photo)
    }

    /// Replay experiment (loopMoveOld): synchronous closure that may also correct the old keyframes (§12).
    private func loopCloseSync(_ kf: Keyframe, input: KeyframeInput, cfg: SLAMSettings,
                               textures: (y: MTLTexture, c: MTLTexture, d: MTLTexture, f: MTLTexture)) {
        let t0 = CACurrentMediaTime()
        guard let depth = LoopDepth(depthMap: input.depthMap, confidence: input.confidenceMap,
                                    intrinsics: input.intrinsics, step: 2,
                                    minConfidence: UInt8(clamping: max(cfg.minConfidence, 1)),
                                    minDepth: cfg.minDepth, maxDepth: min(cfg.maxDepth, 4)) else { return }
        let order = loopOrder
        loopOrder += 1
        // predicted pose: ARKit with the drift correction the keyframe would inherit
        let pred = CameraPose(arkitTransform: driftCorrection * kf.arkitTransform).camToWorld
        defer {
            loopEntries.append(LoopEntry(id: kf.id, order: order, depth: depth, kf: kf,
                                         camToWorld: CameraPose(arkitTransform: driftCorrection * kf.arkitTransform).camToWorld))
            if loopEntries.count > 400 {
                let gone = loopEntries.remove(at: Int.random(in: 0..<(loopEntries.count - 50)))
                loopEdges = loopEdges.filter { $0.i != gone.id && $0.j != gone.id }
            }
        }
        // odometry edges: LiDAR ICP against the previous two keyframes (pose graph stiffness, ~2 x 5 ms CPU)
        let tOdo = CACurrentMediaTime()
        for prev in loopEntries.suffix(cfg.loopMoveOld && cfg.loopGraph ? 2 : 0) {
            guard let r = LoopICP.align(source: depth, target: prev.depth, initial: (prev.pose.inverse * pred).asDouble),
                  r.inlierRatio >= 0.5, r.medianResidual <= 0.02 else { continue }
            loopEdges.append(LoopPoseGraph.Edge(i: prev.id, j: kf.id, Z: r.transform, info: r.graphInformation))
        }
        loopOdometryMs += (CACurrentMediaTime() - tOdo) * 1000
        guard order - lastLoopOrder > cfg.loopCooldown else { return }
        // candidates: old keyframes near by centre distance and viewing angle, outside the recent window
        let c = pred.translation
        let fwd = SIMD3<Float>(pred.columns.2.x, pred.columns.2.y, pred.columns.2.z)
        var cands: [(e: LoopEntry, score: Float, d: Float, a: Float)] = []
        for e in loopEntries where order - e.order >= cfg.loopMinGap {
            let p = e.pose
            let d = simd_length(p.translation - c)
            guard d < cfg.loopMaxDist else { continue }
            let f = SIMD3<Float>(p.columns.2.x, p.columns.2.y, p.columns.2.z)
            let a = acos(min(max(simd_dot(f, fwd), -1), 1)) * 180 / .pi
            guard a < cfg.loopMaxAngleDeg else { continue }
            cands.append((e, d / cfg.loopMaxDist + a / cfg.loopMaxAngleDeg, d, a))
        }
        cands.sort { $0.score < $1.score }
        guard let cand = cands.first else { return }
        let target = cand.e.pose
        var rec = LoopRecord(id: kf.id, matchId: cand.e.id, distM: cand.d, angleDeg: cand.a)
        func finish(_ reason: String) {
            rec.reason = reason
            rec.cpuMs = (CACurrentMediaTime() - t0) * 1000
            loopLog.append(rec)
            if loopLog.count > 500 { loopLog.removeFirst() }
            let log = loopLog
            statsBox.update { s in
                s.loopTried = log.count
                s.loopAccepted = log.filter { $0.accepted }.count
                s.loopLastMs = rec.cpuMs
                if rec.accepted { s.loopLastMm = Double(rec.corrMm) }
            }
            print(String(format: "Afterfield LOOP kf %d -> kf %d %@ (%@) inl %d %.2f res %.1f mm corr %.1f mm %.2f deg CPU %.1f ms photo %.1f ms",
                         rec.id, rec.matchId, rec.accepted ? "ACC" : "rej", reason, rec.inliers, rec.inlierRatio,
                         rec.residualMm, rec.corrMm, rec.corrDeg, rec.cpuMs, rec.photoMs))
        }
        guard let r = LoopICP.align(source: depth, target: cand.e.depth, initial: (target.inverse * pred).asDouble) else {
            finish("icp failed"); return
        }
        rec.inliers = r.inliers
        rec.inlierRatio = r.inlierRatio
        rec.residualMm = r.medianResidual * 1000
        let measured = target * r.transform.asFloat
        let delta = measured * pred.inverse                  // world-side, map frame
        func moveAt(_ d: simd_float4x4, _ p: SIMD3<Float>) -> Float {
            let m = d * SIMD4<Float>(p, 1)
            return simd_length(SIMD3<Float>(m.x, m.y, m.z) - p)
        }
        rec.corrMm = moveAt(delta, c) * 1000
        rec.corrDeg = delta.rotationAngle * 180 / .pi
        guard r.inliers >= cfg.loopMinInliers else { finish("few inliers"); return }
        guard r.inlierRatio >= Double(cfg.loopMinInlierRatio) else { finish("inlier ratio"); return }
        guard r.medianResidual <= Double(cfg.loopMaxResidual) else { finish("residual"); return }
        guard r.conditioning > 1e-3 else { finish("degenerate"); return }
        guard rec.corrMm <= cfg.loopMaxT * 1000, rec.corrDeg <= cfg.loopMaxRDeg else { finish("implausible"); return }
        guard rec.corrMm >= cfg.loopMinCorrection * 1000 || rec.corrDeg >= 0.5 else { finish("small"); return }
        // second guard: an independent loop edge to another old keyframe must agree (1 cm-scale, 1 deg)
        var loopEdgeList = [(cand.e, r)]
        var secondChecked = false
        for other in cands.dropFirst() where abs(other.e.order - cand.e.order) >= 3 {
            guard let r2 = LoopICP.align(source: depth, target: other.e.depth, initial: (other.e.pose.inverse * pred).asDouble),
                  r2.inliers >= cfg.loopMinInliers, r2.inlierRatio >= Double(cfg.loopMinInlierRatio),
                  r2.medianResidual <= Double(cfg.loopMaxResidual), r2.conditioning > 1e-3 else { continue }
            let m2 = other.e.pose * r2.transform.asFloat
            let dd = m2 * measured.inverse
            secondChecked = true
            if moveAt(dd, c) > cfg.loopAgreeT || dd.rotationAngle * 180 / .pi > cfg.loopAgreeRDeg {
                finish(String(format: "disagrees with kf %d by %.0f mm %.2f deg", other.e.id, moveAt(dd, c) * 1000,
                              dd.rotationAngle * 180 / .pi))
                return
            }
            loopEdgeList.append((other.e, r2))
            break
        }
        if cfg.loopRequireTwoEdges && !secondChecked { finish("no second edge"); return }
        // fresh-view photometric gate: the new keyframe is not trained into the map yet, so it is an unbiased test.
        // Its image against the map rendered at the predicted pose and at the loop-corrected pose; keep the closure
        // only if the corrected pose explains the image better (a false closure moves it away from the map).
        if cfg.loopFreshCheck {
            let tF = CACurrentMediaTime()
            waitForInflight()
            _ = timedRun { enc in
                var ip = IngestParams()
                ip.outSize = SIMD2<UInt32>(UInt32(kf.color.width), UInt32(kf.color.height))
                ip.depthSize = SIMD2<UInt32>(UInt32(textures.d.width), UInt32(textures.d.height))
                ip.minConfidence = cfg.minConfidence
                ip.minDepth = cfg.minDepth
                ip.maxDepth = cfg.maxDepth
                enc.setTexture(textures.y, index: 0)
                enc.setTexture(textures.c, index: 1)
                enc.setTexture(textures.d, index: 2)
                enc.setTexture(textures.f, index: 3)
                enc.setTexture(kf.color, index: 4)
                enc.setTexture(kf.depth, index: 5)
                enc.setBytes(&ip, length: MemoryLayout<IngestParams>.stride, index: 0)
                enc.dispatch2D(ingestPSO, width: kf.color.width, height: kf.color.height)
            }
            // only the old part of the map (Gaussians of keyframes up to a few after the old one): the recent, drifted
            // layer would otherwise vote for the predicted pose (the frame-to-model bias of track-before-map)
            let oldIds = Set(loopEntries.filter { $0.order <= cand.e.order + 5 }.map { $0.id })
            var params = map.copyParameters()
            for k in params.indices {
                let o = params[k].scaleOwner.w
                if !(o >= 0) || !oldIds.contains(Int(o + 0.5) >> Int(SP_LEVEL_BITS)) { params[k].posOpacity.w = -30 }
            }
            let oldMap = params.isEmpty ? nil : ctx.device.makeBuffer(bytes: params, length: params.count * MemoryLayout<GaussianParams>.stride,
                                                                       options: .storageModeShared)
            let saved = kf.alignment
            kf.alignment = driftCorrection
            let s0 = photoScores([kf], cfg: cfg, params: oldMap)[0]
            kf.alignment = delta * driftCorrection
            let s1 = photoScores([kf], cfg: cfg, params: oldMap)[0]
            kf.alignment = saved
            rec.photo = String(format: "fresh %.4f->%.4f ", s0, s1)
            rec.photoMs += (CACurrentMediaTime() - tF) * 1000
            if !(s1 < s0 * (1 - cfg.loopFreshMinGain)) { finish("fresh view not better " + rec.photo); return }
        }
        guard cfg.loopMoveOld else {
            // default: correct the new keyframes only (the drift correction jumps); the old map stays where it is
            rec.accepted = true
            lastLoopOrder = order
            driftCorrection = delta * driftCorrection
            finish("new keyframes only " + rec.photo)
            return
        }

        // pose graph over the chain old keyframe .. current: ICP odometry edges (information-weighted), a weak
        // odometry prior between consecutive keyframes (their current relative pose: degenerate ICP directions),
        // and the loop edge(s). The fixed node is the old keyframe.
        let tGraph = CACurrentMediaTime()
        let chain = loopEntries.filter { $0.order >= cand.e.order }.sorted { $0.order < $1.order }
        var index: [Int: Int] = [:]
        var nodes: [simd_double4x4] = []
        for e in chain { index[e.id] = nodes.count; nodes.append(e.pose.asDouble) }
        index[kf.id] = nodes.count
        nodes.append(pred.asDouble)
        var edges: [LoopPoseGraph.Edge] = []
        for e in loopEdges { if let i = index[e.i], let j = index[e.j] { edges.append(.init(i: i, j: j, Z: e.Z, info: e.info)) } }
        let sr = Double(cfg.loopPriorRDeg) * .pi / 180, st = Double(cfg.loopPriorT)
        var prior = [Double](repeating: 0, count: 36)
        for k in 0..<3 { prior[k * 7] = 1 / (sr * sr); prior[(k + 3) * 7] = 1 / (st * st) }
        for k in 1..<nodes.count {
            edges.append(.init(i: k - 1, j: k, Z: nodes[k - 1].inverse * nodes[k], info: prior))
        }
        for (e, lr) in loopEdgeList {
            guard let i = index[e.id] else { continue }
            edges.append(.init(i: i, j: nodes.count - 1, Z: lr.transform, info: lr.graphInformation.map { $0 * 4 }))
        }
        let solved = cfg.loopGraph ? LoopPoseGraph.solve(nodes: nodes, edges: edges) : nodes
        if ProcessInfo.processInfo.environment["AFTERFIELD_LOOP_DUMP"] != nil {
            for e in edges {
                let r0 = LoopPoseGraph.residual(nodes[e.i], nodes[e.j], e.Z), r1 = LoopPoseGraph.residual(solved[e.i], solved[e.j], e.Z)
                let deg = { (r: [Double]) in sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) * 180 / .pi }
                let mm = { (r: [Double]) in sqrt(r[3] * r[3] + r[4] * r[4] + r[5] * r[5]) * 1000 }
                print(String(format: "  edge %2d-%2d info %.1e  before %.2f deg %.1f mm  after %.2f deg %.1f mm", e.i, e.j, e.info[0],
                             deg(r0), mm(r0), deg(r1), mm(r1)))
            }
        }
        rec.graphMs = (CACurrentMediaTime() - tGraph) * 1000
        // corrections (world-side) per keyframe of the chain and for the current one
        var graphCorr: [Int: simd_float4x4] = [:]
        for e in chain { graphCorr[e.id] = (solved[index[e.id]!] * nodes[index[e.id]!].inverse).asFloat }
        var deltaCur = cfg.loopGraph ? (solved[nodes.count - 1] * nodes[nodes.count - 1].inverse).asFloat : delta
        // where the graph bent the chain most (the drift burst): fallback = rigid correction after that point
        var burst = chain.count - 1, burstSize: Float = -1
        for k in 0..<(nodes.count - 1) {
            let before = nodes[k].inverse * nodes[k + 1], after = solved[k].inverse * solved[k + 1]
            let d = (before.inverse * after).asFloat
            let size = d.rotationAngle * 180 / .pi + simd_length(d.translation) / 0.01
            if size > burstSize { burstSize = size; burst = k }
        }
        if !cfg.loopGraph { burst = chain.count - 1 }

        // apply a candidate correction (alignments + Gaussians); returns an undo
        func apply(_ corr: [Int: simd_float4x4]) -> () -> Void {
            var old: [Int: (simd_float4x4, simd_float4x4)] = [:]
            var moves: [Int: simd_float4x4] = [:]
            for e in chain {
                guard let dk = corr[e.id], simd_length(dk.translation) > 1e-6 || dk.rotationAngle > 1e-6 else { continue }
                old[e.id] = (e.kf?.alignment ?? matrix_identity_float4x4, e.camToWorld)
                if let k = e.kf { k.alignment = dk * k.alignment } else { e.camToWorld = dk * e.camToWorld }
                moves[e.id] = dk
            }
            _ = applyWorldCorrections(moves)
            return { [self] in
                for e in chain {
                    guard let o = old[e.id] else { continue }
                    if let k = e.kf { k.alignment = o.0 } else { e.camToWorld = o.1 }
                }
                _ = applyWorldCorrections(moves.mapValues { $0.inverse })
            }
        }
        // photometric verification on the keyframes the correction moves most, the old keyframe and the latest ones
        let tPhoto = CACurrentMediaTime()
        func verifyViews(_ corr: [Int: simd_float4x4]) -> [Keyframe] {
            var picked: [Keyframe] = []
            let moved = chain.filter { e in
                guard e.kf != nil, let d = corr[e.id] else { return false }
                return moveAt(d, e.pose.translation) > 0.003 || d.rotationAngle > 0.0035
            }
            let step = max(1, moved.count / 12)
            for (k, e) in moved.enumerated() where k % step == 0 { if let x = e.kf { picked.append(x) } }
            for e in [chain.first] + chain.suffix(3).map({ Optional($0) }) { if let x = e?.kf, !picked.contains(where: { $0 === x }) { picked.append(x) } }
            return picked
        }
        func tryCorrection(_ corr: [Int: simd_float4x4], _ tag: String) -> Bool {
            let views = verifyViews(corr)
            guard cfg.loopPhotoCheck, !views.isEmpty else { _ = apply(corr); rec.photo = tag + " unchecked"; return true }
            waitForInflight()
            let before = photoScores(views, cfg: cfg)
            let undo = apply(corr)
            waitForInflight()
            let after = photoScores(views, cfg: cfg)
            let b = before.reduce(0, +), a = after.reduce(0, +)
            rec.photo += String(format: "%@ %.4f->%.4f (%d views) ", tag, b / Float(views.count), a / Float(views.count), views.count)
            if a <= b * (1 + cfg.loopPhotoTolerance) { return true }
            undo()
            waitForInflight()
            return false
        }
        var mode = "new keyframes only"
        if tryCorrection(graphCorr, "graph") {
            mode = cfg.loopGraph ? "graph" : "rigid"
        } else {
            // fallback: the correction of the current keyframe, rigidly, for the keyframes after the drift burst
            var stepCorr: [Int: simd_float4x4] = [:]
            for (k, e) in chain.enumerated() where k > burst { stepCorr[e.id] = deltaCur }
            if !stepCorr.isEmpty && tryCorrection(stepCorr, "after-burst") {
                mode = "after burst at kf \(chain[min(burst, chain.count - 1)].id)"
            } else if cfg.loopGraph {
                deltaCur = delta                    // the measured loop correction, for new keyframes only
            }
        }
        rec.photoMs += (CACurrentMediaTime() - tPhoto) * 1000
        rec.accepted = true
        lastLoopOrder = order
        let large = mode != "new keyframes only" && (simd_length(deltaCur.translation) > 0.02 || deltaCur.rotationAngle > 0.0175)
        if large {
            tsdf.reset()
            self.verifyViews.removeAll()
        }
        driftCorrection = deltaCur * driftCorrection
        finish(mode + String(format: " (graph %.1f ms, %d edges%@) ", rec.graphMs, edges.count,
                             loopEdgeList.count > 1 ? ", 2 loop edges" : "") + rec.photo)
    }

    /// v9.2: per keyframe, the trimmed mean tile L1 of the map rendered from its pose against its image (the 15 %
    /// worst tiles dropped: screens, specular highlights, moving things). Blocking; nothing may be in flight.
    private func photoScores(_ kfs: [Keyframe], cfg: SLAMSettings, params: MTLBuffer? = nil) -> [Float] {
        var out: [Float] = []
        for k in kfs {
            let ok = timedRun { enc in
                applyCullSettings(cfg, to: raster)
                var cam = raster.makeCamera(pose: k.pose, intrinsics: k.intrinsics, numGaussians: map.count)
                cam.useTex = (cfg.useSurfelTex && params == nil) ? 1 : 0
                raster.encodeForward(enc, camera: cam, gaussians: params ?? map.currentParams,
                                     texParams: params == nil ? map.currentTex : nil)
                raster.encodeLoss(enc, keyframe: k, slot: 0, colorWeight: 1, depthWeight: 0)
            } != nil
            guard ok else { out.append(0); continue }
            let e = raster.tileErrors(slot: 0).sorted()
            let keep = e.prefix(max(1, e.count * 85 / 100))
            out.append(keep.reduce(0, +) / Float(keep.count))
        }
        return out
    }

    /// Moves each owner keyframe's Gaussians by a world-side rigid correction (apply_corrections).
    @discardableResult
    private func applyWorldCorrections(_ updates: [Int: simd_float4x4]) -> Bool {
        guard maxKeyframeId >= 0, map.count > 0 else { return false }
        let slots = maxKeyframeId + 1
        var corrections = [KFCorrection](repeating: KFCorrection(), count: slots)
        var active = 0
        var large = false
        for (id, delta) in updates where id >= 0 && id < slots {
            if simd_length(delta.translation) < 1e-5 && delta.rotationAngle < 1e-5 { continue }
            if simd_length(delta.translation) > 0.02 || delta.rotationAngle > 0.0175 { large = true }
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
        guard active > 0,
              let buf = ctx.device.makeBuffer(bytes: corrections, length: corrections.count * MemoryLayout<KFCorrection>.stride,
                                              options: .storageModeShared),
              let cb = makeChainedCB("loop corrections"), let enc = cb.makeComputeCommandEncoder() else { return false }
        enc.setBuffer(map.currentParams, offset: 0, index: 0)
        enc.setBuffer(buf, offset: 0, index: 1)
        enc.setValue(UInt32(n), index: 2)
        enc.setValue(UInt32(slots), index: 3)
        enc.dispatch1D(correctionPSO, count: n)
        enc.endEncoding()
        let movedMap = map
        cb.addCompletedHandler { _ in movedMap.noteGeometryMoved() }
        commitChained(cb)
        return large            // the caller resets the TSDF / seed-check ring once it keeps the correction
    }

    /// v9.2: with loop closure on, the live view's drift correction follows driftCorrection over loopDisplayBlend s.
    private func easeDisplayDrift() {
        let cfg = settings.get()
        let now = CACurrentMediaTime()
        guard cfg.loopClosure else {
            if smoothDisplayDrift { smoothDisplayDrift = false; driftForDisplay.set(driftCorrection) }
            return
        }
        if !smoothDisplayDrift {
            smoothDisplayDrift = true
            displayDrift = driftCorrection
            displayDriftTime = now
        }
        if let last = keyframes.last { displayPivot = last.pose.camToWorld.translation }
        let dt = Float(max(0, now - displayDriftTime))
        displayDriftTime = now
        let tau = max(cfg.loopDisplayBlend, 0.01) / 3      // ~95 % after loopDisplayBlend
        displayDrift = MapTrainer.blendCorrection(displayDrift, driftCorrection, alpha: 1 - exp(-dt / tau), pivot: displayPivot)
        driftForDisplay.set(displayDrift)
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
        tsdfSnappedTotal = 0
        anchorKeyframeId = -1
        driftCorrection = matrix_identity_float4x4
        alignLog = []
        loopEntries = []
        loopEdges = []
        loopGeneration += 1          // a job still running is dropped when it lands
        loopCleanup = nil
        loopResult.set(nil)
        loopJobBusy = false
        loopOdometryMs = 0
        loopLog = []
        loopOrder = 0
        lastLoopOrder = -1_000_000
        displayDrift = matrix_identity_float4x4
        driftForDisplay.set(matrix_identity_float4x4)
        detailAddedTotal = 0
        detailRejectedTotal = 0
        detailDeferredTotal = 0
        hrCropsTotal = 0
        map.setCount(0)
        recorder.reset()
        let cfg = settings.get()
        if cfg.trainWidth != raster.width || cfg.trainHeight != raster.height {
            raster = TrainingRasterizer(ctx: ctx, width: cfg.trainWidth, height: cfg.trainHeight,
                                        capacity: map.capacity, maxInstances: cfg.effectiveMaxTrainInstances,
                                        texCapacity: 0)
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
        for k in keyframes where k.refine.get().correction != matrix_identity_float4x4 ||
                                 k.alignment != matrix_identity_float4x4 {
            transforms[k.id] = k.pose.camToWorld * kFlipYZ
        }
        recorder.export(transforms: transforms, rawTransforms: kfTransforms, gaussians: map.copyParameters(),
                        completion: completion)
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
        r.rowSkip = cfg.rasterRowSkip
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
