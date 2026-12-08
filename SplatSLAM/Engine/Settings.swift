import Foundation
import Metal
import simd
import CoreVideo

/// Tunables. Values marked (reset) take effect on the next map reset.
struct SLAMSettings {
    // training rasterizer (reset)
    var trainWidth = 384
    var trainHeight = 288
    var capacity = 1_000_000                    // set per device in deviceDefaults (3M on 12 GB iPhones)
    var maxTrainInstances = 2_000_000           // at 384x288; scaled with the pixel count (effectiveMaxTrainInstances)
    var maxKeyframes = 400                      // also capped by a memory budget (effectiveMaxKeyframes)

    // keyframe selection
    var kfMinTranslation: Float = 0.08          // m
    var kfMinRotation: Float = 8 * .pi / 180    // rad
    var kfMinInterval: Double = 0.25            // s
    var kfMaxAngularSpeed: Float = 1.5          // rad/s, skip blurry frames
    var kfMaxLinearSpeed: Float = 1.2           // m/s
    // v5 blur gate: predicted motion blur of a frame = exposure time x image speed (ARKit pose rate x focal
    // length at the HR resolution, plus translation / scene depth). A due keyframe waits for a frame below
    // kfMaxBlurPx; the limit rises by kfBlurRelaxPerSecond while it waits, so keyframes still come.
    var kfBlurGate = true
    var kfMaxBlurPx: Float = 1.5                // HR pixels (960x720)
    var kfBlurRelaxPerSecond: Float = 4         // px per second of waiting
    var maxExposureMs: Float = 10               // AE/AWB lock: shorter shutter (ISO raised to keep brightness)

    // LiDAR
    var useSmoothedDepth = true
    var minConfidence: UInt32 = 1               // ARConfidenceLevel.medium
    var minDepth: Float = 0.15
    var maxDepth: Float = 4.5

    // densification (v3): seeded at training resolution; multi-level voxel hash with at most one
    // Gaussian per voxel; voxel size follows the pixel footprint and the local texture
    var densifyStride: UInt32 = 1               // in training pixels
    var densifyAlpha: Float = 0.5
    var densifyDepthRel: Float = 0.08
    var densifyDepthAbs: Float = 0.05
    var densifyColorErr: Float = 0.2            // 0.12 -> 0.2 (v3.1): same PSNR on a real scan, 30% fewer Gaussians
    // floaters (v3.2)
    var densifyInfront = true                   // also seed the LiDAR surface where the map floats in front of it
    var densifyFallbackEdge: Float = 0.05       // > 0: low-confidence seeds need a flat 3x3 LiDAR neighbourhood
                                                // (v5: 0.05; with the flying-pixel filter: floaters -35 %)
    var mixedFilterRadius: UInt32 = 2           // v5 flying-pixel filter radius in LiDAR pixels (0 = off)
    var carveFloaters = true                    // LiDAR free-space test on 16 keyframes at every prune
    var carveViews = 16
    var carveMarginAbs: Float = 0.03            // m
    var carveMarginRel: Float = 0.03
    var carveMinViolations = 2
    var carveSupportRatio: Float = 2
    var densifyScaleFactor: Float = 0.75        // v7.0 2DGS: smoother overlap between planar surfels
    var normalFlatten: Float = 0.25
    // v7.0: 2DGS surfels with 4x4 local textures (16 texels per surfel -> ~2 mm texel pitch at 8 mm voxel)
    var initOpacity: Float = 0.4
    var voxelMin: Float = 0.008                 // m, finest surfel voxel (levels up to 32x coarser)
    var footprintFactor: Float = 1.5            // natural voxel = factor x training-pixel footprint
    var textureLow: Float = 0.03                // colour gradient below: flat (coarser voxels)
    var textureHigh: Float = 0.08               // colour gradient above: textured (finest voxels)
    var planarThreshold: Float = 0.985          // cos of max normal deviation for "planar"
    var largePlanarGaussians = true
    var densifyFallbackConfidence = 0           // unobserved pixels may use LiDAR samples down to this
                                                // confidence (-1: off); dark / glossy surfaces, edges
    var farFillDepth: Float = 0               // m; unobserved pixels without LiDAR depth (windows, far
                                                // walls) get a camera-facing disk this far away (0: off)

    // v4.0 multi-view seed check: a new seed that one of the last 4 keyframes' LiDAR saw through (it lies in
    // front of everything that view measured there, more views against than for it) is not created
    var seedVerify = true
    var seedVerifyFallback = true               // also check low-confidence fallback seeds
    var seedVerifyTolAbs: Float = 0.015         // m
    var seedVerifyTolRel: Float = 0.01          // x depth
    var seedVerifyBaseline: Float = 0.01        // m: a keyframe joins the check ring this far from the newest member
    var seedVerifyMaxReject: Float = 0.3        // a keyframe that loses more of its checked seeds than this is
                                                // inconsistent with the stored views (pose jump): ring is flushed

    // v4.0 TSDF carving (geometry consensus; 3DGS keeps the appearance): keyframe LiDAR fused into a voxel-
    // hashed TSDF; at every prune, Gaussians whose centre lies in free space observed >= tsdfCarveWeight
    // times (tsdf > tsdfCarveThreshold x mu in front of the fused surface) are removed. Seeding and depth
    // targets use the selected ARKit depth source. (reset: tsdfMaxBlocks)
    var tsdfCarve = true
    var tsdfVoxel: Float = 0.02                 // m
    var tsdfTruncation: Float = 0.06            // m (mu)
    var tsdfMaxWeight: Float = 64
    var tsdfMediumWeight: Float = 0.5           // observation weight of medium-confidence LiDAR (high = 1)
    var tsdfLowWeight: Float = 0.25
    var tsdfEdgeJump: Float = 0.05              // m: depth edges (and flying pixels) are not integrated
    var tsdfCarveThreshold: Float = 0.8
    var tsdfCarveWeight: Float = 3
    var tsdfMaxBlocks = 65_536                  // 2 KB each (128 MB); set per device in deviceDefaults

    // occlusion culling in training (drop tile instances behind the keyframe's LiDAR surface)
    var cullOccluded = true
    var cullMinValid: Float = 0.9
    var cullRelMargin: Float = 0.1
    var cullAbsMargin: Float = 0.05

    // optimisation
    var colorWeight: Float = 1.0
    var depthWeight: Float = 0.3
    var noDepthColorWeight: Float = 0           // colour loss where LiDAR has no depth and the map is empty
    var randomBackground = true                 // loss composites the render over a random colour per
                                                // iteration, so transparency cannot fake dark colours
    var sparseTraining = true                   // train only tiles whose error is still high (+ explore)
    var sparseTileError: Float = 0.04           // mean L1 above which a tile stays active
    var sparseExplore: Float = 0.1              // share of the other tiles trained anyway
    var sparseFullEvery = 8                     // every n-th iteration trains the whole image
    var lrPos: Float = 1.5e-4
    var lrScale: Float = 2e-3
    var lrRot: Float = 1e-3
    var lrOpacity: Float = 3e-2
    var lrColor: Float = 3e-3
    // v5 detail at display resolution (simulator, user scan, 7-view static area: training-view PSNR at 960x720
    // 28.1 -> 29.6 dB, SSIM 0.889 -> 0.916, high-frequency detail kept 0.24 -> 0.46; one view alone 30.8 -> 40.8)
    // HR crops: keyframes keep a 960x720 copy (luma + half-res chroma, 1 MB); hrShare of the iterations train a
    // trainWidth x trainHeight window of it, placed where its HR error is high -- same cost per iteration
    var hrTraining = true
    var hrWidth = 960                           // HR copy (height follows the aspect); 2.5x the training width
    var hrShare: Float = 0.5
    var hrMaxKeyframes = 240                    // newest keyframes keeping the HR copy (~1 MB each)
    var hrDepthWeight: Float = 0.1              // depth-loss weight on crop iterations: the 256x192 LiDAR is a blocky
                                                // nearest upsample at 960x720 (full-frame iterations keep depthWeight)
    // detail seeds (v5.1): OFF by default in v7.0 because 2DGS + 4x4 per-surfel textures represent fine
    // high-frequency detail directly on smooth planar surfels without spawning floating 1 px micro-balls.
    var detailSeeds = false
    var detailMax: UInt32 = 400                 // per pass
    var detailEvery = 4
    var detailErr: Float = 0.08                 // mean |photo - render| (0..1)
    var detailTex: Float = 0.03                 // HR photo gradient (texture, not exposure)
    var detailVoxel: Float = 0.0015             // m: one detail seed per voxel
    var detailScale: Float = 0.8                // sigma = this x HR pixel footprint
    var detailOpacity: Float = 0.5
    var detailDepthTol: Float = 0.02            // m (+2 %)
    // v5.1 against "floating grain" (tiny Gaussians that only fit one view sparkle and drift when the view moves):
    // a detail seed must show the same colour in other keyframes' HR photos (3x3 range +- tol), and detail Gaussians
    // stay on their surface (tangent-plane position updates, thin normal axis). Simulator: detail grain -20 %,
    // floaters back to v4.0, held-out +0.1 dB; half of the detail seeds (the view-specific ones) are not added.
    var detailVerifyViews = 3                   // 0 = off
    var detailVerifyTol: Float = 0.04
    var detailVerifyNeed: UInt32 = 1
    var detailPlanar = true
    // v7.0: 2DGS ray-plane intersection + per-surfel 4x4 local residual texture (GStex)
    var useSurfelTex = true                     // sample & optimise 4x4 local RGB texture on each 2DGS surfel
    var lrTex: Float = 0.015                    // Adam learning rate for residual texels
    var texDecay: Float = 1e-4                  // gentle decay keeping unseen border texels smooth
    var texClamp: Float = 0.75                  // max |residual| per texel channel
    var distWeight: Float = 0.15                // true ray-plane 2DGS L2 depth distortion weight (0 = off; 0 on flat planes)
    var normDepthLoss = true                    // coverage-weighted normalised depth loss |D - alpha * D*|
    // keyframe pose refinement: every keyframe's pose (except the first) gets a camera-side 6-DoF correction
    // from the photometric + depth loss (ARKit poses are good to ~1 px at 384, not at 960); +0.8 dB held-out
    var poseRefine = true
    var poseLrT: Float = 2e-4                   // m per Adam step (2e-4: held-out +0.5 dB over 1e-4)
    var poseLrR: Float = 2e-4                   // rad per Adam step
    var poseWarmup = 10                         // keyframe iterations before its pose may move
    // exposure compensation (PGSR / MonoGS style): photo ~ exp(a) * render + b per keyframe and channel
    // (first keyframe fixed). Off by default: with AE/AWB locked it changed nothing in the simulator.
    var exposureComp = false
    var maxItersPerSecond: Double = 150         // sparse iterations are ~4x cheaper; the GPU budget limits first
    var gpuBudget: Double = 0.5                 // share of remaining GPU time for online training after display/capture
    var liveMaxInflight = 2                     // v8.1: trainer command buffers queued while scanning (1 = v8.0 behaviour)
    var refineWhenPaused = false                 // keep optimising all keyframes after "暂停"
    var gpuBudgetPaused: Double = 0.9
    var pruneInterval = 200
    var pruneMinOpacity: Float = 0.01
    var pruneMaxScale: Float = 0.6

    // dataset for offline refinement (msplat / msplat-ios, gsplat, nerfstudio via COLMAP text)
    var recordDataset = false
    var datasetScale: Float = 0.5               // JPEG size relative to the camera image (1920x1440)

    // display
    var displayScale: Float = 0.6                // v5: ~ the HR training resolution on screen (0.5 blurred it)
    var blend: Float = 0.6
    var depthRangeMin: Float = 0.2
    var depthRangeMax: Float = 4.0
    var displaySortReuse = true                  // v8.1: redraw the last back-to-front order while the view barely moves
    var displayChunkCull = true                  // v8.1: frustum-cull 256-Gaussian chunks before projecting them
    var lockExposure = true

    static func deviceDefaults() -> SLAMSettings {
        var s = SLAMSettings()
        let ram = ProcessInfo.processInfo.physicalMemory
        // v7.0: ~1.9 KB per 2DGS surfel incl. double-buffered 4x4 textures & Adam (each surfel = 16 RGB texels)
        if ram < 7_000_000_000 {          // 6 GB devices (iPhone 12/13 Pro)
            s.capacity = 200_000
            s.maxTrainInstances = 1_000_000
            s.maxKeyframes = 250
            s.tsdfMaxBlocks = 16_384
        } else if ram < 11_000_000_000 {  // 8 GB (iPhone 15/16 Pro)
            s.capacity = 400_000
            s.maxTrainInstances = 2_000_000
            s.tsdfMaxBlocks = 32_768
        } else {                          // 12 GB (iPhone 17 Pro): 750k surfels = 12M local texels (~2 GB total)
            s.capacity = 750_000
            s.hrMaxKeyframes = 100
            s.maxTrainInstances = 2_500_000
        }
        return s
    }

    /// Tile-instance buffers (60 B each) for the chosen training resolution: instances grow with the pixel count.
    var effectiveMaxTrainInstances: Int {
        let scale = Double(trainWidth * trainHeight) / Double(384 * 288)
        return min(9_000_000, max(maxTrainInstances, Int(Double(maxTrainInstances) * scale)))
    }

    /// Keyframes keep colour (rgba8) + depth (r16F) at training resolution: at most ~600 MB of them.
    var effectiveMaxKeyframes: Int {
        let bytes = max(1, trainWidth * trainHeight * 6)
        return max(60, min(maxKeyframes, 600_000_000 / bytes))
    }

    /// v5 HR copy size (even, same aspect as the training resolution)
    var hrSize: (Int, Int) {
        let w = max(trainWidth, hrWidth / 2 * 2)
        let h = max(trainHeight, (w * trainHeight / max(1, trainWidth)) / 2 * 2)
        return (w, h)
    }

    var adamParams: AdamParams {
        var a = AdamParams()
        a.lrPos = lrPos
        a.lrScale = lrScale
        a.lrRot = lrRot
        a.lrOpacity = lrOpacity
        a.lrColor = lrColor
        a.beta1 = 0.9
        a.beta2 = 0.999
        a.eps = 1e-15
        a.minLogScale = log(0.0005)
        a.maxLogScale = log(1.0)
        a.posePartials = 0
        a.detailFlatten = detailPlanar ? max(0.05, normalFlatten) : 0
        a.lrTex = useSurfelTex ? lrTex : 0
        a.texDecay = texDecay
        a.texClamp = texClamp
        return a
    }
}

/// A keyframe kept for training: colour + depth at training resolution and its pose.
/// v8.1: keyframe textures (training colour/depth, HR luma/chroma) are recycled when a keyframe is evicted or
/// leaves the HR ring, instead of a fresh allocation per keyframe; new ones come from an MTLHeap sized for the
/// HR ring (the copies that churn on every keyframe once it is full), then from the device. A recycled texture
/// may still be read by a queued training command buffer: the trainer's GPU timeline runs the next writer
/// (a keyframe ingest) only after it. Trainer thread only.
final class KeyframeTexturePool {
    private struct Key: Hashable {
        let format: UInt
        let width: Int
        let height: Int
    }
    struct Stats {
        var heap = 0, device = 0, reused = 0
    }
    private let device: MTLDevice
    private let heap: MTLHeap?
    private var free: [Key: [MTLTexture]] = [:]
    private let maxFreePerKey = 8
    private(set) var stats = Stats()

    init(device: MTLDevice, cfg: SLAMSettings) {
        self.device = device
        var bytes = 0
        if cfg.hrTraining {
            let (hw, hh) = cfg.hrSize
            let pair = KeyframeTexturePool.heapBytes(device, .r8Unorm, hw, hh) +
                       KeyframeTexturePool.heapBytes(device, .rg8Unorm, hw / 2, hh / 2)
            // the ring plus slack, capped at 64 copies (~64 MB) so a large hrMaxKeyframes does not pin memory upfront
            bytes += pair * min(64, max(1, cfg.hrMaxKeyframes) + 2)
        }
        if bytes > 0 {
            let hd = MTLHeapDescriptor()
            hd.storageMode = .private
            hd.hazardTrackingMode = .tracked
            hd.size = bytes
            heap = device.makeHeap(descriptor: hd)
            heap?.label = "keyframes.heap"
        } else {
            heap = nil
        }
    }

    private static func descriptor(_ format: MTLPixelFormat, _ w: Int, _ h: Int) -> MTLTextureDescriptor {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        return d
    }

    private static func heapBytes(_ device: MTLDevice, _ format: MTLPixelFormat, _ w: Int, _ h: Int) -> Int {
        let sa = device.heapTextureSizeAndAlign(descriptor: descriptor(format, w, h))
        let align = max(1, sa.align)
        return (sa.size + align - 1) / align * align
    }

    func make(_ format: MTLPixelFormat, width: Int, height: Int, label: String) -> MTLTexture {
        let key = Key(format: format.rawValue, width: width, height: height)
        if let t = free[key]?.popLast() {
            t.label = label
            stats.reused += 1
            return t
        }
        let d = KeyframeTexturePool.descriptor(format, width, height)
        if let t = heap?.makeTexture(descriptor: d) {
            t.label = label
            stats.heap += 1
            return t
        }
        guard let t = device.makeTexture(descriptor: d) else { fatalError("Could not allocate texture \(label)") }
        t.label = label
        stats.device += 1
        return t
    }

    func recycle(_ texture: MTLTexture?) {
        guard let t = texture else { return }
        let key = Key(format: t.pixelFormat.rawValue, width: t.width, height: t.height)
        var list = free[key, default: []]
        guard list.count < maxFreePerKey else { return }        // released: its memory (or heap range) is freed
        list.append(t)
        free[key] = list
    }

    /// All textures of an evicted keyframe. The caller drops the keyframe right after.
    func recycle(_ kf: Keyframe) {
        recycle(kf.color)
        recycle(kf.depth)
        recycle(kf.hrY)
        recycle(kf.hrC)
        kf.hrY = nil
        kf.hrC = nil
    }
}

final class Keyframe {
    let id: Int
    let color: MTLTexture       // rgba8Unorm, training resolution
    let depth: MTLTexture       // r16Float, training resolution, 0 = invalid
    var arkitTransform: simd_float4x4
    let intrinsics: Intrinsics  // training resolution
    let timestamp: TimeInterval
    var iterations = 0
    /// mean L1 per 16x16 tile from this keyframe's latest training render (-1: unknown)
    let tileErr = Locked<[Float]>([])

    // v5 HR copy (luma r8 + chroma rg8 at half its size), nil once the keyframe left the HR ring
    var hrY: MTLTexture?
    var hrC: MTLTexture?
    var hrIntrinsics: Intrinsics?
    /// mean L1 per 32x32 HR cell from the latest crops (-1: unknown -> visited first)
    let hrErr = Locked<[Float]>([])
    var hrCrops = 0
    /// v5 pose refinement + exposure (written by command-buffer completion handlers)
    let refine = Locked(KeyframeRefine())

    init(id: Int, color: MTLTexture, depth: MTLTexture, arkitTransform: simd_float4x4,
         intrinsics: Intrinsics, timestamp: TimeInterval) {
        self.id = id
        self.color = color
        self.depth = depth
        self.arkitTransform = arkitTransform
        self.intrinsics = intrinsics
        self.timestamp = timestamp
    }

    /// ARKit pose (after loop-closure anchor updates)
    var arkitPose: CameraPose { CameraPose(arkitTransform: arkitTransform) }
    /// training pose: the ARKit pose with this keyframe's refined camera-side correction (v5)
    var pose: CameraPose {
        let c = refine.get().correction
        if c == matrix_identity_float4x4 { return arkitPose }
        return CameraPose(camToWorld: (c * arkitPose.worldToCam).inverse)
    }
}

/// v5 per-keyframe optimisation state outside the map: a camera-side pose correction (w2c' = correction * w2c,
/// Adam on the 6-vector update, as Tools/sim poseStep) and the exposure model photo ~ exp(a) * render + b.
struct KeyframeRefine {
    var correction = matrix_identity_float4x4
    var pm = [Double](repeating: 0, count: 6)
    var pv = [Double](repeating: 0, count: 6)
    var pstep = 0
    var a = SIMD3<Float>(repeating: 0)
    var b = SIMD3<Float>(repeating: 0)
    var em = [Double](repeating: 0, count: 6)
    var ev = [Double](repeating: 0, count: 6)
    var estep = 0

    /// One Adam step on the camera-side update (w, v) with gradient g = (dL/dw, dL/dv); w2c <- [R(w) | v] w2c.
    mutating func poseStep(_ g: [Double], lrT: Double, lrR: Double) {
        pstep += 1
        let b1 = 0.9, b2 = 0.999
        var d = [Double](repeating: 0, count: 6)
        for k in 0..<6 {
            pm[k] = b1 * pm[k] + (1 - b1) * g[k]
            pv[k] = b2 * pv[k] + (1 - b2) * g[k] * g[k]
            let mh = pm[k] / (1 - pow(b1, Double(pstep))), vh = pv[k] / (1 - pow(b2, Double(pstep)))
            d[k] = -(k < 3 ? lrR : lrT) * mh / (sqrt(vh) + 1e-12)
        }
        let w = SIMD3<Float>(Float(d[0]), Float(d[1]), Float(d[2]))
        let th = simd_length(w)
        var R = matrix_identity_float3x3
        if th > 1e-15 { R = simd_float3x3(simd_quatf(angle: th, axis: w / th)) }
        let U = simd_float4x4(SIMD4<Float>(R.columns.0, 0), SIMD4<Float>(R.columns.1, 0), SIMD4<Float>(R.columns.2, 0),
                              SIMD4<Float>(Float(d[3]), Float(d[4]), Float(d[5]), 1))
        var C = U * correction
        // keep the rotation orthonormal over thousands of float steps
        let q = simd_normalize(simd_quatf(C.rotation3x3))
        let Rq = simd_float3x3(q)
        C.columns.0 = SIMD4<Float>(Rq.columns.0, 0)
        C.columns.1 = SIMD4<Float>(Rq.columns.1, 0)
        C.columns.2 = SIMD4<Float>(Rq.columns.2, 0)
        correction = C
    }

    /// One Adam step on the exposure model (gradients dL/da, dL/db); clamped like the simulator.
    mutating func exposureStep(ga: SIMD3<Float>, gb: SIMD3<Float>, lrA: Double = 0.005, lrB: Double = 0.0005) {
        estep += 1
        let b1 = 0.9, b2 = 0.999
        let g = [Double(ga.x), Double(ga.y), Double(ga.z), Double(gb.x), Double(gb.y), Double(gb.z)]
        for k in 0..<6 {
            em[k] = b1 * em[k] + (1 - b1) * g[k]
            ev[k] = b2 * ev[k] + (1 - b2) * g[k] * g[k]
            let mh = em[k] / (1 - pow(b1, Double(estep))), vh = ev[k] / (1 - pow(b2, Double(estep)))
            let st = Float((k < 3 ? lrA : lrB) * mh / (sqrt(vh) + 1e-12))
            if k < 3 { a[k] = min(1, max(-1, a[k] - st)) } else { b[k - 3] = min(0.2, max(-0.2, b[k - 3] - st)) }
        }
    }

    var gain: SIMD3<Float> { SIMD3<Float>(exp(a.x), exp(a.y), exp(a.z)) }
}

/// Raw keyframe data handed from the ARSession delegate to the trainer thread.
struct KeyframeInput {
    let id: Int
    let capturedImage: CVPixelBuffer
    let depthMap: CVPixelBuffer
    let confidenceMap: CVPixelBuffer
    let arkitTransform: simd_float4x4
    let intrinsics: Intrinsics          // full camera resolution
    let timestamp: TimeInterval
    var usesRawDepth = true
}

struct TrainerStats {
    var iterations = 0
    var itersPerSecond: Double = 0
    var gpuMsPerIter: Double = 0
    var wallMsPerIter: Double = 0    // commit -> completion (includes waiting for other GPU work)
    var l1: Float = 0
    var psnr: Float = 0
    var psnrCovered: Float = 0       // PSNR over pixels the map covers (alpha > 0.5)
    var depthL1: Float = 0
    var depthCovered: Float = 0      // geometric error where the map exists (normalised depth vs LiDAR)
    var coverage: Float = 0          // mean alpha of the training render
    var selfTest = "自检中…"
    var selfTestPassed = false
    var benchmark = ""
    var profile = ""
    var refining = false
    var gaussians = 0
    var keyframes = 0
    var instances = 0
    var instanceCapacity = 0
    var learnedDepthFrames = 0       // timestamp-matched, calibrated frames eligible for multi-view edge fusion
    var learnedEdgeCrops = 0          // completed HR photo-training updates selected by measured and learned edges
    var learnedDepthAccepted = 0     // emitted Gaussians on a corrected LiDAR layer since reset
    var lastDensifyAdded = 0
    var lidarValid: Float = 0        // share of the latest keyframe's LiDAR pixels usable for mapping
    var activeTiles: Float = 1       // share of tiles trained in the latest iteration (sparse training)
    var corrections = 0
    var carved = 0                   // floaters removed by LiDAR free-space carving (since reset)
    var verifyRejected = 0           // v4.0: seeds not created by the multi-view check (since reset)
    var verifyFlushes = 0            // keyframes whose rejection share exceeded seedVerifyMaxReject (ring flushed)
    var tsdfCarved = 0               // v4.0: Gaussians removed by TSDF carving (since reset)
    var tsdfBlocks = 0
    var tsdfMaxBlocks = 0
    var tsdfOverflow = 0             // block insertions refused (pool full)
    var keyframeGpuMs: Double = 0    // GPU time of the latest keyframe (ingest, render, densify + check, TSDF fusion)
    var tsdfCarveMs: Double = 0      // GPU time of the latest TSDF carve (once per prune)
    var thermal = "nominal"
    // v5
    var psnrHR: Float = 0            // PSNR of the HR crop iterations (960x720 windows), smoothed
    var detailSeeds = 0              // detail Gaussians added (since reset)
    var detailRejected = 0           // v5.1: candidates other HR keyframes contradicted (since reset)
    var detailDeferred = 0           // v5.1: candidates no other HR keyframe could check yet
    var hrCrops = 0                  // HR crop iterations (since reset)
    var hrKeyframes = 0              // keyframes holding an HR copy
    var poseRefined = 0              // keyframes whose pose was refined
    var poseCorrMm: Float = 0        // median refined correction (translation, mm)
    var poseCorrDeg: Float = 0       // ... (rotation, degrees)
}
