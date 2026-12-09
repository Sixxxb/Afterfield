import Foundation
import Metal
import simd
import CoreVideo

/// Tunables. Values marked (reset) take effect on the next map reset.
struct SLAMSettings {
    // training rasterizer (reset)
    var trainWidth = 384
    var trainHeight = 288
    var capacity = 1_000_000                    // set per device in deviceDefaults (v8.3: 2M on 12 GB iPhones)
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
    var densifyColorErr: Float = 0.15           // 0.12 -> 0.2 (v3.1, 3DGS); v8.4 back to 0.12: without the surfel texture a
                                                // 0.2 mean error (blotches, soft edges) never re-seeded. v8.4.3: 0.15 --
                                                // 0.12 also fired on camera noise in dim rooms (speckled walls)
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
    var seedFaceCamera = true                   // v8.3: seeds without a LiDAR normal (edges, creases) get a camera-facing
                                                // disk instead of the identity rotation (a world-XY disk = needle from the side)
    // v7.0: 2DGS surfels with 4x4 local textures (16 texels per surfel -> ~2 mm texel pitch at 8 mm voxel)
    var initOpacity: Float = 0.4
    var voxelMin: Float = 0.006                 // m, finest surfel voxel (levels up to 32x coarser); v7.0-v8.3 0.008 (textured)
    var colorSeedDepthTol: Float = 0.015        // v8.4.3: colour-error seeds only where map and LiDAR depth agree this well (m;
                                                // max with 1 % of depth; 0 = off). Stops a 2nd layer at misaligned edges
    var flatPlanarCoarsen = 2                   // v8.4: extra voxel levels for flat planar seeds (ceilings, walls). v8.4: 1;
                                                // v8.4.3 back to 2: flat walls have no detail to gain and the 4x more,
                                                // smaller, under-trained surfels kept their noisy seed colours (grain)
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
    // v9 Phase 1 fused seeding (needs tsdfCarve): seed depth from the TSDF after this keyframe is fused.
    // 0 = off (v8.4.3), 1 = fill LiDAR holes / low-confidence pixels where >= fusedSeedMinWeight observations agree
    // (ceilings, dark and glossy surfaces), 2 = also snap agreeing LiDAR samples (|fused - raw| <= fusedSeedAgree)
    // onto the fused surface. Default off until the replay harness (Tools/replay) shows it helps on real scans:
    // the v4.0 ablation that seeded everything on the fused surface lost 0.8-1.2 dB.
    var fusedSeeding = 0
    var fusedSeedMinWeight: Float = 3
    var fusedSeedAgree: Float = 0.02            // m
    var tsdfNormalSnapDeg: Float = 60           // v8.2: at every prune, surfels on the fused surface whose normal is more
                                                // than this off the TSDF gradient are turned onto it (0 = off)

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
    var sparseTileError: Float = 0.03           // mean L1 above which a tile stays active (v8.4: 0.04 left 3 % seams untrained)
    var kfReplayShare: Float = 0.2              // v8.4: share of iterations on a uniformly random stored keyframe (v8.4.3: 0.3 -> 0.2)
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
    var detailSeeds = false                     // v8.4.1: off again -- on device they made dotted grain along edges
                                                // (keyboard keys, bezels, table edge): 1-2 px seeds that sparkle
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
    // v8.3: the per-surfel 4x4 texture (GStex) is removed. It cost ~1.35 KB per surfel (texels + Adam + gradient)
    // and a ray-plane hit + 12 buffer reads per displayed pixel; without it the map holds ~2.4x more surfels and the
    // live view uses the cheap oriented-ellipse path. Constant false: nothing allocates, trains or renders textures.
    var useSurfelTex: Bool { false }
    var lrTex: Float = 0.015                    // Adam learning rate for residual texels
    var texDecay: Float = 1e-4                  // gentle decay keeping unseen border texels smooth
    var texClamp: Float = 0.75                  // max |residual| per texel channel
    var distWeight: Float = 0.15                // true ray-plane 2DGS L2 depth distortion weight (0 = off; 0 on flat planes)
    var normDepthLoss = true                    // coverage-weighted normalised depth loss |D - alpha * D*|
    // keyframe pose refinement: every keyframe's pose (except the first) gets a camera-side 6-DoF correction
    // from the photometric + depth loss (ARKit poses are good to ~1 px at 384, not at 960); +0.8 dB held-out
    var poseRefine = true
    var poseLrT: Float = 1e-4                   // m per Adam step (v8.4.3: 2e-4 -> 1e-4, it drifted on device)
    var poseLrR: Float = 1e-4                   // rad per Adam step
    var poseMaxT: Float = 0.01                  // v8.4.3: max total keyframe translation correction (m; 0 = unbounded)
    var poseMaxRDeg: Float = 0.5                // v8.4.3: max total keyframe rotation correction (deg; 0 = unbounded)
    var poseWarmup = 10                         // keyframe iterations before its pose may move
    // exposure compensation (PGSR / MonoGS style): photo ~ exp(a) * render + b per keyframe and channel
    // (first keyframe fixed). v8.4.2: OFF again. On device (v8.4) it caused colour casts and rectangular tint seams:
    // each keyframe's per-channel gain (up to e^+-1) / offset (+-0.2) is free and Adam-normalised, so it drifts with
    // gradient noise and the map regions those keyframes train take on its inverse tint, bounded by their frustum.
    // AE/AWB are locked while mapping (and re-locked after a session re-run, v8.4), so it is not needed.
    var exposureComp = false
    var maxItersPerSecond: Double = 150         // sparse iterations are ~4x cheaper; the GPU budget limits first
    // v9 Phase 2: converged Gaussians (Adam momentum ~ noise after >= freezeSteps steps) are blended but get no
    // gradient and no Adam step; each is still trained in ~1 of freezeWake iterations so it can wake up again.
    var freezeConverged = false
    var rasterRowSkip = true                    // v9 Phase 2b: training raster skips SIMD-groups a surfel cannot touch
    var freezeSteps: Float = 60
    var freezeSNR: Float = 0.3
    var freezeWake = 8                          // power of two
    var adaptiveTrainBudget = true              // v9: raise the scanning training rate while frames stay on time (AIMD)
    // v9 track-before-map: a new keyframe that overlaps the map is first aligned pose-only to the frozen map
    // (photometric + depth, mature Gaussians only), then seeded at the aligned pose. The ARKit -> map drift
    // correction found this way is carried to the following keyframes. Off by default (experimental).
    var trackBeforeMap = true                   // v9.1: on for device testing (Settings toggle)
    var tbmSteps = 10                           // pose-only iterations per keyframe
    var tbmLrT: Float = 0.004                   // m per Adam step at the start (cosine decay to 10 %)
    var tbmLrR: Float = 0.004                   // rad per Adam step at the start
    var tbmMinCoverage: Float = 0.5             // rendered alpha share needed to try (overlap gate)
    var tbmMinGain: Float = 0.01                // relative loss improvement needed to accept
    var tbmMaxT: Float = 0.06                   // max change of the drift correction per keyframe (m)
    var tbmMaxRDeg: Float = 3                   // max change per keyframe (deg)
    var tbmBlend: Float = 0.5                   // share of an accepted keyframe's correction the next ones inherit
    var tbmMinStep: Float = 20                  // Adam steps a Gaussian needs to count as mature
    var tbmScale = 1                            // align at 1/tbmScale of the training resolution (GPU-chained, non-blocking)
    var tbmCoarseSteps = 0                      // extra steps first at 1/(2 tbmScale) (coarse-to-fine; 0 = one level)
    var tbmRounds = 1                           // v9.2: up to this many alignment rounds per keyframe (large revisit drift)
    var tbmEscalateGain: Float = 0.02           // another round only when the last one cut the loss by at least this
    var tbmTileMask = 2                         // 0 all tiles, 1 checkerboard (1/2), 2 one tile in four (1/4)
    var tbmLegacy = false
    // v9.2 loop closure: when a keyframe comes back near an old one (outside the recent window), LiDAR point-to-plane
    // ICP against the old keyframe measures the accumulated drift; the correction is spread linearly over the
    // keyframes in between (their Gaussians move) and the drift correction jumps to it. Off by default (experimental).
    var loopClosure = true                      // v9.3: on (new keyframes only + second edge + fresh-view gate)
    var loopMinGap = 15                         // keyframes between the old keyframe and the current one, at least
    var loopMaxDist: Float = 0.6                // candidate: camera centres closer than this (m)
    var loopMaxAngleDeg: Float = 35             // and viewing directions closer than this
    var loopMinInlierRatio: Float = 0.6         // ICP accept: inliers / overlapping samples
    var loopMinInliers = 2500                   // ICP accept: correspondences (of ~6000 samples)
    var loopMaxResidual: Float = 0.015          // ICP accept: median |point-to-plane| (m)
    var loopMaxT: Float = 0.25                  // plausibility: correction at most this (m) ...
    var loopMaxRDeg: Float = 8                  // ... and this (deg)
    var loopMinCorrection: Float = 0.01         // apply only when the correction is at least 1 cm or 0.5 deg
    var poseYawOnly = true                      // v9.4: on (v9.2 added; 6-DoF TBM injected 1-4 deg tilt, PLAN §14)
    var loopRotWeight: Float = 0.3              // m of camera travel one radian of turning counts as (drift share)
    var loopFreshCheck = true                   // the new (untrained) keyframe must fit the map better at the corrected pose
    var loopFreshMinGain: Float = 0.02          // relative photometric gain needed
    var loopMoveOld = false                     // also correct the old keyframes / Gaussians (pose graph + photometric
                                                // check, fallbacks); off: only new keyframes inherit the correction
    var loopCleanup = true                      // v9.3: carve the drifted layer the in-between keyframes seeded
    var loopCleanupPrunes = 8                   // prunes after a closure that run the extra carve
    var loopCleanupMargin: Float = 0.02         // m in front of the LiDAR surface (+ rel * depth + 2 sigma)
    var loopCleanupMinViolations = 2
    var loopCleanupSupportRatio: Float = 1
    var loopCleanupBehind: Float = 0            // > 0: also carve centres up to this far behind the surface (m)
    var loopGraph = true                        // pose graph (ICP odometry + loop edges); false: rigid correction
    var loopPriorRDeg: Float = 0.5              // weak odometry prior between consecutive keyframes (deg, m)
    var loopPriorT: Float = 0.01
    var loopAgreeT: Float = 0.015               // a second loop edge must agree within this (m) ...
    var loopAgreeRDeg: Float = 1                // ... and this (deg)
    var loopRequireTwoEdges = false             // reject a closure no second old keyframe confirms
    var loopPhotoCheck = true                   // keep a correction only if the keyframes' photometric error does not grow
    var loopPhotoTolerance: Float = 0.002       // relative
    var loopCooldown = 3                        // keyframes after a closure before the next one
    var loopDisplayBlend: Float = 0.5           // s: the live view eases into the new drift correction
    // v9 experiment (replay only for now; the live display ignores it): degree-1 SH view-dependent colour
    var viewDependentColor = false
    var lrSH: Float = 1e-3                       // the first prototype: full resolution, CPU round trip per step (blocking)
    var gpuBudget: Double = 0.5                 // share of remaining GPU time for online training after display/capture
    var liveMaxInflight = 2                     // v8.1: trainer command buffers queued while scanning (1 = v8.0 behaviour)
    var refineWhenPaused = false                 // keep optimising all keyframes after "暂停"
    var gpuBudgetPaused: Double = 0.9
    var pruneInterval = 200
    var pruneMinOpacity: Float = 0.01
    var pruneMaxScale: Float = 0.6
    var maxSurfelAniso: Float = 4               // v8.2: longest / shortest surfel axis (0 = unlimited; needles = "毛刺")

    // dataset for offline refinement (msplat / msplat-ios, gsplat, nerfstudio via COLMAP text)
    var recordDataset = false
    var datasetScale: Float = 0.5               // JPEG size relative to the camera image (1920x1440)

    // display
    var displayScale: Float = 0.6                // v5: ~ the HR training resolution on screen (0.5 blurred it)
    var blend: Float = 0.6
    var depthRangeMin: Float = 0.2
    var depthRangeMax: Float = 4.0
    var displaySortReuse = true                  // v8.1: redraw the last back-to-front order while the view barely moves
    var displayGrazingCos: Float = 0.06          // v8.2: fade surfels seen this close to edge-on (|cos| < 0.06, ~86.5 deg; 0 = off)
    var liveGrazingCos: Float = 0.02             // v8.3: the same fade on the live / cockpit (Play) EWA path. Lower than the review
                                                 // value: from the ~6 cm cockpit eye a correct floor is already seen at
                                                 // |cos| ~ 0.06 about 1 m ahead, and 0.06 would fade the whole floor there
    var displayChunkCull = true                  // v8.1: frustum-cull 256-Gaussian chunks before projecting them
    var birthAnimation = true                    // v8.5: new live surfels pop out of a glowing dot, cyan -> trained colour
    var portalReveal = true                      // v8.5: hold a finger in 相机/扫描 to open a Gaussian portal there
    var jungleRift = true                        // v8.6: draw a circle in 相机/扫描 -> rift into a procedural jungle
    var portalStyle = 1                          // v8.5: PortalStyle (1 circle, 2 scan line)
    var liveAutoLightRender = false              // v8.1: on sustained display overload, drop the live view to untextured EWA for the rest of the take
    var lockExposure = true

    static func deviceDefaults() -> SLAMSettings {
        var s = SLAMSettings()
        let ram = ProcessInfo.processInfo.physicalMemory
        // v8.3: ~0.7 KB per untextured 2DGS surfel (params + Adam double-buffered, training projection, display
        // record + sort keys, voxel hash). The removed texture added ~1.35 KB per surfel.
        // capacity was 200k / 400k / 750k in v7.0-v8.2 (all textured, ~2 KB each).
        if ram < 7_000_000_000 {          // 6 GB devices (iPhone 12/13 Pro)
            s.capacity = 550_000
            s.maxTrainInstances = 1_000_000
            s.maxKeyframes = 250
            s.tsdfMaxBlocks = 16_384
        } else if ram < 11_000_000_000 {  // 8 GB (iPhone 15/16 Pro)
            s.capacity = 1_100_000
            s.maxTrainInstances = 2_000_000
            s.tsdfMaxBlocks = 32_768
        } else {                          // 12 GB (iPhone 17 Pro): 2.0M surfels ~1.4 GB (v8.2: 750k textured ~1.5 GB)
            s.capacity = 2_000_000
            s.hrMaxKeyframes = 240              // v8.4: was 100 while textures took ~1 GB; older regions kept HR training
            s.maxTrainInstances = 3_000_000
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
        a.maxLogAniso = maxSurfelAniso > 1 ? log(maxSurfelAniso) : 0
        a.freezeSteps = freezeConverged ? max(1, freezeSteps) : 0
        a.freezeSNR = freezeSNR
        a.poseOnly = 0
        a.poseMinStep = 0
        a.lrSH = viewDependentColor ? lrSH : 0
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
    var arkitPose: CameraPose { CameraPose(arkitTransform: alignment * arkitTransform) }
    /// v9 track-before-map: world-side ARKit -> map correction found when the keyframe was added (identity: off)
    var alignment = matrix_identity_float4x4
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
    /// v9.2 `upAxis`: gravity (world +y) in the camera frame; when given, only rotation about it is taken (4-DoF).
    mutating func poseStep(_ g0: [Double], lrT: Double, lrR: Double, maxT: Float = 0, maxR: Float = 0,
                           upAxis: SIMD3<Float>? = nil) {
        var g = g0
        if let a0 = upAxis {
            let a = simd_normalize(SIMD3<Double>(a0))
            let gp = g[0] * a.x + g[1] * a.y + g[2] * a.z
            g[0] = gp * a.x; g[1] = gp * a.y; g[2] = gp * a.z
        }
        pstep += 1
        let b1 = 0.9, b2 = 0.999
        var d = [Double](repeating: 0, count: 6)
        for k in 0..<6 {
            pm[k] = b1 * pm[k] + (1 - b1) * g[k]
            pv[k] = b2 * pv[k] + (1 - b2) * g[k] * g[k]
            let mh = pm[k] / (1 - pow(b1, Double(pstep))), vh = pv[k] / (1 - pow(b2, Double(pstep)))
            d[k] = -(k < 3 ? lrR : lrT) * mh / (sqrt(vh) + 1e-12)
        }
        var w = SIMD3<Float>(Float(d[0]), Float(d[1]), Float(d[2]))
        if let a0 = upAxis { let a = simd_normalize(a0); w = simd_dot(w, a) * a }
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
        // v8.4.3: bound the total correction. The Adam step is normalised, so over hundreds of iterations a keyframe
        // drifted several cm on gradient noise; its depth/colour loss then pulled the map to a shifted copy (doubled
        // edges, "重影") and its frustum showed as a straight tint seam. ARKit poses are good to ~1 px at 384.
        if maxT > 0 {
            let t = SIMD3<Float>(C.columns.3.x, C.columns.3.y, C.columns.3.z)
            let len = simd_length(t)
            if len > maxT { let s = maxT / len; C.columns.3 = SIMD4<Float>(t * s, 1) }
        }
        if maxR > 0 {
            let qc = simd_quatf(C.rotation3x3)
            let ang = qc.angle
            if ang > maxR && ang.isFinite {
                let R2 = simd_float3x3(simd_quatf(angle: maxR, axis: qc.axis))
                C.columns.0 = SIMD4<Float>(R2.columns.0, 0)
                C.columns.1 = SIMD4<Float>(R2.columns.1, 0)
                C.columns.2 = SIMD4<Float>(R2.columns.2, 0)
            }
        }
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
    var tsdfSnapped = 0              // v8.2: surfel normals turned onto the TSDF surface (since reset)
    var tsdfBlocks = 0
    var tsdfMaxBlocks = 0
    var tsdfOverflow = 0             // block insertions refused (pool full)
    var seedFilledTotal = 0          // v9: seeding-depth pixels filled from the TSDF (fusedSeeding >= 1, since reset)
    var seedFusedTotal = 0           // v9: LiDAR seeding samples snapped onto the agreeing fused depth (mode 2)
    var keyframeGpuMs: Double = 0    // GPU time of the latest keyframe (ingest, render, densify + check, TSDF fusion)
    var tbmTried = 0                 // v9 track-before-map: keyframes aligned / accepted since reset, GPU ms of the alignment
    var tbmAccepted = 0              // buffer (incl. the keyframe's colour/depth ingest): latest and mean, mean accepted move
    var tbmLastMs: Double = 0
    var tbmMeanMs: Double = 0
    var tbmMoveMm: Double = 0
    var loopTried = 0                // v9.2 loop closure: ICP attempts / accepted closures since reset, latest CPU ms,
    var loopAccepted = 0             // latest accepted correction (mm)
    var loopLastMs: Double = 0
    var loopLastMm: Double = 0
    var loopLastDeg: Double = 0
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
