import Foundation
import Metal
import simd

/// Differentiable tile rasterizer at training resolution:
/// [tile LiDAR bound] -> preprocess (+ occlusion culling) -> scan -> instance keys -> radix sort
/// (24-bit keys, 3 passes) -> tile ranges -> forward blend; loss; atomic-free backward (one
/// gradient record per tile instance) -> fused per-Gaussian reduction + sparse Adam.
/// Nothing is read back to the CPU per iteration.
final class TrainingRasterizer {
    let width: Int
    let height: Int
    let tilesX: Int
    let tilesY: Int
    let depthBits: UInt32
    let sortPasses: Int
    let maxInstances: Int

    // per Gaussian
    let projected: MTLBuffer
    let tileRects: MTLBuffer
    let tilesTouched: MTLBuffer
    let offsets: MTLBuffer
    // per tile instance
    let keys: MTLBuffer
    let values: MTLBuffer
    let keysTmp: MTLBuffer
    let valuesTmp: MTLBuffer
    let instGaussian: MTLBuffer
    let instGrad: MTLBuffer
    private(set) var sortedKeys: MTLBuffer
    private(set) var sortedValues: MTLBuffer
    // per tile / pixel
    let ranges: MTLBuffer
    let outColor: MTLBuffer
    let outDepth: MTLBuffer
    let outDistDepth: MTLBuffer
    let finalT: MTLBuffer
    let lastContrib: MTLBuffer
    let dLdPixel: MTLBuffer
    let dLdT: MTLBuffer
    /// v7.0: per-surfel 4x4 residual texture gradient scratch buffer (48 floats per surfel)
    private(set) var texGrad: MTLBuffer   // v8.3: sized for the map's texCapacity (setTextureCapacity)
    /// uint counters, see SP_COUNT_* (shared so the CPU can read them after completion)
    let counts: MTLBuffer
    /// 4 ring slots of per-tile loss statistics (shared, summed on the CPU)
    let lossPartials: MTLBuffer
    /// training render (top) + target (bottom) for the "训练" display mode
    let preview: MTLTexture
    /// per-tile occlusion bound from the keyframe's LiDAR depth (v3 culling)
    let tileMaxDepth: MTLBuffer

    /// per-tile safety cap for the blending loops (front-most instances only)
    var maxTileInstances = 8192
    /// v9 Phase 2b: skip SIMD-groups (two pixel rows) outside each surfel's row range in forward / backward
    var rowSkip = true

    // occlusion culling parameters (set by the trainer from the settings)
    var cullMinValidFraction: Float = 0.9
    var cullRelMargin: Float = 0.1
    var cullAbsMargin: Float = 0.05

    private let ctx: MetalContext
    private let scan: GPUScan
    private let sorter: GPURadixSort
    private let preprocessPSO, duplicatePSO, rangesPSO, forwardPSO: MTLComputePipelineState
    private let backwardPSO, lossPSO, adamPSO, previewPSO, tileDepthPSO: MTLComputePipelineState

    var numTiles: Int { tilesX * tilesY }
    /// threadgroup width of backward_adam (its pose-gradient partials are one record per threadgroup)
    var adamThreadgroupWidth: Int { min(256, adamPSO.maxTotalThreadsPerThreadgroup) }

    /// v5 HR crop target: the window at `origin` of a keyframe's HR copy (luma + half-res chroma)
    struct CropTarget {
        let hrY: MTLTexture
        let hrC: MTLTexture
        let origin: SIMD2<UInt32>
        let depthScale: Float          // HR pixel -> training-resolution depth texel
    }
    var lossSlotBytes: Int { numTiles * Int(SP_LOSS_STRIDE) * 4 }

    init(ctx: MetalContext, width: Int, height: Int, capacity: Int, maxInstances: Int, texCapacity: Int? = nil) {
        self.ctx = ctx
        self.width = width
        self.height = height
        tilesX = (width + Int(SP_TILE) - 1) / Int(SP_TILE)
        tilesY = (height + Int(SP_TILE) - 1) / Int(SP_TILE)
        let tiles = tilesX * tilesY
        var tileBits = 1
        while (1 << tileBits) < tiles { tileBits += 1 }
        depthBits = UInt32(max(8, 24 - tileBits))
        sortPasses = (tileBits + Int(depthBits) + 7) / 8     // 3 for any image up to 65,536 tiles
        self.maxInstances = maxInstances

        projected = ctx.makeBuffer(length: capacity * MemoryLayout<ProjectedSplat>.stride, label: "train.projected")
        tileRects = ctx.makeBuffer(length: capacity * 16, label: "train.tileRects")
        tilesTouched = ctx.makeBuffer(length: capacity * 4, label: "train.tilesTouched")
        offsets = ctx.makeBuffer(length: capacity * 4, label: "train.offsets")
        keys = ctx.makeBuffer(length: maxInstances * 4, label: "train.keys")
        values = ctx.makeBuffer(length: maxInstances * 4, label: "train.values")
        keysTmp = ctx.makeBuffer(length: maxInstances * 4, label: "train.keysTmp")
        valuesTmp = ctx.makeBuffer(length: maxInstances * 4, label: "train.valuesTmp")
        instGaussian = ctx.makeBuffer(length: maxInstances * 4, label: "train.instGaussian")
        instGrad = ctx.makeBuffer(length: maxInstances * Int(SP_IGRAD_STRIDE) * 4, label: "train.instGrad")
        // an odd number of passes leaves the sorted result in the temporaries
        sortedKeys = sortPasses % 2 == 1 ? keysTmp : keys
        sortedValues = sortPasses % 2 == 1 ? valuesTmp : values
        ranges = ctx.makeBuffer(length: tiles * 8, label: "train.ranges")
        let np = width * height
        outColor = ctx.makeBuffer(length: np * 16, label: "train.outColor")
        outDepth = ctx.makeBuffer(length: np * 4, label: "train.outDepth")
        outDistDepth = ctx.makeBuffer(length: np * 8, label: "train.outDistDepth")
        finalT = ctx.makeBuffer(length: np * 4, label: "train.finalT")
        lastContrib = ctx.makeBuffer(length: np * 4, label: "train.last")
        dLdPixel = ctx.makeBuffer(length: np * 16, label: "train.dLdPixel")
        dLdT = ctx.makeBuffer(length: np * 4, label: "train.dLdT")
        texGrad = ctx.makeBuffer(length: max(1, min(capacity, texCapacity ?? capacity)) * Int(SP_TEX_FLOATS) * 4,
                                 label: "train.texGrad")
        counts = ctx.makeBuffer(length: Int(SP_COUNT_SLOTS) * 4, label: "train.counts", shared: true)
        memset(counts.contents(), 0, counts.length)
        lossPartials = ctx.makeBuffer(length: 4 * tiles * Int(SP_LOSS_STRIDE) * 4, label: "train.lossPartials", shared: true)
        memset(lossPartials.contents(), 0, lossPartials.length)
        preview = ctx.makeTexture(.rgba8Unorm, width: width, height: height * 2,
                                  usage: [.shaderRead, .shaderWrite], label: "train.preview", untracked: true)
        tileMaxDepth = ctx.makeBuffer(length: tiles * 4, label: "train.tileMaxDepth")

        scan = GPUScan(ctx: ctx)
        sorter = GPURadixSort(ctx: ctx)
        preprocessPSO = ctx.pipeline("preprocess_forward")
        duplicatePSO = ctx.pipeline("duplicate_keys")
        rangesPSO = ctx.pipeline("identify_ranges")
        forwardPSO = ctx.pipeline("render_forward")
        backwardPSO = ctx.pipeline("render_backward")
        lossPSO = ctx.pipeline("compute_loss")
        adamPSO = ctx.pipeline("backward_adam")
        previewPSO = ctx.pipeline("write_preview")
        tileDepthPSO = ctx.pipeline("tile_depth_max")
    }

    /// v9 track-before-map: when set, every pass's camera goes into this shared buffer (SP_TBM_SLOT_BYTES slots from
    /// cameraSlotCursor on) instead of setBytes, so tbm_pose_step can move the pose between passes on the GPU.
    var cameraSlots: MTLBuffer?
    var cameraSlotCursor = 0
    /// v9 experiment: the map's degree-1 SH colour buffers (nil = RGB only)
    var shBuffers: (p: MTLBuffer, m: MTLBuffer, v: MTLBuffer)?

    private func bindCamera(_ enc: MTLComputeCommandEncoder, _ cam: inout RasterCamera, index: Int) {
        if let b = cameraSlots {
            let off = cameraSlotCursor * Int(SP_TBM_SLOT_BYTES)
            precondition(off + Int(SP_TBM_SLOT_BYTES) <= b.length && MemoryLayout<RasterCamera>.stride <= Int(SP_TBM_SLOT_BYTES))
            b.contents().advanced(by: off).storeBytes(of: cam, as: RasterCamera.self)
            enc.setBuffer(b, offset: off, index: index)
            cameraSlotCursor += 1
        } else {
            enc.setBytes(&cam, length: MemoryLayout<RasterCamera>.stride, index: index)
        }
    }

    func makeCamera(pose: CameraPose, intrinsics K: Intrinsics, numGaussians: Int) -> RasterCamera {
        let (r0, r1, r2) = pose.worldToCam.rowsWithTranslation
        var cam = RasterCamera()
        cam.row0 = r0
        cam.row1 = r1
        cam.row2 = r2
        cam.intrinsics = K.packed
        cam.imageSize = SIMD2<UInt32>(UInt32(width), UInt32(height))
        cam.tileGrid = SIMD2<UInt32>(UInt32(tilesX), UInt32(tilesY))
        cam.numGaussians = UInt32(numGaussians)
        cam.depthBits = depthBits
        cam.maxInstances = UInt32(maxInstances)
        cam.cullTiles = 0
        cam.nearZ = 0.05
        cam.farZ = 100
        cam.limX = K.limX
        cam.limY = K.limY
        cam.background = .zero
        cam.maxTileInstances = UInt32(maxTileInstances)
        cam.rowSkip = rowSkip ? 1 : 0
        return cam
    }

    /// Clears the forward outputs (used when the map is still empty).
    func encodeClearOutputs(_ enc: MTLComputeCommandEncoder) {
        let np = width * height
        ctx.encodeFill(enc, buffer: outColor, value: 0, count: np * 4)
        ctx.encodeFill(enc, buffer: outDepth, value: 0, count: np)
        ctx.encodeFill(enc, buffer: outDistDepth, value: 0, count: np * 2)
        ctx.encodeFill(enc, buffer: dLdT, value: 0, count: np)
        ctx.encodeFill(enc, buffer: counts, offset: Int(SP_COUNT_INSTANCES) * 4, value: 0, count: 2)
    }

    // MARK: stages (also used individually by the profiler)

    /// Per-tile occlusion bound from a training-resolution LiDAR depth texture (0 = no depth).
    /// `mask`: one byte per tile (1 = train this tile); inactive tiles drop all their instances.
    func encodeTileDepth(_ enc: MTLComputeCommandEncoder, depth: MTLTexture, cull: Bool = true, mask: [UInt8]? = nil) {
        var tp = TileDepthParams()
        tp.imageSize = SIMD2<UInt32>(UInt32(width), UInt32(height))
        tp.tilesX = UInt32(tilesX)
        tp.minValidFraction = cullMinValidFraction
        tp.relMargin = cullRelMargin
        tp.absMargin = cullAbsMargin
        tp.useCull = cull ? 1 : 0
        tp.useMask = TrainingRasterizer.usable(mask) ? 1 : 0
        enc.setTexture(depth, index: 0)
        enc.setBuffer(tileMaxDepth, offset: 0, index: 0)
        enc.setBytes(&tp, length: MemoryLayout<TileDepthParams>.stride, index: 1)
        TrainingRasterizer.bindMask(enc, mask, index: 2)
        enc.dispatchTiles(tileDepthPSO, tilesX: tilesX, tilesY: tilesY)
    }

    /// setBytes is limited to 4 KB: masks are one byte per tile (512x384 training = 768 tiles);
    /// MapTrainer.sparseMask never builds a larger one.
    static let maxMaskBytes = 4096

    static func usable(_ mask: [UInt8]?) -> Bool {
        guard let m = mask else { return false }
        return !m.isEmpty && m.count <= maxMaskBytes
    }

    private static func bindMask(_ enc: MTLComputeCommandEncoder, _ mask: [UInt8]?, index: Int) {
        if usable(mask), let m = mask {
            let padded = m.count >= 4 ? m : m + [UInt8](repeating: 0, count: 4 - m.count)
            padded.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: padded.count, index: index) }
        } else {
            var dummy: UInt32 = 0
            enc.setBytes(&dummy, length: 4, index: index)
        }
    }

    /// Pixels covered by tile t (edge tiles may be partial).
    func tilePixels(_ t: Int) -> Int {
        let tx = t % tilesX, ty = t / tilesX
        return min(16, width - tx * 16) * min(16, height - ty * 16)
    }

    /// `camera.cullTiles` must only be 1 after `encodeTileDepth` ran for this view.
    func encodePreprocess(_ enc: MTLComputeCommandEncoder, camera: RasterCamera, gaussians: MTLBuffer) {
        var cam = camera
        cam.useSH = shBuffers != nil ? 1 : 0
        enc.setBuffer(gaussians, offset: 0, index: 0)
        bindCamera(enc, &cam, index: 1)
        enc.setBuffer(shBuffers?.p ?? counts, offset: 0, index: 6)
        enc.setBuffer(projected, offset: 0, index: 2)
        enc.setBuffer(tileRects, offset: 0, index: 3)
        enc.setBuffer(tilesTouched, offset: 0, index: 4)
        enc.setBuffer(tileMaxDepth, offset: 0, index: 5)
        enc.dispatch1D(preprocessPSO, count: Int(camera.numGaussians))
    }

    func encodeBinning(_ enc: MTLComputeCommandEncoder, camera: RasterCamera) {
        let n = Int(camera.numGaussians)
        scan.encode(enc, input: tilesTouched, output: offsets, count: .cpu(UInt32(n)), counts: counts,
                    totalSlot: UInt32(SP_COUNT_INSTANCES_RAW), clampSlot: UInt32(SP_COUNT_INSTANCES),
                    clampMax: UInt32(maxInstances))
        var cam = camera
        enc.setBuffer(projected, offset: 0, index: 0)
        enc.setBuffer(tileRects, offset: 0, index: 1)
        enc.setBuffer(tilesTouched, offset: 0, index: 2)
        enc.setBuffer(offsets, offset: 0, index: 3)
        enc.setBuffer(keys, offset: 0, index: 4)
        enc.setBuffer(values, offset: 0, index: 5)
        enc.setBuffer(instGaussian, offset: 0, index: 6)
        bindCamera(enc, &cam, index: 7)
        enc.setBuffer(tileMaxDepth, offset: 0, index: 8)
        enc.dispatch1D(duplicatePSO, count: n)
    }

    func encodeSort(_ enc: MTLComputeCommandEncoder) {
        let result = sorter.encode(enc, keys: keys, values: values, tmpKeys: keysTmp, tmpValues: valuesTmp,
                                   count: .gpu(counts, Int(SP_COUNT_INSTANCES) * 4), passes: sortPasses)
        sortedKeys = result.keys
        sortedValues = result.values
    }

    func encodeRender(_ enc: MTLComputeCommandEncoder, camera: RasterCamera, texParams: MTLBuffer? = nil) {
        var cam = camera
        if texParams == nil { cam.useTex = 0 }
        // one thread per tile (binary search in the sorted keys); writes every tile, no zero-fill
        enc.setBuffer(sortedKeys, offset: 0, index: 0)
        enc.setBuffer(ranges, offset: 0, index: 1)
        enc.setBuffer(counts, offset: Int(SP_COUNT_INSTANCES) * 4, index: 2)
        enc.setValue(depthBits, index: 3)
        enc.setValue(UInt32(numTiles), index: 4)
        enc.dispatch1D(rangesPSO, count: numTiles)

        enc.setBuffer(ranges, offset: 0, index: 0)
        enc.setBuffer(sortedValues, offset: 0, index: 1)
        enc.setBuffer(instGaussian, offset: 0, index: 2)
        enc.setBuffer(projected, offset: 0, index: 3)
        bindCamera(enc, &cam, index: 4)
        enc.setBuffer(outColor, offset: 0, index: 5)
        enc.setBuffer(outDepth, offset: 0, index: 6)
        enc.setBuffer(finalT, offset: 0, index: 7)
        enc.setBuffer(lastContrib, offset: 0, index: 8)
        enc.setBuffer(outDistDepth, offset: 0, index: 9)
        enc.setBuffer(texParams ?? texGrad, offset: 0, index: 10)
        enc.dispatchTiles(forwardPSO, tilesX: tilesX, tilesY: tilesY)
    }

    /// Full forward pass. With `cullDepth` (the keyframe's training-resolution LiDAR depth), tile
    /// instances that lie behind the measured surface are dropped before sorting and blending.
    /// `depth`: the keyframe's training-resolution LiDAR depth, needed for occlusion culling (`cull`)
    /// and for sparse training (`mask`, one byte per tile).
    func encodeForward(_ enc: MTLComputeCommandEncoder, camera: RasterCamera, gaussians: MTLBuffer,
                       depth: MTLTexture? = nil, cull: Bool = false, mask: [UInt8]? = nil,
                       texParams: MTLBuffer? = nil) {
        guard camera.numGaussians > 0 else { encodeClearOutputs(enc); return }
        var cam = camera
        if texParams == nil { cam.useTex = 0 }
        if let depth = depth, cull || TrainingRasterizer.usable(mask) {
            encodeTileDepth(enc, depth: depth, cull: cull, mask: mask)
            cam.cullTiles = 1
        } else {
            cam.cullTiles = 0
        }
        encodePreprocess(enc, camera: cam, gaussians: gaussians)
        encodeBinning(enc, camera: cam)
        encodeSort(enc)
        encodeRender(enc, camera: cam, texParams: texParams)
    }

    /// `background` must equal the `background` of the camera later passed to `encodeBackward`.
    func encodeLoss(_ enc: MTLComputeCommandEncoder, keyframe: Keyframe, slot: Int,
                    colorWeight: Float, depthWeight: Float, noDepthColorWeight: Float = 1,
                    background: SIMD4<Float> = .zero, mask: [UInt8]? = nil,
                    crop: CropTarget? = nil, exposure: (gain: SIMD3<Float>, offset: SIMD3<Float>)? = nil,
                    colorScale: Float = 1, normDepth: Bool = false) {
        var lp = LossParams()
        lp.background = background
        lp.colorScale = colorScale
        lp.normDepth = normDepth ? 1 : 0
        lp.expGain = SIMD4<Float>(1, 1, 1, 0)
        lp.expOffset = .zero
        if let e = exposure {
            lp.useExposure = 1
            lp.expGain = SIMD4<Float>(e.gain, 0)
            lp.expOffset = SIMD4<Float>(e.offset, 0)
        }
        if let c = crop {
            lp.useCrop = 1
            lp.cropOrigin = c.origin
            lp.depthScale = c.depthScale
        }
        lp.useMask = TrainingRasterizer.usable(mask) ? 1 : 0
        lp.imageSize = SIMD2<UInt32>(UInt32(width), UInt32(height))
        lp.colorWeight = colorWeight
        lp.depthWeight = depthWeight
        lp.invNumPixels = 1.0 / Float(width * height)
        lp.tilesX = UInt32(tilesX)
        lp.noDepthColorWeight = noDepthColorWeight
        enc.setBuffer(outColor, offset: 0, index: 0)
        enc.setBuffer(outDepth, offset: 0, index: 1)
        enc.setBuffer(dLdPixel, offset: 0, index: 2)
        enc.setBuffer(lossPartials, offset: slot * lossSlotBytes, index: 3)
        enc.setBytes(&lp, length: MemoryLayout<LossParams>.stride, index: 4)
        TrainingRasterizer.bindMask(enc, mask, index: 5)
        enc.setBuffer(dLdT, offset: 0, index: 6)
        enc.setTexture(crop?.hrY ?? keyframe.color, index: 0)
        enc.setTexture(keyframe.depth, index: 1)
        enc.setTexture(crop?.hrC ?? keyframe.color, index: 2)
        enc.dispatchTiles(lossPSO, tilesX: tilesX, tilesY: tilesY)
    }

    /// v8.3: the texture gradient follows the map's texture buffers (0: a 1-surfel placeholder).
    func setTextureCapacity(_ n: Int) {
        texGrad = ctx.makeBuffer(length: max(1, n) * Int(SP_TEX_FLOATS) * 4, label: "train.texGrad")
    }

    func encodeBackward(_ enc: MTLComputeCommandEncoder, camera: RasterCamera, mask: [UInt8]? = nil,
                        texParams: MTLBuffer? = nil, adamM: MTLBuffer? = nil) {
        var cam = camera
        if texParams == nil { cam.useTex = 0 }
        if adamM == nil { cam.useFreeze = 0 }      // v9: the frozen flags live in adamM
        cam.useDistMask = TrainingRasterizer.usable(mask) ? 1 : 0
        if cam.useTex != 0 && cam.numGaussians > 0 {
            ctx.encodeFill(enc, buffer: texGrad, value: 0, count: Int(cam.numGaussians) * Int(SP_TEX_FLOATS))
        }
        enc.setBuffer(ranges, offset: 0, index: 0)
        enc.setBuffer(sortedValues, offset: 0, index: 1)
        enc.setBuffer(instGaussian, offset: 0, index: 2)
        enc.setBuffer(projected, offset: 0, index: 3)
        bindCamera(enc, &cam, index: 4)
        enc.setBuffer(finalT, offset: 0, index: 5)
        enc.setBuffer(lastContrib, offset: 0, index: 6)
        enc.setBuffer(dLdPixel, offset: 0, index: 7)
        enc.setBuffer(instGrad, offset: 0, index: 8)
        enc.setBuffer(outDistDepth, offset: 0, index: 9)
        enc.setBuffer(dLdT, offset: 0, index: 10)
        TrainingRasterizer.bindMask(enc, mask, index: 11)
        enc.setBuffer(texParams ?? texGrad, offset: 0, index: 12)
        enc.setBuffer(texGrad, offset: 0, index: 13)
        enc.setBuffer(adamM ?? counts, offset: 0, index: 14)
        enc.dispatchTiles(backwardPSO, tilesX: tilesX, tilesY: tilesY)
    }

    func encodeAdam(_ enc: MTLComputeCommandEncoder, camera: RasterCamera, params: MTLBuffer,
                    adamM: MTLBuffer, adamV: MTLBuffer, adam: AdamParams,
                    posePartials: (buffer: MTLBuffer, offset: Int)? = nil,
                    texParams: MTLBuffer? = nil, texM: MTLBuffer? = nil, texV: MTLBuffer? = nil) {
        var cam = camera
        cam.useSH = shBuffers != nil ? 1 : 0
        var ap = adam
        let hasTex = texParams != nil && texM != nil && texV != nil
        if !hasTex {
            cam.useTex = 0
            ap.lrTex = 0
        }
        enc.setBuffer(params, offset: 0, index: 0)
        enc.setBuffer(adamM, offset: 0, index: 1)
        enc.setBuffer(adamV, offset: 0, index: 2)
        enc.setBuffer(instGrad, offset: 0, index: 3)
        enc.setBuffer(offsets, offset: 0, index: 4)
        enc.setBuffer(tilesTouched, offset: 0, index: 5)
        enc.setBuffer(counts, offset: Int(SP_COUNT_INSTANCES) * 4, index: 6)
        bindCamera(enc, &cam, index: 7)
        if posePartials == nil { ap.posePartials = 0 }
        enc.setBytes(&ap, length: MemoryLayout<AdamParams>.stride, index: 8)
        enc.setBuffer(posePartials?.buffer ?? counts, offset: posePartials?.offset ?? 0, index: 9)
        enc.setBuffer(texParams ?? texGrad, offset: 0, index: 10)
        enc.setBuffer(texM ?? texGrad, offset: 0, index: 11)
        enc.setBuffer(texV ?? texGrad, offset: 0, index: 12)
        enc.setBuffer(texGrad, offset: 0, index: 13)
        enc.setBuffer(shBuffers?.p ?? counts, offset: 0, index: 14)
        enc.setBuffer(shBuffers?.m ?? counts, offset: 0, index: 15)
        enc.setBuffer(shBuffers?.v ?? counts, offset: 0, index: 16)
        enc.dispatch1D(adamPSO, count: Int(camera.numGaussians), threadsPerGroup: adamThreadgroupWidth)
    }

    func encodeBackwardAndStep(_ enc: MTLComputeCommandEncoder, camera: RasterCamera, params: MTLBuffer,
                               adamM: MTLBuffer, adamV: MTLBuffer, adam: AdamParams,
                               posePartials: (buffer: MTLBuffer, offset: Int)? = nil,
                               mask: [UInt8]? = nil,
                               texParams: MTLBuffer? = nil, texM: MTLBuffer? = nil, texV: MTLBuffer? = nil) {
        guard camera.numGaussians > 0 else { return }
        encodeBackward(enc, camera: camera, mask: mask, texParams: texParams, adamM: adamM)
        encodeAdam(enc, camera: camera, params: params, adamM: adamM, adamV: adamV, adam: adam,
                   posePartials: posePartials, texParams: texParams, texM: texM, texV: texV)
    }

    func encodePreview(_ enc: MTLComputeCommandEncoder, keyframe: Keyframe) {
        var size = SIMD2<UInt32>(UInt32(width), UInt32(height))
        enc.setBuffer(outColor, offset: 0, index: 0)
        enc.setBytes(&size, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 1)
        enc.setTexture(keyframe.color, index: 0)
        enc.setTexture(preview, index: 1)
        enc.dispatch2D(previewPSO, width: width, height: height)
    }

    // MARK: CPU-side readouts (valid after the command buffer completed)

    var lastInstanceCount: Int {
        Int(counts.contents().load(fromByteOffset: Int(SP_COUNT_INSTANCES_RAW) * 4, as: UInt32.self))
    }

    struct LossTotals {
        var l1: Float = 0           // sum |C - C*| over pixels and channels
        var sq: Float = 0           // sum (C - C*)^2
        var depthL1: Float = 0      // sum |D - D*| over pixels with LiDAR depth
        var depthCount: Float = 0
        var alpha: Float = 0        // sum of rendered alpha
        var covSq: Float = 0        // squared error over covered pixels (alpha > 0.5)
        var covCount: Float = 0
        var covDepth: Float = 0     // |rendered depth / alpha - LiDAR| over covered pixels with depth
        var covDepthCount: Float = 0
    }

    /// Mean |C - C*| per channel for every tile of a ring slot (only meaningful for trained tiles).
    func tileErrors(slot: Int) -> [Float] {
        let stride = Int(SP_LOSS_STRIDE)
        let base = lossPartials.contents().advanced(by: slot * lossSlotBytes)
        let p = base.bindMemory(to: Float.self, capacity: numTiles * stride)
        return (0..<numTiles).map { t in p[t * stride + Int(SP_LOSS_L1)] / Float(3 * max(1, tilePixels(t))) }
    }

    /// v5: dL/d(log gain) and dL/d(offset) of the exposure model, summed over the tiles of a ring slot.
    func exposureGradients(slot: Int) -> (ga: SIMD3<Float>, gb: SIMD3<Float>) {
        let stride = Int(SP_LOSS_STRIDE)
        let base = lossPartials.contents().advanced(by: slot * lossSlotBytes)
        let p = base.bindMemory(to: Float.self, capacity: numTiles * stride)
        var ga = SIMD3<Float>(repeating: 0), gb = SIMD3<Float>(repeating: 0)
        for k in 0..<numTiles {
            for c in 0..<3 {
                ga[c] += p[k * stride + Int(SP_LOSS_GEA0) + c]
                gb[c] += p[k * stride + Int(SP_LOSS_GEB0) + c]
            }
        }
        return (ga, gb)
    }

    /// Sums the per-tile loss records of a ring slot.
    func lossTotals(slot: Int) -> LossTotals {
        let stride = Int(SP_LOSS_STRIDE)
        let base = lossPartials.contents().advanced(by: slot * lossSlotBytes)
        let p = base.bindMemory(to: Float.self, capacity: numTiles * stride)
        var t = LossTotals()
        for k in 0..<numTiles {
            t.l1 += p[k * stride + Int(SP_LOSS_L1)]
            t.sq += p[k * stride + Int(SP_LOSS_SQ)]
            t.depthL1 += p[k * stride + Int(SP_LOSS_DEPTH)]
            t.depthCount += p[k * stride + Int(SP_LOSS_DCOUNT)]
            t.alpha += p[k * stride + Int(SP_LOSS_ALPHA)]
            t.covSq += p[k * stride + Int(SP_LOSS_COVSQ)]
            t.covCount += p[k * stride + Int(SP_LOSS_COVCNT)]
            t.covDepth += p[k * stride + Int(SP_LOSS_COVDEP)]
            t.covDepthCount += p[k * stride + Int(SP_LOSS_COVDCNT)]
        }
        return t
    }
}
