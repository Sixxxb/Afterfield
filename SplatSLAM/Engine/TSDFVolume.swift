import CoreVideo
import Metal
import simd

/// Voxel-hashed TSDF of the keyframe LiDAR depth (v4.0): Swift side of Shaders/TSDF.metal.
///
/// Each keyframe's LiDAR frame updates a truncated signed distance field around the observed surfaces.
/// v4.0 uses it only as geometry consensus for cleaning: at every prune, Gaussians whose centre lies in
/// fused free space that was observed at least `tsdfCarveWeight` times are removed (`tsdf_carve`). Seeding
/// and depth supervision stay on the raw LiDAR. All methods must be called from the trainer thread; buffers
/// the CPU touches are shared, the rest private.
final class TSDFVolume {
    let maxBlocks: Int
    let hashSlots: Int
    let maxTouched: Int
    let keys: MTLBuffer          // uint per slot (SP_TSDF_EMPTY when free)
    let vals: MTLBuffer          // uint per slot: block index
    let coords: MTLBuffer        // int4 per block
    let voxels: MTLBuffer        // half2 per voxel (512 per block)
    let lastFrame: MTLBuffer     // uint per block (de-duplication of touched blocks)
    let touched: MTLBuffer       // uint list of blocks touched by the current frame
    let counters: MTLBuffer      // SP_TSDF_COUNT_* (shared)
    let dispatchArgs: MTLBuffer  // MTLDispatchThreadgroupsIndirectArguments for tsdf_integrate
    let frameDepth: MTLBuffer    // current LiDAR frame (float, shared: filled by the CPU)
    let frameConf: MTLBuffer     // its confidence (uchar)
    let frameEdge: MTLBuffer
    let frameWeight: MTLBuffer
    private(set) var depthWidth = 0
    private(set) var depthHeight = 0
    private(set) var framesIntegrated = 0
    private var frameId: UInt32 = 0
    private let ctx: MetalContext
    private let edgesPSO, weightsPSO, allocPSO, touchPSO, argsPSO, integratePSO, carvePSO: MTLComputePipelineState

    static let maxDepthPixels = 320 * 240            // ARKit LiDAR maps are 256 x 192

    /// Blocks of 8^3 voxels the volume can hold: 512 voxels x 4 bytes = 2 KB each.
    init(ctx: MetalContext, maxBlocks: Int) {
        self.ctx = ctx
        self.maxBlocks = max(1024, maxBlocks)
        var slots = 1024
        while slots < self.maxBlocks * 2 { slots <<= 1 }
        hashSlots = slots
        maxTouched = min(self.maxBlocks, 32_768)
        keys = ctx.makeBuffer(length: slots * 4, label: "tsdf.keys", shared: true)
        vals = ctx.makeBuffer(length: slots * 4, label: "tsdf.vals", shared: true)
        coords = ctx.makeBuffer(length: self.maxBlocks * 16, label: "tsdf.coords", shared: true)
        voxels = ctx.makeBuffer(length: self.maxBlocks * 512 * 4, label: "tsdf.voxels", shared: true)
        lastFrame = ctx.makeBuffer(length: self.maxBlocks * 4, label: "tsdf.lastFrame", shared: true)
        touched = ctx.makeBuffer(length: maxTouched * 4, label: "tsdf.touched")
        counters = ctx.makeBuffer(length: Int(SP_TSDF_COUNT_SLOTS) * 4, label: "tsdf.counters", shared: true)
        dispatchArgs = ctx.makeBuffer(length: 16, label: "tsdf.dispatchArgs")
        let n = TSDFVolume.maxDepthPixels
        frameDepth = ctx.makeBuffer(length: n * 4, label: "tsdf.frameDepth", shared: true)
        frameConf = ctx.makeBuffer(length: n, label: "tsdf.frameConf", shared: true)
        frameEdge = ctx.makeBuffer(length: n, label: "tsdf.frameEdge")
        frameWeight = ctx.makeBuffer(length: n * 4, label: "tsdf.frameWeight")
        edgesPSO = ctx.pipeline("tsdf_edges")
        weightsPSO = ctx.pipeline("tsdf_weights")
        allocPSO = ctx.pipeline("tsdf_alloc")
        touchPSO = ctx.pipeline("tsdf_touch")
        argsPSO = ctx.pipeline("tsdf_dispatch_args")
        integratePSO = ctx.pipeline("tsdf_integrate")
        carvePSO = ctx.pipeline("tsdf_carve")
        reset()
    }

    var memoryMB: Int {
        (keys.length + vals.length + coords.length + voxels.length + lastFrame.length + touched.length) >> 20
    }

    /// Allocated blocks (read after the GPU work that allocated them has completed).
    var blockCount: Int {
        Int(min(counters.contents().load(as: UInt32.self), UInt32(maxBlocks)))
    }

    var overflowCount: Int {
        Int(counters.contents().load(fromByteOffset: Int(SP_TSDF_COUNT_OVERFLOW) * 4, as: UInt32.self))
    }

    /// v8.2: surfel normals turned onto the fused surface by the last carve
    var snappedLast: Int {
        Int(counters.contents().load(fromByteOffset: Int(SP_TSDF_COUNT_SNAPPED) * 4, as: UInt32.self))
    }

    var carvedLast: Int {
        Int(counters.contents().load(fromByteOffset: Int(SP_TSDF_COUNT_CARVED) * 4, as: UInt32.self))
    }

    /// Empty volume. Call only while no GPU work uses it.
    func reset() {
        memset(keys.contents(), 0xFF, keys.length)
        memset(vals.contents(), 0xFF, vals.length)
        memset(voxels.contents(), 0, voxels.length)
        memset(lastFrame.contents(), 0xFF, lastFrame.length)
        memset(counters.contents(), 0, counters.length)
        frameId = 0
        framesIntegrated = 0
    }

    // MARK: - frames

    /// Copies a LiDAR depth map (Float32) and its confidence (UInt8) into the frame buffers. Call only while
    /// no GPU work reads the previous frame (the trainer waits for each integration).
    @discardableResult
    func loadFrame(depth: CVPixelBuffer, confidence: CVPixelBuffer) -> Bool {
        let w = CVPixelBufferGetWidth(depth), h = CVPixelBufferGetHeight(depth)
        guard w > 2, h > 2, w * h <= TSDFVolume.maxDepthPixels,
              CVPixelBufferGetWidth(confidence) == w, CVPixelBufferGetHeight(confidence) == h else { return false }
        CVPixelBufferLockBaseAddress(depth, .readOnly)
        CVPixelBufferLockBaseAddress(confidence, .readOnly)
        defer {
            CVPixelBufferUnlockBaseAddress(depth, .readOnly)
            CVPixelBufferUnlockBaseAddress(confidence, .readOnly)
        }
        guard let dBase = CVPixelBufferGetBaseAddress(depth), let cBase = CVPixelBufferGetBaseAddress(confidence) else {
            return false
        }
        let dRow = CVPixelBufferGetBytesPerRow(depth), cRow = CVPixelBufferGetBytesPerRow(confidence)
        let dDst = frameDepth.contents(), cDst = frameConf.contents()
        for y in 0..<h {
            memcpy(dDst + y * w * 4, dBase + y * dRow, w * 4)
            memcpy(cDst + y * w, cBase + y * cRow, w)
        }
        depthWidth = w
        depthHeight = h
        return true
    }

    /// Same from CPU arrays (self-test).
    @discardableResult
    func loadFrame(depth: [Float], confidence: [UInt8], width w: Int, height h: Int) -> Bool {
        guard w > 2, h > 2, w * h <= TSDFVolume.maxDepthPixels, depth.count >= w * h, confidence.count >= w * h else {
            return false
        }
        depth.withUnsafeBytes { frameDepth.contents().copyMemory(from: $0.baseAddress!, byteCount: w * h * 4) }
        confidence.withUnsafeBytes { frameConf.contents().copyMemory(from: $0.baseAddress!, byteCount: w * h) }
        depthWidth = w
        depthHeight = h
        return true
    }

    private func params(camToWorld c2w: simd_float4x4, depthIntrinsics K: SIMD4<Float>,
                        cfg: SLAMSettings) -> TSDFParams {
        var tp = TSDFParams()
        let (c0, c1, c2) = c2w.rowsWithTranslation
        let (w0, w1, w2) = c2w.inverse.rowsWithTranslation
        tp.c2w0 = c0
        tp.c2w1 = c1
        tp.c2w2 = c2
        tp.w2c0 = w0
        tp.w2c1 = w1
        tp.w2c2 = w2
        tp.depthIntrinsics = K
        tp.depthSize = SIMD2<UInt32>(UInt32(depthWidth), UInt32(depthHeight))
        tp.voxel = max(0.005, cfg.tsdfVoxel)
        tp.trunc = max(2 * tp.voxel, cfg.tsdfTruncation)
        tp.maxWeight = max(1, cfg.tsdfMaxWeight)
        tp.minDepth = cfg.minDepth
        tp.maxDepth = cfg.maxDepth
        tp.edgeJump = cfg.tsdfEdgeJump
        tp.mediumWeight = cfg.tsdfMediumWeight
        tp.lowWeight = cfg.tsdfLowWeight
        tp.hashMask = UInt32(hashSlots - 1)
        tp.maxBlocks = UInt32(maxBlocks)
        tp.frameId = frameId
        tp.maxTouched = UInt32(maxTouched)
        return tp
    }

    /// Fuses the loaded frame. `camToWorld`: OpenCV camera -> world; `depthIntrinsics` at the LiDAR resolution.
    func encodeIntegrate(_ enc: MTLComputeCommandEncoder, camToWorld: simd_float4x4, depthIntrinsics K: SIMD4<Float>,
                         cfg: SLAMSettings) {
        guard depthWidth > 0 else { return }
        frameId = frameId == 0xFFFF_FFFE ? 0 : frameId + 1           // lastFrame starts as 0xFFFFFFFF
        var tp = params(camToWorld: camToWorld, depthIntrinsics: K, cfg: cfg)
        let w = depthWidth, h = depthHeight
        ctx.encodeFill(enc, buffer: counters, offset: Int(SP_TSDF_COUNT_TOUCHED) * 4, value: 0, count: 1)
        enc.setBuffer(frameDepth, offset: 0, index: 0)
        enc.setBuffer(frameEdge, offset: 0, index: 1)
        enc.setBytes(&tp, length: MemoryLayout<TSDFParams>.stride, index: 2)
        enc.dispatch2D(edgesPSO, width: w, height: h)
        enc.setBuffer(frameDepth, offset: 0, index: 0)
        enc.setBuffer(frameConf, offset: 0, index: 1)
        enc.setBuffer(frameEdge, offset: 0, index: 2)
        enc.setBuffer(frameWeight, offset: 0, index: 3)
        enc.setBytes(&tp, length: MemoryLayout<TSDFParams>.stride, index: 4)
        enc.dispatch2D(weightsPSO, width: w, height: h)
        enc.setBuffer(frameDepth, offset: 0, index: 0)
        enc.setBuffer(frameWeight, offset: 0, index: 1)
        enc.setBuffer(keys, offset: 0, index: 2)
        enc.setBuffer(vals, offset: 0, index: 3)
        enc.setBuffer(coords, offset: 0, index: 4)
        enc.setBuffer(counters, offset: 0, index: 5)
        enc.setBytes(&tp, length: MemoryLayout<TSDFParams>.stride, index: 6)
        enc.dispatch2D(allocPSO, width: w, height: h)
        enc.setBuffer(frameDepth, offset: 0, index: 0)
        enc.setBuffer(frameWeight, offset: 0, index: 1)
        enc.setBuffer(keys, offset: 0, index: 2)
        enc.setBuffer(vals, offset: 0, index: 3)
        enc.setBuffer(lastFrame, offset: 0, index: 4)
        enc.setBuffer(touched, offset: 0, index: 5)
        enc.setBuffer(counters, offset: 0, index: 6)
        enc.setBytes(&tp, length: MemoryLayout<TSDFParams>.stride, index: 7)
        enc.dispatch2D(touchPSO, width: w, height: h)
        enc.setBuffer(counters, offset: 0, index: 0)
        enc.setBuffer(dispatchArgs, offset: 0, index: 1)
        enc.setBytes(&tp, length: MemoryLayout<TSDFParams>.stride, index: 2)
        enc.dispatch1D(argsPSO, count: 1)
        enc.setComputePipelineState(integratePSO)
        enc.setBuffer(frameDepth, offset: 0, index: 0)
        enc.setBuffer(frameWeight, offset: 0, index: 1)
        enc.setBuffer(touched, offset: 0, index: 2)
        enc.setBuffer(coords, offset: 0, index: 3)
        enc.setBuffer(voxels, offset: 0, index: 4)
        enc.setBytes(&tp, length: MemoryLayout<TSDFParams>.stride, index: 5)
        enc.dispatchThreadgroups(indirectBuffer: dispatchArgs, indirectBufferOffset: 0,
                                 threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        framesIntegrated += 1
    }

    /// v9 Phase 1: the depth / confidence densify seeds from, from the field right after this frame was fused
    /// (`encodeIntegrate` first, same camera). See `tsdf_fused_depth` in TSDF.metal for the two modes.
    private lazy var fusedDepthPSO = ctx.pipeline("tsdf_fused_depth")
    func encodeFusedDepth(_ enc: MTLComputeCommandEncoder, depth: MTLTexture, confidence: MTLTexture,
                          outDepth: MTLTexture, outConfidence: MTLTexture, camToWorld: simd_float4x4,
                          depthIntrinsics K: SIMD4<Float>, cfg: SLAMSettings) {
        var tp = params(camToWorld: camToWorld, depthIntrinsics: K, cfg: cfg)
        var fp = SIMD4<UInt32>(UInt32(max(1, cfg.fusedSeedMinWeight.rounded())),
                               UInt32(max(0, min(200, cfg.fusedSeedAgree * 1000)).rounded()),
                               cfg.minConfidence, UInt32(max(0, min(2, cfg.fusedSeeding))))
        ctx.encodeFill(enc, buffer: counters, offset: Int(SP_TSDF_COUNT_FILLED) * 4, value: 0, count: 2)
        enc.setTexture(depth, index: 0)
        enc.setTexture(confidence, index: 1)
        enc.setTexture(outDepth, index: 2)
        enc.setTexture(outConfidence, index: 3)
        enc.setBuffer(keys, offset: 0, index: 0)
        enc.setBuffer(vals, offset: 0, index: 1)
        enc.setBuffer(voxels, offset: 0, index: 2)
        enc.setBuffer(counters, offset: 0, index: 3)
        enc.setBytes(&tp, length: MemoryLayout<TSDFParams>.stride, index: 4)
        enc.setBytes(&fp, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 5)
        enc.dispatch2D(fusedDepthPSO, width: depth.width, height: depth.height)
    }

    var filledLast: Int {
        Int(counters.contents().load(fromByteOffset: Int(SP_TSDF_COUNT_FILLED) * 4, as: UInt32.self))
    }

    var fusedLast: Int {
        Int(counters.contents().load(fromByteOffset: Int(SP_TSDF_COUNT_FUSED) * 4, as: UInt32.self))
    }

    /// Removes Gaussians whose centre lies in fused free space (result in `carvedLast` after completion).
    func encodeCarve(_ enc: MTLComputeCommandEncoder, params gaussians: MTLBuffer, count: Int, cfg: SLAMSettings) {
        guard count > 0 else { return }
        var cp = TSDFCarveParams()
        cp.voxel = max(0.005, cfg.tsdfVoxel)
        cp.threshold = cfg.tsdfCarveThreshold
        cp.minWeight = cfg.tsdfCarveWeight
        cp.hashMask = UInt32(hashSlots - 1)
        cp.numGaussians = UInt32(count)
        cp.normalSnapCos = cfg.tsdfNormalSnapDeg > 0 ? cos(min(89, cfg.tsdfNormalSnapDeg) * .pi / 180) : 0
        ctx.encodeFill(enc, buffer: counters, offset: Int(SP_TSDF_COUNT_CARVED) * 4, value: 0, count: 1)
        ctx.encodeFill(enc, buffer: counters, offset: Int(SP_TSDF_COUNT_SNAPPED) * 4, value: 0, count: 1)
        enc.setBuffer(gaussians, offset: 0, index: 0)
        enc.setBuffer(keys, offset: 0, index: 1)
        enc.setBuffer(vals, offset: 0, index: 2)
        enc.setBuffer(voxels, offset: 0, index: 3)
        enc.setBuffer(counters, offset: 0, index: 4)
        enc.setBytes(&cp, length: MemoryLayout<TSDFCarveParams>.stride, index: 5)
        enc.dispatch1D(carvePSO, count: count)
    }
}
