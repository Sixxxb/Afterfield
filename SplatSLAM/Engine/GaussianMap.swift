import Foundation
import Metal
import simd

/// GPU-resident Gaussian map. Parameters and Adam moments are double-buffered so that the
/// trainer can compact (prune) into the other copy while the display may still be reading the
/// current one. Only the trainer thread mutates the map; the display takes `snapshot()`.
final class GaussianMap {
    let capacity: Int
    /// v8.3: per-surfel 4x4 textures were removed from the app. The texture buffers below are 1-surfel
    /// placeholders kept only so the shared kernels still have something bound; every reader is gated by
    /// cam.useTex / DisplayFragParams.useTex = 0 and the writers (densify, detail seeds, compaction) no longer touch them.
    let hasTextures = false
    private(set) var params: [MTLBuffer]
    private(set) var adamM: [MTLBuffer]
    private(set) var adamV: [MTLBuffer]
    /// v7.0 GStex: double-buffered per-surfel 4x4 residual RGB textures (48 floats = 192 B per surfel) + Adam moments
    private(set) var texParams: [MTLBuffer]
    private(set) var texM: [MTLBuffer]
    private(set) var texV: [MTLBuffer]
    let keepFlags: MTLBuffer
    let keepIndex: MTLBuffer

    private var current = 0
    private var countValue = 0
    /// v8.1: bumped whenever existing indices or positions change wholesale (compaction, reset, shrink,
    /// anchor corrections). Appending Gaussians and ordinary Adam steps keep it. The display uses it to
    /// invalidate its reused sort order and its chunk bounds.
    private var geometryVersionValue = 0
    private let lock = NSLock()

    init(ctx: MetalContext, capacity: Int) {
        self.capacity = capacity
        let bytes = capacity * MemoryLayout<GaussianParams>.stride
        let texBytes = Int(SP_TEX_FLOATS) * 4   // v8.3: placeholder (was capacity x 192 B, x6 buffers)
        // Untracked: the display reads params/texParams while training updates them (see MetalContext.makeBuffer).
        params = (0..<2).map {
            ctx.makeBuffer(length: bytes, label: "gaussians.params\($0)", shared: true, untracked: true)
        }
        adamM = (0..<2).map { ctx.makeBuffer(length: bytes, label: "gaussians.adamM\($0)") }
        adamV = (0..<2).map { ctx.makeBuffer(length: bytes, label: "gaussians.adamV\($0)") }
        texParams = (0..<2).map {
            ctx.makeBuffer(length: texBytes, label: "gaussians.texParams\($0)", shared: false, untracked: true)
        }
        texM = (0..<2).map { ctx.makeBuffer(length: texBytes, label: "gaussians.texM\($0)") }
        texV = (0..<2).map { ctx.makeBuffer(length: texBytes, label: "gaussians.texV\($0)") }
        keepFlags = ctx.makeBuffer(length: capacity * 4, label: "gaussians.keep")
        keepIndex = ctx.makeBuffer(length: capacity * 4, label: "gaussians.keepIndex")
    }

    // MARK: trainer-thread accessors
    var count: Int { lock.lock(); defer { lock.unlock() }; return countValue }
    var currentParams: MTLBuffer { lock.lock(); defer { lock.unlock() }; return params[current] }
    var currentM: MTLBuffer { lock.lock(); defer { lock.unlock() }; return adamM[current] }
    var currentV: MTLBuffer { lock.lock(); defer { lock.unlock() }; return adamV[current] }
    var currentTex: MTLBuffer { lock.lock(); defer { lock.unlock() }; return texParams[current] }
    var currentTexM: MTLBuffer { lock.lock(); defer { lock.unlock() }; return texM[current] }
    var currentTexV: MTLBuffer { lock.lock(); defer { lock.unlock() }; return texV[current] }
    var otherIndex: Int { lock.lock(); defer { lock.unlock() }; return 1 - current }

    /// v9 experiment: degree-1 SH colour buffers (SP_SH_FLOATS per Gaussian, double-buffered like params), nil = off.
    private(set) var shP: [MTLBuffer] = []
    private(set) var shM: [MTLBuffer] = []
    private(set) var shV: [MTLBuffer] = []
    func enableSH(ctx: MetalContext) {
        guard shP.isEmpty else { return }
        let bytes = capacity * Int(SP_SH_FLOATS) * 4
        shP = (0..<2).map { ctx.makeBuffer(length: bytes, label: "gaussians.sh\($0)") }
        shM = (0..<2).map { ctx.makeBuffer(length: bytes, label: "gaussians.shM\($0)") }
        shV = (0..<2).map { ctx.makeBuffer(length: bytes, label: "gaussians.shV\($0)") }
    }
    var currentSH: (p: MTLBuffer, m: MTLBuffer, v: MTLBuffer)? {
        lock.lock(); defer { lock.unlock() }
        return shP.isEmpty ? nil : (shP[current], shM[current], shV[current])
    }

    func setCount(_ n: Int) {
        lock.lock()
        let clamped = max(0, min(n, capacity))
        if clamped < countValue { geometryVersionValue += 1 }
        countValue = clamped
        lock.unlock()
    }

    /// v8.1: call after an in-place pass that moves many Gaussians (e.g. anchor corrections).
    func noteGeometryMoved() {
        lock.lock()
        geometryVersionValue += 1
        lock.unlock()
    }

    var geometryVersion: Int { lock.lock(); defer { lock.unlock() }; return geometryVersionValue }

    /// Called after compaction wrote the survivors into the other buffer set.
    func swapAfterCompaction(newCount: Int) {
        lock.lock()
        current = 1 - current
        countValue = max(0, min(newCount, capacity))
        geometryVersionValue += 1
        lock.unlock()
    }

    /// Consistent (params, texParams, count) triple for the display thread.
    func snapshot() -> (params: MTLBuffer, tex: MTLBuffer, count: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (params[current], texParams[current], countValue)
    }

    /// v8.1: the snapshot plus the geometry version it belongs to, read under one lock.
    func versionedSnapshot() -> (params: MTLBuffer, tex: MTLBuffer, count: Int, version: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (params[current], texParams[current], countValue, geometryVersionValue)
    }

    /// Copies the live parameters to CPU memory (params buffers are shared storage).
    func copyParameters() -> [GaussianParams] {
        let (buffer, _, n) = snapshot()
        guard n > 0 else { return [] }
        let ptr = buffer.contents().bindMemory(to: GaussianParams.self, capacity: n)
        return Array(UnsafeBufferPointer(start: ptr, count: n))
    }
}

enum PLYExporter {
    /// Standard 3DGS PLY (SH degree 0). Coordinates are ARKit world metres, +y up.
    static func write(_ gaussians: [GaussianParams], to url: URL) throws {
        let names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                     "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        var header = "ply\nformat binary_little_endian 1.0\nelement vertex \(gaussians.count)\n"
        for n in names { header += "property float \(n)\n" }
        header += "end_header\n"
        var floats = [Float]()
        floats.reserveCapacity(gaussians.count * names.count)
        let c0: Float = 0.28209479177387814
        for g in gaussians {
            var q = g.rotation
            let qn = simd_length(q)
            q = qn > 1e-8 ? q / qn : SIMD4<Float>(1, 0, 0, 0)
            floats.append(g.posOpacity.x)
            floats.append(g.posOpacity.y)
            floats.append(g.posOpacity.z)
            floats.append(0)
            floats.append(0)
            floats.append(0)
            floats.append((g.color.x - 0.5) / c0)
            floats.append((g.color.y - 0.5) / c0)
            floats.append((g.color.z - 0.5) / c0)
            floats.append(g.posOpacity.w)
            floats.append(g.scaleOwner.x)
            floats.append(g.scaleOwner.y)
            floats.append(g.scaleOwner.z)
            floats.append(q.x)
            floats.append(q.y)
            floats.append(q.z)
            floats.append(q.w)
        }
        var data = Data(header.utf8)
        floats.withUnsafeBufferPointer { data.append(Data(buffer: $0)) }
        try data.write(to: url, options: .atomic)
    }
}
