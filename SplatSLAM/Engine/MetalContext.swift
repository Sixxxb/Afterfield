import Foundation
import Metal

/// Device, queues, default library and a cache of compute pipelines.
final class MetalContext {
    let device: MTLDevice
    let library: MTLLibrary
    let trainQueue: MTLCommandQueue
    let displayQueue: MTLCommandQueue
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let lock = NSLock()

    static let computeFunctions = [
        "fill_uint", "scan_reduce", "scan_partials", "scan_downsweep",
        "radix_histogram", "radix_scan_hist", "radix_scatter",
        "tile_depth_max", "preprocess_forward", "duplicate_keys", "identify_ranges",
        "render_forward", "render_backward", "compute_loss", "backward_adam", "write_preview",
        "ingest_keyframe", "densify_from_depth", "voxel_rebuild", "prune_flags", "compact_scatter",
        "apply_corrections", "display_preprocess", "make_draw_args",
        "make_dispatch_args", "copy_uint", "display_chunk_bounds", "display_chunk_cull",
    ]

    init?() {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        // SIMD-group reductions need Apple7 (A14) or newer — every LiDAR iPhone qualifies.
        guard device.supportsFamily(.apple7) else { return nil }
        // v9: Tools/replay (macOS CLI) has no app bundle; it points AFTERFIELD_METALLIB at its metallib.
        let libPath = ProcessInfo.processInfo.environment["AFTERFIELD_METALLIB"]
        guard let library = libPath.flatMap({ try? device.makeLibrary(URL: URL(fileURLWithPath: $0)) })
                ?? device.makeDefaultLibrary(),
              let trainQueue = device.makeCommandQueue(),
              let displayQueue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.library = library
        self.trainQueue = trainQueue
        self.displayQueue = displayQueue
        trainQueue.label = "SplatSLAM.train"
        displayQueue.label = "SplatSLAM.display"
        for name in MetalContext.computeFunctions {
            let p = pipeline(name)
            // The scan / sort / raster kernels assume 32-wide SIMD-groups (true on all Apple GPUs).
            precondition(p.threadExecutionWidth == 32, "Unexpected SIMD width \(p.threadExecutionWidth)")
            precondition(p.maxTotalThreadsPerThreadgroup >= 256, "\(name): max threads \(p.maxTotalThreadsPerThreadgroup)")
        }
    }

    func pipeline(_ name: String) -> MTLComputePipelineState {
        lock.lock()
        defer { lock.unlock() }
        if let p = pipelines[name] { return p }
        guard let fn = library.makeFunction(name: name) else { fatalError("Missing Metal function \(name)") }
        do {
            let p = try device.makeComputePipelineState(function: fn)
            pipelines[name] = p
            return p
        } catch {
            fatalError("Failed to build pipeline \(name): \(error)")
        }
    }

    /// `untracked`: no automatic hazard tracking. Used for the few resources the trainer and the
    /// display share (Gaussian parameters, training preview) so the display queue never waits for
    /// a training command buffer; a frame may see a few half-updated Gaussians, which is harmless.
    func makeBuffer(length: Int, label: String, shared: Bool = false, untracked: Bool = false) -> MTLBuffer {
        var options: MTLResourceOptions = shared ? .storageModeShared : .storageModePrivate
        if untracked { options.insert(.hazardTrackingModeUntracked) }
        guard let b = device.makeBuffer(length: max(length, 16), options: options) else {
            fatalError("Could not allocate \(length) bytes for \(label)")
        }
        b.label = label
        return b
    }

    func makeTexture(_ format: MTLPixelFormat, width: Int, height: Int,
                     usage: MTLTextureUsage, label: String, privateStorage: Bool = true,
                     untracked: Bool = false) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        d.usage = usage
        d.storageMode = privateStorage ? .private : .shared
        if untracked { d.hazardTrackingMode = .untracked }
        guard let t = device.makeTexture(descriptor: d) else { fatalError("Could not allocate texture \(label)") }
        t.label = label
        return t
    }

    /// Writes `value` into `count` consecutive uints of `buffer` starting at byte `offset`.
    func encodeFill(_ enc: MTLComputeCommandEncoder, buffer: MTLBuffer, offset: Int = 0, value: UInt32, count: Int) {
        guard count > 0 else { return }
        enc.setBuffer(buffer, offset: offset, index: 0)
        enc.setValue(value, index: 1)
        enc.setValue(UInt32(count), index: 2)
        enc.dispatch1D(pipeline("fill_uint"), count: count)
    }

    /// Kernels read element counts through `device const uint*` (never `constant`, which the GPU
    /// may preload before an earlier dispatch has written the value). A CPU-side count is first
    /// stored into `scratch` by a one-thread fill so it stays ordered with the other dispatches.
    /// Call this *before* binding the kernel's other arguments.
    func resolveCount(_ enc: MTLComputeCommandEncoder, _ c: CountSource, scratch: MTLBuffer) -> (MTLBuffer, Int) {
        switch c {
        case .gpu(let buffer, let offset):
            return (buffer, offset)
        case .cpu(let n):
            encodeFill(enc, buffer: scratch, value: n, count: 1)
            return (scratch, 0)
        }
    }
}

/// Where a kernel reads an element count from: a CPU value or a GPU buffer slot.
enum CountSource {
    case cpu(UInt32)
    case gpu(MTLBuffer, Int)   // buffer, byte offset
}

extension MTLComputeCommandEncoder {
    func setValue<T>(_ value: T, index: Int) {
        var v = value
        setBytes(&v, length: MemoryLayout<T>.stride, index: index)
    }

    /// One thread per element, non-uniform threadgroups.
    func dispatch1D(_ pso: MTLComputePipelineState, count: Int, threadsPerGroup: Int = 256) {
        guard count > 0 else { return }
        setComputePipelineState(pso)
        let w = min(threadsPerGroup, pso.maxTotalThreadsPerThreadgroup)
        dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
    }

    func dispatch2D(_ pso: MTLComputePipelineState, width: Int, height: Int) {
        guard width > 0, height > 0 else { return }
        setComputePipelineState(pso)
        dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
    }

    /// Fixed number of full threadgroups (kernels that use threadgroup barriers / SIMD scans).
    func dispatchGroups(_ pso: MTLComputePipelineState, groups: Int, threads: Int) {
        guard groups > 0 else { return }
        setComputePipelineState(pso)
        dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    func dispatchTiles(_ pso: MTLComputePipelineState, tilesX: Int, tilesY: Int) {
        guard tilesX > 0, tilesY > 0 else { return }
        setComputePipelineState(pso)
        dispatchThreadgroups(MTLSize(width: tilesX, height: tilesY, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: Int(SP_TILE), height: Int(SP_TILE), depth: 1))
    }
}
