import Foundation
import Metal
import simd

/// Compares the displayed, posed Gaussian render (including formation tint) with this same AR camera frame.
/// A spatially sampled live-view diagnostic. Only aggregate statistics leave the GPU.
final class LiveRenderQuality {
    struct Snapshot {
        var samples = 0
        var timestamp = 0.0
        var coverage = 0.0
        var coveredRGBMAE: Double?
        var coveredPSNRdB: Double?
        var edgeGradientMAE: Double?
        var coveredPoints = 0
        var edgePoints = 0
    }

    static func enabled(device: MTLDevice, library: MTLLibrary) -> LiveRenderQuality? {
        let p = ProcessInfo.processInfo
        guard p.arguments.contains("-sample-render-quality") else { return nil }
        return LiveRenderQuality(device: device, library: library)
    }

    private let pipeline: MTLComputePipelineState
    private let readback: MTLBuffer
    private let lock = NSLock()
    private var current = Snapshot()
    private var generation: UInt = 0
    private var inFlight = false
    private var lastSample = -Double.infinity
    private var previous: (time: Double, position: SIMD3<Float>, orientation: simd_quatf)?
    private var quietSince = 0.0

    private init?(device: MTLDevice, library: MTLLibrary) {
        guard let fn = library.makeFunction(name: "render_quality"),
              let pipeline = try? device.makeComputePipelineState(function: fn),
              let buffer = device.makeBuffer(length: 12 * 12 * 32, options: .storageModeShared) else { return nil }
        self.pipeline = pipeline
        self.readback = buffer
        buffer.label = "Live appearance statistics"
    }

    var snapshot: Snapshot { lock.withLock { current } }

    func reset() {
        lock.withLock {
            generation &+= 1
            current = Snapshot()
            previous = nil
            lastSample = -.infinity
        }
    }

    /// Called on each normally tracked pure-render frame, before allocating any diagnostic camera textures.
    func shouldSample(timestamp: TimeInterval, pose: simd_float4x4) -> Bool {
        let thermal = ProcessInfo.processInfo.thermalState
        guard timestamp.isFinite, thermal == .nominal || thermal == .fair else { return false }
        let t = pose.columns.3
        let p = SIMD3(t.x, t.y, t.z)
        let orientation = simd_quatf(pose)
        return lock.withLock {
            let old = previous
            guard old?.time != timestamp else { return false }
            previous = (timestamp, p, orientation)
            if let old {
                let dt = Float(timestamp - old.time)
                let dot = abs(simd_dot(orientation.vector, old.orientation.vector))
                if dt <= 0 || dt > 0.35 || simd_distance(old.position, p) > 0.5 * dt || dot < cos(0.6 * dt) {
                    quietSince = timestamp
                    if dt < 0 { lastSample = -.infinity }
                }
            } else {
                quietSince = timestamp
            }
            guard !inFlight, timestamp - quietSince >= 0.15, timestamp - lastSample >= 2 else { return false }
            lastSample = timestamp
            return true
        }
    }

    func encode(_ cb: MTLCommandBuffer, splat: MTLTexture, cameraY: MTLTexture, cameraCbCr: MTLTexture,
                crop: SIMD4<Float>, timestamp: TimeInterval) {
        guard crop.x >= 0, crop.y >= 0, crop.z > 0, crop.w > 0,
              crop.x + crop.z <= 1.00001, crop.y + crop.w <= 1.00001,
              cameraY.pixelFormat == .r8Unorm, cameraCbCr.pixelFormat == .rg8Unorm,
              splat.pixelFormat == .rgba16Float else { return }
        let size = SIMD2(crop.z * Float(cameraY.width), crop.w * Float(cameraY.height))
        let scale = 96 / max(size.x, size.y)
        var grid = SIMD2(UInt32(max(1, (size.x * scale).rounded())), UInt32(max(1, (size.y * scale).rounded())))
        let groups = MTLSize(width: (Int(grid.x) + 7) / 8, height: (Int(grid.y) + 7) / 8, depth: 1)
        let token: UInt? = lock.withLock {
            guard !inFlight else { return nil }
            inFlight = true
            return generation
        }
        guard let token else { return }
        guard let encoder = cb.makeComputeCommandEncoder() else {
            lock.withLock { inFlight = false }
            return
        }
        var rect = crop
        encoder.label = "Live appearance sample"
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(splat, index: 0)
        encoder.setTexture(cameraY, index: 1)
        encoder.setTexture(cameraCbCr, index: 2)
        encoder.setBytes(&rect, length: MemoryLayout.size(ofValue: rect), index: 0)
        encoder.setBytes(&grid, length: MemoryLayout.size(ofValue: grid), index: 1)
        encoder.setBuffer(readback, offset: 0, index: 2)
        encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        encoder.endEncoding()
        cb.addCompletedHandler { buffer in
            defer { self.lock.withLock { self.inFlight = false } }
            guard buffer.status == .completed else { return }
            let rows = self.readback.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            var color = SIMD4<Double>.zero
            var edge = SIMD2<Double>.zero
            for i in 0..<(groups.width * groups.height) {
                color += SIMD4<Double>(rows[2 * i])
                let e = rows[2 * i + 1]
                edge += SIMD2(Double(e.x), Double(e.y))
            }
            guard color.x > 0 else { return }
            self.lock.withLock {
                guard token == self.generation else { return }
                var result = Snapshot()
                result.samples = self.current.samples + 1
                result.timestamp = timestamp
                result.coverage = color.y / color.x
                result.coveredPoints = Int(color.y)
                result.edgePoints = Int(edge.x)
                if color.y > 0 {
                    result.coveredRGBMAE = color.z / color.y
                    // 120 dB represents identical values within numerical precision and stays JSON-safe.
                    result.coveredPSNRdB = -10 * log10(max(color.w / color.y, 1.0e-12))
                }
                if edge.x > 0 { result.edgeGradientMAE = edge.y / edge.x }
                self.current = result
            }
        }
    }
}
