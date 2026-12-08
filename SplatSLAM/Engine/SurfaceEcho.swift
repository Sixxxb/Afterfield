import Foundation
import CoreVideo
import simd

struct SurfaceEcho {
    let center: SIMD3<Float>
    let startedAt: Double
}

struct SurfaceMeasurement {
    let position: SIMD3<Float>
    let depth: Float

    static func measuredDepth(uv: SIMD2<Float>, map: CVPixelBuffer, confidence: CVPixelBuffer) -> Float? {
        let w = CVPixelBufferGetWidth(map), h = CVPixelBufferGetHeight(map)
        guard uv.x > 0, uv.x < 1, uv.y > 0, uv.y < 1,
              CVPixelBufferGetPixelFormatType(map) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8,
              CVPixelBufferGetWidth(confidence) == w, CVPixelBufferGetHeight(confidence) == h else { return nil }
        let x = Int(uv.x * Float(w)), y = Int(uv.y * Float(h))
        guard x > 0, y > 0, x < w - 1, y < h - 1,
              CVPixelBufferLockBaseAddress(map, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard CVPixelBufferLockBaseAddress(confidence, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(confidence, .readOnly) }
        guard let z = CVPixelBufferGetBaseAddress(map)?.assumingMemoryBound(to: Float.self),
              let c = CVPixelBufferGetBaseAddress(confidence)?.assumingMemoryBound(to: UInt8.self) else { return nil }
        let zs = CVPixelBufferGetBytesPerRow(map) / MemoryLayout<Float>.stride
        let cs = CVPixelBufferGetBytesPerRow(confidence)
        let center = z[y * zs + x]
        guard (0.2...6).contains(center), c[y * cs + x] > 0 else { return nil }
        var samples = [Float]()
        for j in (y - 1)...(y + 1) {
            for i in (x - 1)...(x + 1) where c[j * cs + i] > 0 {
                let value = z[j * zs + i]
                if abs(value - center) < 0.02 + 0.02 * center { samples.append(value) }
            }
        }
        guard samples.count >= 5 else { return nil }
        samples.sort()
        return samples[samples.count / 2]
    }
}

/// Shallow references to raw LiDAR keyframe copies. RGB/ARFrames are never retained here.
struct EchoObservation {
    let id: Int
    var transform: simd_float4x4
    let k: Intrinsics
    let depth: CVPixelBuffer
    let confidence: CVPixelBuffer

    func sightline(to world: SIMD3<Float>) -> SIMD3<Float>? {
        let camera = CameraPose(arkitTransform: transform)
        let p = camera.worldToCam * SIMD4(world, 1)
        guard p.z > 0.19 else { return nil }
        let uv = SIMD2((k.fx * p.x / p.z + k.cx + 0.5) / Float(k.width),
                       (k.fy * p.y / p.z + k.cy + 0.5) / Float(k.height))
        guard let measured = SurfaceMeasurement.measuredDepth(uv: uv, map: depth, confidence: confidence),
              abs(measured - p.z) <= 0.025 + 0.015 * p.z else { return nil }
        return simd_normalize(camera.position - world)
    }

    static func distinctViews(of world: SIMD3<Float>, in observations: [EchoObservation]) -> Int {
        var rays = [SIMD3<Float>]()
        let minParallaxCos: Float = 0.9902681 // 8 degrees
        for view in observations.reversed() {
            if let ray = view.sightline(to: world), rays.allSatisfy({ simd_dot($0, ray) < minParallaxCos }) {
                rays.append(ray)
                if rays.count == 3 { break }
            }
        }
        return rays.count
    }
}

/// A small cone around a touch ray in a virtual review camera.
struct SurfacePickRay {
    let origin: SIMD3<Float>
    let direction: SIMD3<Float>
    let angularRadius: Float

    init(camera: CameraPose, intrinsics k: Intrinsics, pixel: SIMD2<Float>, radiusPixels: Float) {
        let local = SIMD3((pixel.x - k.cx) / k.fx, (pixel.y - k.cy) / k.fy, 1)
        origin = camera.position
        direction = simd_normalize(camera.camToWorld.rotation3x3 * local)
        angularRadius = radiusPixels / min(k.fx, k.fy)
    }
}

extension EchoObservation {
    /// Search only on a review long press. The retained LiDAR views already belong to this map.
    /// Choose the frontmost measured surface under the virtual camera's touch, including off-center views.
    func nearestHit(on ray: SurfacePickRay, before limit: Float) -> (position: SIMD3<Float>, distance: Float)? {
        let w = CVPixelBufferGetWidth(depth), h = CVPixelBufferGetHeight(depth)
        guard w > 0, h > 0, CVPixelBufferGetWidth(confidence) == w, CVPixelBufferGetHeight(confidence) == h,
              CVPixelBufferGetPixelFormatType(depth) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8,
              CVPixelBufferLockBaseAddress(depth, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(depth, .readOnly) }
        guard CVPixelBufferLockBaseAddress(confidence, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(confidence, .readOnly) }
        guard let z = CVPixelBufferGetBaseAddress(depth)?.assumingMemoryBound(to: Float.self),
              let c = CVPixelBufferGetBaseAddress(confidence)?.assumingMemoryBound(to: UInt8.self) else { return nil }
        let camera = CameraPose(arkitTransform: transform)
        let m = camera.worldToCam
        let origin = (m * SIMD4(ray.origin, 1))
        let eye = SIMD3(origin.x, origin.y, origin.z)
        let axis = m.rotation3x3 * ray.direction
        let k = self.k.scaled(toWidth: w, height: h)
        let invFx = 1 / k.fx, invFy = 1 / k.fy
        let zStride = CVPixelBufferGetBytesPerRow(depth) / MemoryLayout<Float>.stride
        let cStride = CVPixelBufferGetBytesPerRow(confidence)
        let aperture2 = ray.angularRadius * ray.angularRadius
        var best = limit
        var localPoint: SIMD3<Float>?
        for y in stride(from: 0, to: h, by: 2) {
            let ny = (Float(y) - k.cy) * invFy
            for x in stride(from: 0, to: w, by: 2) where c[y * cStride + x] > 0 {
                let d = z[y * zStride + x]
                guard d > 0.2, d < 6 else { continue }
                let p = SIMD3((Float(x) - k.cx) * invFx * d, ny * d, d)
                let offset = p - eye
                let along = simd_dot(offset, axis)
                guard along > 0.05, along < best,
                      simd_length_squared(offset - along * axis) <= along * along * aperture2 else { continue }
                best = along
                localPoint = p
            }
        }
        guard let localPoint else { return nil }
        let world = camera.camToWorld * SIMD4(localPoint, 1)
        return (SIMD3(world.x, world.y, world.z), best)
    }
}
