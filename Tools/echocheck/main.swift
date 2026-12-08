import CoreVideo
import Foundation
import simd

// Odd dimensions and padded rows exercise the same stride handling as live CVPixelBuffers.
let width = 37, height = 27
let k = Intrinsics(fx: 120, fy: 112, cx: 64.5, cy: 61.5, width: width * 4, height: height * 4)

func pixelBuffer<T>(_ format: OSType, _ pixel: (Int, Int) -> T) -> CVPixelBuffer {
    var optional: CVPixelBuffer?
    let attributes = [kCVPixelBufferBytesPerRowAlignmentKey: 64] as CFDictionary
    precondition(CVPixelBufferCreate(nil, width, height, format, attributes, &optional) == kCVReturnSuccess)
    let result = optional!
    precondition(CVPixelBufferLockBaseAddress(result, []) == kCVReturnSuccess)
    defer { CVPixelBufferUnlockBaseAddress(result, []) }
    let base = CVPixelBufferGetBaseAddress(result)!
    for y in 0..<height {
        let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(result)).assumingMemoryBound(to: T.self)
        for x in 0..<width { row[x] = pixel(x, y) }
    }
    return result
}

func transform(x: Float = 0, tilt: Float = 0, roll: Float = 0) -> simd_float4x4 {
    let pitch = simd_quatf(angle: tilt, axis: SIMD3(1, 0, 0))
    let twist = simd_quatf(angle: roll, axis: SIMD3(0, 0, 1))
    var result = simd_float4x4(pitch * twist)
    result.columns.3 = SIMD4(x, 0, 0, 1)
    return result
}

let good = pixelBuffer(kCVPixelFormatType_OneComponent8) { _, _ in UInt8(2) }

// Render a front wall at world z = -2 analytically, with optional foreground/hidden background.
func wall(_ id: Int, _ pose: simd_float4x4, at z: Float = -2, confidence: CVPixelBuffer = good) -> EchoObservation {
    let depth = pixelBuffer(kCVPixelFormatType_DepthFloat32) { x, y -> Float in
        let u = (Float(x) + 0.5) * 4 - 0.5
        let v = (Float(y) + 0.5) * 4 - 0.5
        let ray = pose * SIMD4((u - k.cx) / k.fx, -(v - k.cy) / k.fy, -1, 0)
        return (z - pose.columns.3.z) / ray.z
    }
    return EchoObservation(id: id, transform: pose, k: k, depth: depth, confidence: confidence)
}

let subject = SIMD3<Float>(0.05, 0.08, -2)
let center = wall(0, transform())
let rotated = wall(1, transform(tilt: 0.12, roll: -0.35))
let close = wall(2, transform(x: 0.10))
let left = wall(3, transform(x: -0.40, tilt: 0.08))
let right = wall(4, transform(x: 0.40, roll: 0.1))
let hidden = wall(5, transform(x: 0.8), at: -1.3)
let behindSurface = wall(6, transform(x: -0.7), at: -2.6)
let weak = wall(7, transform(x: 0.5), confidence: pixelBuffer(kCVPixelFormatType_OneComponent8) { _, _ in UInt8(0) })
func views(_ list: [EchoObservation]) -> Int { EchoObservation.distinctViews(of: subject, in: list) }
precondition(views([]) == 0 && views([center, center, rotated, close]) == 1)
precondition(views([center, left, hidden, behindSurface, weak]) == 2)
precondition(views([center, left, right, left]) == 3)
precondition(hidden.sightline(to: subject) == nil && behindSurface.sightline(to: subject) == nil)
precondition(center.sightline(to: SIMD3(5, 0, -2)) == nil && center.sightline(to: SIMD3(0, 0, 2)) == nil)

// Only one off-centre patch returns valid depth. Roll, tilt, principal point, handedness and
// RGB-to-depth scaling must all agree to land on this 3x3 region.
let px = 26, py = 8
let uv = SIMD2((Float(px) + 0.5) / Float(width), (Float(py) + 0.5) / Float(height))
let pose = transform(x: 0.28, tilt: 0.2, roll: -0.42)
let d: Float = 1.7
let sensorX = (uv.x * Float(k.width) - 0.5 - k.cx) * d / k.fx
let sensorY = (uv.y * Float(k.height) - 0.5 - k.cy) * d / k.fy
let world = pose * SIMD4(sensorX, -sensorY, -d, 1)
let point = SIMD3(world.x, world.y, world.z)
let patch = pixelBuffer(kCVPixelFormatType_DepthFloat32) { x, y in
    abs(px - x) <= 1 && abs(py - y) <= 1 ? d : Float.nan
}
let tilted = EchoObservation(id: 8, transform: pose, k: k, depth: patch, confidence: good)
let direction = simd_normalize(pose.translation - point)
precondition(simd_distance(tilted.sightline(to: point)!, direction) < 0.00001)
precondition(SurfaceMeasurement.measuredDepth(uv: uv, map: patch, confidence: good) == d)
let hole = pixelBuffer(kCVPixelFormatType_OneComponent8) { x, y in x == px && y == py ? UInt8(0) : 2 }
precondition(SurfaceMeasurement.measuredDepth(uv: uv, map: patch, confidence: hole) == nil)
let ambiguous = pixelBuffer(kCVPixelFormatType_DepthFloat32) { x, y in x >= px && y >= py ? d : d + 0.5 }
precondition(SurfaceMeasurement.measuredDepth(uv: uv, map: ambiguous, confidence: good) == nil)
print("Echo passed distinct viewpoints, rotation, occlusion, missing surfaces, confidence, and tilted off-center projection.")

// A review tap belongs to the virtual camera. Check an off-center ray from a translated eye,
// the nearest measured layer, its limit, and a weak-confidence miss.
let pickView = CameraPose(arkitTransform: transform(x: 0.18, tilt: 0.11, roll: -0.1))
let aim = SIMD3<Float>(0.20, 0.09, -2)
let projected = pickView.worldToCam * SIMD4(aim, 1)
let at = SIMD2(k.fx * projected.x / projected.z + k.cx, k.fy * projected.y / projected.z + k.cy)
let pick = SurfacePickRay(camera: pickView, intrinsics: k, pixel: at, radiusPixels: 5)
let farHit = center.nearestHit(on: pick, before: .infinity)!
precondition(abs(farHit.position.z + 2) < 0.0001 && simd_distance(aim, farHit.position) < 0.1)
let nearHit = hidden.nearestHit(on: pick, before: farHit.distance)!
precondition(abs(nearHit.position.z + 1.3) < 0.0001 && nearHit.distance < farHit.distance)
precondition(center.nearestHit(on: pick, before: nearHit.distance) == nil)
precondition(weak.nearestHit(on: pick, before: .infinity) == nil)
print("Review vortex picks the nearest measured surface from the virtual camera.")
