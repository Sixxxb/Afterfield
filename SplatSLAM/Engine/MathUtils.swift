import Foundation
import simd
import CoreGraphics

/// ARKit camera space (x right, y up, z backwards) -> OpenCV camera space (x right, y down, z forward).
let kFlipYZ = simd_float4x4(diagonal: SIMD4<Float>(1, -1, -1, 1))

extension simd_float4x4 {
    var translation: SIMD3<Float> { SIMD3<Float>(columns.3.x, columns.3.y, columns.3.z) }

    var rotation3x3: simd_float3x3 {
        simd_float3x3(SIMD3<Float>(columns.0.x, columns.0.y, columns.0.z),
                      SIMD3<Float>(columns.1.x, columns.1.y, columns.1.z),
                      SIMD3<Float>(columns.2.x, columns.2.y, columns.2.z))
    }

    /// Rows 0...2 of the upper 3x4 block, translation stored in `.w` (layout used by the shaders).
    var rowsWithTranslation: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) {
        let r0 = SIMD4<Float>(columns.0.x, columns.1.x, columns.2.x, columns.3.x)
        let r1 = SIMD4<Float>(columns.0.y, columns.1.y, columns.2.y, columns.3.y)
        let r2 = SIMD4<Float>(columns.0.z, columns.1.z, columns.2.z, columns.3.z)
        return (r0, r1, r2)
    }

    /// Rotation as quaternion stored (w, x, y, z) like the shaders / 3DGS PLY.
    var quaternionWXYZ: SIMD4<Float> {
        let q = simd_quatf(rotation3x3)
        return SIMD4<Float>(q.real, q.imag.x, q.imag.y, q.imag.z)
    }

    /// Rotation angle (radians) of the upper 3x3 block.
    var rotationAngle: Float {
        let tr = columns.0.x + columns.1.y + columns.2.z
        return acos(max(-1, min(1, (tr - 1) * 0.5)))
    }
}

/// Pinhole intrinsics, OpenCV convention with pixel centres at integer coordinates.
struct Intrinsics {
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
    var width: Int
    var height: Int

    init(fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int) {
        self.fx = fx; self.fy = fy; self.cx = cx; self.cy = cy
        self.width = width; self.height = height
    }

    /// ARKit's `ARCamera.intrinsics` (column-major K) for `ARCamera.imageResolution`.
    init(arIntrinsics K: simd_float3x3, resolution: CGSize) {
        fx = K[0][0]
        fy = K[1][1]
        cx = K[2][0]
        cy = K[2][1]
        width = Int(resolution.width.rounded())
        height = Int(resolution.height.rounded())
    }

    func scaled(toWidth w: Int, height h: Int) -> Intrinsics {
        let sx = Float(w) / Float(width)
        let sy = Float(h) / Float(height)
        return Intrinsics(fx: fx * sx, fy: fy * sy,
                          cx: (cx + 0.5) * sx - 0.5, cy: (cy + 0.5) * sy - 0.5,
                          width: w, height: h)
    }

    /// 1.3 x tan(half field of view), the EWA Jacobian clamp used by 3DGS.
    var limX: Float { 1.3 * max(cx + 0.5, Float(width) - 0.5 - cx) / fx }
    var limY: Float { 1.3 * max(cy + 0.5, Float(height) - 0.5 - cy) / fy }

    var packed: SIMD4<Float> { SIMD4<Float>(fx, fy, cx, cy) }
}

/// Camera pose in OpenCV convention, built from ARKit's camera transform.
struct CameraPose {
    /// camera (OpenCV) -> world
    var camToWorld: simd_float4x4

    init(arkitTransform: simd_float4x4) {
        camToWorld = arkitTransform * kFlipYZ
    }

    init(camToWorld: simd_float4x4) {
        self.camToWorld = camToWorld
    }

    var worldToCam: simd_float4x4 { camToWorld.inverse }
    var position: SIMD3<Float> { camToWorld.translation }
}

/// Orbit camera used by the free-viewpoint mode (world is ARKit's, +y up).
struct OrbitCamera {
    var target = SIMD3<Float>(0, 0, -1)
    var yaw: Float = 0          // around +y, 0 looks towards -z
    var pitch: Float = 0        // positive looks down
    var distance: Float = 1.5
    var roll: Float = 0
    var principal = SIMD2<Float>(0.5, 0.5)
    var fovY: Float = 60 * .pi / 180

    var forward: SIMD3<Float> {
        SIMD3<Float>(sin(yaw) * cos(pitch), -sin(pitch), -cos(yaw) * cos(pitch))
    }

    var pose: CameraPose {
        let f = simd_normalize(forward)
        let eye = target - f * distance
        var right = simd_cross(f, SIMD3<Float>(0, 1, 0))
        if simd_length(right) < 1e-5 { right = SIMD3<Float>(1, 0, 0) }
        right = simd_normalize(right)
        let levelDown = simd_cross(f, right)
        let down = levelDown * cos(roll) - right * sin(roll)
        right = right * cos(roll) + levelDown * sin(roll)
        // camera->world: columns are the camera axes expressed in world coordinates
        let m = simd_float4x4(SIMD4<Float>(right.x, right.y, right.z, 0),
                              SIMD4<Float>(down.x, down.y, down.z, 0),
                              SIMD4<Float>(f.x, f.y, f.z, 0),
                              SIMD4<Float>(eye.x, eye.y, eye.z, 1))
        return CameraPose(camToWorld: m)
    }

    /// Look from an ARKit camera transform, orbiting a point `distance` metres in front of it.
    mutating func reset(fromARKit transform: simd_float4x4, distance d: Float = 1.5) {
        let back = SIMD3<Float>(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z)
        let f = simd_normalize(-back)
        yaw = atan2(f.x, -f.z)
        pitch = atan2(-f.y, hypot(f.x, f.z))
        var levelRight = simd_cross(f, SIMD3<Float>(0, 1, 0))
        if simd_length(levelRight) < 1e-5 { levelRight = SIMD3(1, 0, 0) }
        levelRight = simd_normalize(levelRight)
        let actualRight = SIMD3(transform.columns.0.x, transform.columns.0.y, transform.columns.0.z)
        roll = atan2(simd_dot(actualRight, simd_cross(f, levelRight)), simd_dot(actualRight, levelRight))
        distance = d
        target = transform.translation + f * d
    }

    func intrinsics(width: Int, height: Int) -> Intrinsics {
        let fy = 0.5 * Float(height) / tan(0.5 * fovY)
        return Intrinsics(fx: fy, fy: fy, cx: Float(width) * principal.x - 0.5, cy: Float(height) * principal.y - 0.5,
                          width: width, height: height)
    }
}

/// Small lock helper.
final class Locked<Value> {
    private var value: Value
    private let lock = NSLock()
    init(_ v: Value) { value = v }
    func get() -> Value { lock.lock(); defer { lock.unlock() }; return value }
    func set(_ v: Value) { lock.lock(); value = v; lock.unlock() }
    @discardableResult
    func update<R>(_ body: (inout Value) -> R) -> R { lock.lock(); defer { lock.unlock() }; return body(&value) }
}

extension OrbitCamera {
    /// Move the camera parallel to its image plane. At the pivot depth, a scene point
    /// follows the fingers by their displacement in UIKit points on any screen size.
    mutating func slide(dx: Float, dy: Float, viewportHeight: Float) {
        guard viewportHeight > 0 else { return }
        let basis = pose.camToWorld.rotation3x3
        let metresPerPoint = 2 * distance * tan(fovY * 0.5) / viewportHeight
        target -= (basis.columns.0 * dx + basis.columns.1 * dy) * metresPerPoint
    }

    mutating func turn(dx: Float, dy: Float, walking: Bool) {
        let eye = pose.position
        yaw -= dx * 0.006
        pitch = max(-1.55, min(1.55, pitch + dy * 0.006))
        if walking { target = eye + forward * distance }
    }

    /// A clockwise finger twist turns the displayed scene clockwise around the view axis.
    mutating func twist(radians: Float) {
        guard radians.isFinite else { return }
        roll = (roll - radians).remainder(dividingBy: 2 * .pi)
    }

    mutating func dolly(scale: Float, walking: Bool) {
        guard scale.isFinite, scale > 0 else { return }
        if walking {
            target += forward * (log(scale) * max(0.25, min(distance, 2)))
        } else {
            distance = max(0.1, min(20, distance / scale))
        }
    }

    func cameraPoint(_ world: SIMD3<Float>) -> SIMD3<Float> {
        let p = pose.worldToCam * SIMD4(world, 1)
        return SIMD3(p.x, p.y, p.z)
    }
}

/// Apply each distinct tracked phone rotation relative to the current virtual viewpoint.
struct WalkPhoneTracking {
    private var previous: (orientation: simd_quatf, timestamp: TimeInterval)?

    mutating func reset() { previous = nil }

    mutating func apply(orientation: simd_quatf, timestamp: TimeInterval, to camera: inout OrbitCamera) {
        let lengthSquared = simd_length_squared(orientation.vector)
        guard timestamp.isFinite, lengthSquared.isFinite, lengthSquared > 1e-6 else { reset(); return }
        let now = simd_normalize(orientation)
        if previous?.timestamp == timestamp { return }
        let baseline = previous
        previous = (now, timestamp)
        guard let baseline, timestamp > baseline.timestamp, timestamp - baseline.timestamp <= 0.25 else { return }
        let delta = baseline.orientation.inverse * now
        // A jump this large between adjacent tracked frames is a rebase, not phone motion.
        guard abs(delta.real) >= cos(Float.pi / 8) else { return }
        let virtual = camera.pose
        let rotation = simd_normalize(simd_quatf(virtual.camToWorld.rotation3x3) * delta)
        var transform = simd_float4x4(rotation)
        transform.columns.3 = SIMD4(virtual.position, 1)
        camera.reset(fromARKit: transform * kFlipYZ, distance: camera.distance)
    }
}

/// Interpolate the eye in world metres and slerp its orientation, including roll.
struct OrbitFlight {
    let from: OrbitCamera
    let to: OrbitCamera
    let start: TimeInterval
    let duration: TimeInterval
    var end: TimeInterval { start + duration }

    func camera(at time: TimeInterval) -> OrbitCamera {
        if time <= start { return from }
        if time >= end { return to }
        let t = Float((time - start) / duration)
        let s = t * t * (3 - 2 * t)
        let a = from.pose.camToWorld * kFlipYZ, b = to.pose.camToWorld * kFlipYZ
        let q = simd_slerp(simd_quatf(a.rotation3x3), simd_quatf(b.rotation3x3), s)
        var transform = simd_float4x4(q)
        transform.columns.3 = SIMD4(a.translation + (b.translation - a.translation) * s, 1)
        var result = from
        result.reset(fromARKit: transform, distance: from.distance + (to.distance - from.distance) * s)
        result.fovY += (to.fovY - from.fovY) * s
        result.principal += (to.principal - from.principal) * s
        return result
    }
}
