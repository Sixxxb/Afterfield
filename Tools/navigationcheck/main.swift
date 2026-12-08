import Foundation
import simd

func close(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ message: String) {
    precondition(simd_distance(a, b) < 0.0001, message)
}

func project(_ world: SIMD3<Float>, from c: OrbitCamera, w: Int = 393, h: Int = 852) -> SIMD2<Float> {
    let p = c.cameraPoint(world), k = c.intrinsics(width: w, height: h)
    return SIMD2(k.fx * p.x / p.z + k.cx, k.fy * p.y / p.z + k.cy)
}

var camera = OrbitCamera()
camera.roll = 0.35
camera.principal = SIMD2(0.45, 0.51)
let point = camera.target
let pixel = project(point, from: camera)
camera.slide(dx: 43, dy: -66, viewportHeight: 852)
let shifted = project(point, from: camera)
precondition(simd_distance(shifted - pixel, SIMD2(43, -66)) < 0.001, "Two-finger pan must track the fingers at pivot depth")
let eye = camera.pose.position
camera.turn(dx: 21, dy: 35, walking: true)
close(camera.pose.position, eye, "Looking around must keep the eye still")
let distance = camera.distance
let forward = camera.forward
camera.dolly(scale: 1.6, walking: true)
close(camera.pose.position, eye + forward * log(1.6) * distance, "Walking must translate along the viewing ray")
camera.dolly(scale: 1 / 1.6, walking: true)
close(camera.pose.position, eye, "Walking forward and back should be reversible")
let pivot = camera.target
camera.dolly(scale: 1.5, walking: false)
close(camera.target, pivot, "Orbit zoom must keep a fixed pivot")

var end = OrbitCamera()
end.target = SIMD3(1, 2, -0.5)
end.yaw = -2.95
end.roll = -0.62
end.pitch = 0.72
let flight = OrbitFlight(from: camera, to: end, start: 10, duration: 1)
close(flight.camera(at: 10).pose.position, camera.pose.position, "Flight start")
close(flight.camera(at: 11).pose.position, end.pose.position, "Flight end")
close(flight.camera(at: 10.5).pose.position, (camera.pose.position + end.pose.position) / 2, "Flight interpolates the eye")
close(flight.camera(at: 10.99999).forward, end.forward, "Waypoint preserving heading")
let pose = end.pose.camToWorld * kFlipYZ
var restored = OrbitCamera()
restored.reset(fromARKit: pose, distance: end.distance)
close(restored.pose.position, end.pose.position, "Waypoint restoring its original physical position")
close(restored.pose.camToWorld.rotation3x3.columns.0, end.pose.camToWorld.rotation3x3.columns.0, "Waypoint preserving roll")
print("Passed pan, walk, orbit zoom, viewpoint restoration and eased flight checks.")

var walk = end
walk.slide(dx: 73, dy: -42, viewportHeight: 852)
let walkEye = walk.pose.position
var phone = WalkPhoneTracking()
let initialPhone = simd_quatf(angle: 2.9, axis: SIMD3(0, 1, 0))
let step = simd_quatf(angle: 0.21, axis: simd_normalize(SIMD3<Float>(0.2, 0.7, 0.5)))
let initialView = walk.pose.camToWorld.rotation3x3
phone.apply(orientation: initialPhone, timestamp: 40, to: &walk)
phone.apply(orientation: initialPhone * step, timestamp: 40.02, to: &walk)
close(walk.pose.position, walkEye, "Turning the phone preserves the manually positioned eye")
for i in 0..<3 {
    close(walk.pose.camToWorld.rotation3x3[i], (initialView * simd_float3x3(step))[i],
          "Apply the phone rotation in the virtual camera axes")
}
let beforeDuplicate = walk.pose.camToWorld.rotation3x3
phone.apply(orientation: initialPhone * step, timestamp: 40.02, to: &walk)
close(walk.pose.camToWorld.rotation3x3[0], beforeDuplicate[0], "Repeated AR frames must not be applied twice")
walk.turn(dx: 30, dy: -22, walking: true)
let manual = walk.pose.camToWorld.rotation3x3
phone.apply(orientation: initialPhone * step * step, timestamp: 40.04, to: &walk)
close(walk.pose.camToWorld.rotation3x3[2], (manual * simd_float3x3(step))[2], "Manual movement composes with phone motion")
phone.reset()
let beforeRestore = walk.pose.camToWorld.rotation3x3
phone.apply(orientation: initialPhone, timestamp: 42, to: &walk)
phone.apply(orientation: initialPhone * step, timestamp: 43, to: &walk)
phone.apply(orientation: initialPhone * simd_quatf(angle: 2, axis: SIMD3(0, 1, 0)), timestamp: 43.02, to: &walk)
close(walk.pose.camToWorld.rotation3x3[0], beforeRestore[0], "Tracking reacquisition must not jump")

let worldRight = walk.target + walk.pose.camToWorld.rotation3x3.columns.0 * 0.3
let beforeTwist = project(worldRight, from: walk) - project(walk.target, from: walk)
let pivotBeforeTwist = walk.target
walk.twist(radians: .pi / 2)
let afterTwist = project(worldRight, from: walk) - project(walk.target, from: walk)
precondition(simd_distance(afterTwist, SIMD2(-beforeTwist.y, beforeTwist.x)) < 0.001,
             "Clockwise twist rotates the scene clockwise")
close(walk.target, pivotBeforeTwist, "Twist preserves the pivot")
close(walk.pose.position, walkEye, "Twist preserves the Walk position")
print("Passed tracked Walk, interruption, manual offsets and two-finger twist checks.")
