import ARKit
import simd

/// A surface measured by LiDAR and the real viewpoint from which it was marked.
struct SceneWaypoint: Identifiable {
    let anchor: ARAnchor
    let number: Int
    let cameraInAnchor: simd_float4x4
    let depth: Float
    let fovY: Float
    let principal: SIMD2<Float>
    var transform: simd_float4x4

    var id: UUID { anchor.identifier }
    var name: String { "Place \(number)" }
    var position: SIMD3<Float> { transform.translation }

    static func measure(frame: ARFrame, size: CGSize, number: Int) -> SceneWaypoint? {
        let point = CGPoint(x: size.width / 2, y: size.height / 2)
        guard let hit = SurfaceMeasurement.hit(frame: frame, point: point, size: size) else { return nil }
        var world = matrix_identity_float4x4
        world.columns.3 = SIMD4(hit.position, 1)
        let depth = hit.depth
        let camera = frame.camera
        let anchor = ARAnchor(name: "Afterfield place \(number)", transform: world)
        let sensorPose = camera.viewMatrix(for: .portrait).inverse
        let proj = camera.projectionMatrix(for: .portrait, viewportSize: size, zNear: 0.01, zFar: 100)
        return SceneWaypoint(anchor: anchor, number: number, cameraInAnchor: world.inverse * sensorPose,
                             depth: depth, fovY: 2 * atan(1 / proj.columns.1.y),
                             principal: SIMD2((1 - proj.columns.2.x) * 0.5, (1 + proj.columns.2.y) * 0.5),
                             transform: world)
    }

    var viewpoint: OrbitCamera {
        var camera = OrbitCamera()
        camera.reset(fromARKit: transform * cameraInAnchor, distance: depth)
        camera.fovY = fovY
        camera.principal = principal
        return camera
    }
}

extension SurfaceMeasurement {
    static func hit(frame: ARFrame, point: CGPoint, size: CGSize) -> SurfaceMeasurement? {
        guard size.width > 0, size.height > 0, case .normal = frame.camera.trackingState,
              let data = frame.sceneDepth, let confidence = data.confidenceMap else { return nil }
        let screen = CGPoint(x: point.x / size.width, y: point.y / size.height)
        let image = screen.applying(frame.displayTransform(for: .portrait, viewportSize: size).inverted())
        let uv = SIMD2(Float(image.x), Float(image.y))
        guard let z = measuredDepth(uv: uv, map: data.depthMap, confidence: confidence) else { return nil }
        let camera = frame.camera
        let k = Intrinsics(arIntrinsics: camera.intrinsics, resolution: camera.imageResolution)
        let ray = SIMD4((uv.x * Float(k.width) - 0.5 - k.cx) * z / k.fx,
                        (uv.y * Float(k.height) - 0.5 - k.cy) * z / k.fy, z, 1)
        let world = CameraPose(arkitTransform: camera.transform).camToWorld * ray
        return SurfaceMeasurement(position: SIMD3(world.x, world.y, world.z), depth: z)
    }
}
