import ARKit
import simd

/// Choose a few complementary texture views as the user moves. Nearby saved viewpoints
/// with many of the same ARKit features would provide nearly identical supervision.
struct DetailViewSampler {
    struct View {
        let transform: simd_float4x4
        let ids: Set<UInt64>
    }

    private var recent: [View] = []
    private(set) var lastAttempt = -Double.infinity

    func ready(at timestamp: TimeInterval) -> Bool { timestamp - lastAttempt >= 2.5 }

    func candidate(frame: ARFrame) -> View? {
        var ids = Set<UInt64>()
        if let cloud = frame.rawFeaturePoints {
            let camera = CameraPose(arkitTransform: frame.camera.transform).worldToCam
            let k = Intrinsics(arIntrinsics: frame.camera.intrinsics, resolution: frame.camera.imageResolution)
            let points = cloud.points, identifiers = cloud.identifiers
            for i in stride(from: 0, to: min(points.count, identifiers.count), by: max(1, points.count / 192)) {
                let p = camera * SIMD4(points[i], 1)
                guard p.z > 0.18, p.z < 5 else { continue }
                let u = (k.fx * p.x / p.z + k.cx) / Float(k.width)
                let v = (k.fy * p.y / p.z + k.cy) / Float(k.height)
                if (0.08...0.92).contains(u), (0.08...0.92).contains(v) { ids.insert(identifiers[i]) }
            }
        }
        let view = View(transform: frame.camera.transform, ids: ids)
        for old in recent {
            let move = old.transform.inverse * view.transform
            let baseline = simd_length(move.translation), angle = move.rotationAngle
            if baseline < 0.10, angle < 0.12 { return nil }
            if baseline < 0.32, angle < 0.34, min(old.ids.count, ids.count) >= 8,
               ids.intersection(old.ids).count * 2 >= min(old.ids.count, ids.count) { return nil }
        }
        return view
    }

    mutating func requested(at timestamp: TimeInterval) { lastAttempt = timestamp }

    mutating func accepted(_ view: View) {
        recent.append(view)
        if recent.count > 24 { recent.removeFirst() }
    }
}
