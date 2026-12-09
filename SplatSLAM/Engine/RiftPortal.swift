import ARKit
import Foundation
import simd

/// v8.6 finger-drawn rift into a procedural jungle (JungleScene). Draw a circle with one finger in the
/// camera / scan view: a world-anchored window opens 1.2 m in front of the phone. Pinch and release to step
/// through (the jungle then surrounds you and stays put as you walk); pinch and release again to come back;
/// spread two fingers on an open rift to close it. Main thread only.
final class RiftPortal {
    enum Phase { case placing, opening, open, entering, inside, leaving, closing }
    private(set) var phase = Phase.placing
    private var phaseStart: Double
    private let requestCenter: SIMD2<Float>     // view uv
    private let requestRadius: Float            // fraction of the view height
    private var center = SIMD3<Float>.zero      // world
    private var radius: Float = 0               // world metres
    private(set) var jungle: JungleScene?
    private var pinching = false
    private var pinchScale: Float = 1
    private var pinchMin: Float = 1
    private var enterFrom: Float = 1            // openness when stepping in
    private var leaveFrom: Float = 1

    static let distance: Float = 1.2

    init(center: SIMD2<Float>, radius: Float, now: Double) {
        requestCenter = center
        requestRadius = min(max(radius, 0.05), 0.45)
        phaseStart = now
    }

    var hint: String {
        switch phase {
        case .placing: return "正在生成丛林…"
        case .opening, .open: return jungle == nil ? "正在生成丛林…" : "捏合后松开，进入丛林 · 两指张开关闭"
        case .entering: return "进入中…"
        case .inside: return "四处走走看看 · 捏合后松开回到现实"
        case .leaving, .closing: return "回到现实…"
        }
    }

    private func go(_ p: Phase, _ now: Double) { phase = p; phaseStart = now }

    private static func smooth(_ x: Double) -> Float {
        let t = Float(min(max(x, 0), 1)); return t * t * (3 - 2 * t)
    }

    // MARK: gestures (0 began, 1 changed, 2 ended, 3 cancelled)
    func pinch(_ state: Int, scale: Float, now: Double) {
        switch state {
        case 0:
            pinching = true; pinchScale = 1; pinchMin = 1
        case 1:
            pinchScale = min(max(scale, 0.3), 2.5); pinchMin = min(pinchMin, pinchScale)
        case 2:
            pinching = false
            switch phase {
            case .opening, .open:
                if pinchMin < 0.8 && jungle != nil {
                    enterFrom = min(max(pinchScale, 0.35), 1.3)
                    go(.entering, now)
                } else if pinchScale > 1.5 {
                    go(.closing, now)
                }
            case .inside:
                if pinchMin < 0.8 { leaveFrom = min(max(pinchScale, 0.35), 1); go(.leaving, now) }
            default: break
            }
            pinchScale = 1
        default:
            pinching = false; pinchScale = 1
        }
    }

    /// Per displayed frame. Returns the CompositeUniforms.portal value (style 3) or nil, and whether the rift is gone.
    func update(frame: ARFrame, viewport size: CGSize, now: Double, device: MTLDevice) -> (uniform: SIMD4<Float>?, finished: Bool) {
        let vw = Float(size.width), vh = Float(size.height)
        guard vw > 0, vh > 0 else { return (nil, false) }
        let view = frame.camera.viewMatrix(for: .portrait)
        let proj = frame.camera.projectionMatrix(for: .portrait, viewportSize: size, zNear: 0.01, zFar: 100)
        if phase == .placing {
            let ndc = SIMD2(2 * requestCenter.x - 1, 1 - 2 * requestCenter.y)
            let dirView = simd_normalize(SIMD3((ndc.x + proj.columns.2.x) / proj.columns.0.x,
                                               (ndc.y + proj.columns.2.y) / proj.columns.1.y, -1))
            let camToWorld = view.inverse
            let cam = SIMD3(camToWorld.columns.3.x, camToWorld.columns.3.y, camToWorld.columns.3.z)
            let r3 = simd_float3x3(SIMD3(camToWorld.columns.0.x, camToWorld.columns.0.y, camToWorld.columns.0.z),
                                   SIMD3(camToWorld.columns.1.x, camToWorld.columns.1.y, camToWorld.columns.1.z),
                                   SIMD3(camToWorld.columns.2.x, camToWorld.columns.2.y, camToWorld.columns.2.z))
            let dir = simd_normalize(r3 * dirView)
            center = cam + dir * Self.distance
            radius = 2 * requestRadius * Self.distance / max(proj.columns.1.y, 0.1)
            let c = center, floorY = cam.y - 1.35
            let horizontal = simd_length(SIMD2(c.x - cam.x, c.z - cam.z))
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                let scene = JungleScene.make(device: device, origin: c, floorY: floorY, forward: c - cam,
                                             camera: cam, clearing: horizontal + 0.35)
                DispatchQueue.main.async { self?.jungle = scene }
            }
            go(.opening, now)
        }
        let t = now - phaseStart

        // project the anchored centre
        let pv = view * SIMD4(center, 1)
        let depth = -pv.z
        var cuv = SIMD2<Float>(0.5, 0.5)
        var rPx: Float = 0
        var visible = false
        if depth > 0.12 {
            let clip = proj * pv
            let ndc = SIMD2(clip.x, clip.y) / clip.w
            cuv = SIMD2(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y)
            rPx = radius * proj.columns.1.y / depth * 0.5 * vh
            visible = true
        }
        let cpx = SIMD2(min(max(cuv.x, 0), 1) * vw, min(max(cuv.y, 0), 1) * vh)
        let far = max(simd_length(cpx), simd_length(cpx - SIMD2(vw, 0)), simd_length(cpx - SIMD2(0, vh)),
                      simd_length(cpx - SIMD2(vw, vh))) * 1.08
        let squeeze = pinching ? pinchScale : 1

        var R: Float
        switch phase {
        case .placing:
            return (nil, false)
        case .opening:
            let x = Float(min(t / 0.6, 1))
            let u1 = x - 1
            R = rPx * (1 + 2.2 * u1 * u1 * u1 + 1.2 * u1 * u1) * squeeze   // ease-out-back
            if t >= 0.6 { go(.open, now) }
            if !visible { return (nil, false) }
        case .open:
            R = rPx * squeeze
            if !visible { return (nil, false) }
        case .entering:
            let e = Self.smooth(t / 0.9)
            R = (visible ? rPx * enterFrom : 0) * (1 - e) + far * e
            if !visible { cuv = SIMD2(0.5, 0.5) }
            if t >= 0.9 { go(.inside, now) }
        case .inside:
            R = far * (pinching ? max(0.25, squeeze) : 1)
            if !visible { cuv = SIMD2(0.5, 0.5) }
        case .leaving:
            let e = Self.smooth(t / 0.8)
            R = far * leaveFrom * (1 - e) + (visible ? rPx : 0) * e
            if !visible { cuv = SIMD2(0.5, 0.5) }
            if t >= 0.8 { go(visible ? .open : .closing, now) }
        case .closing:
            R = rPx * (1 - Self.smooth(t / 0.4))
            if t >= 0.4 { return (nil, true) }
            if !visible { return (nil, false) }
        }
        guard R > 0.5 else { return (nil, false) }
        return (SIMD4(cuv.x, cuv.y, R, 3), false)
    }
}
