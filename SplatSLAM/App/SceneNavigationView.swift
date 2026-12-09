import SwiftUI
import UIKit

/// A two-finger gesture can pan, zoom and twist in one motion. Editing uses
/// the same twist recognizer to rotate the selected object.
struct SceneTouchSurface: UIViewRepresentable {
    let engine: SLAMEngine
    let spatialMode: SpatialFXMode?
    let controlsVisible: Bool
    let toggleHUD: () -> Void

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIView(context: Context) -> UIView {
        let view = UIView()
        view.backgroundColor = .clear
        view.isMultipleTouchEnabled = true
        let c = context.coordinator
        let pan = UIPanGestureRecognizer(target: c, action: #selector(Coordinator.drag(_:)))
        pan.maximumNumberOfTouches = 2
        let pinch = UIPinchGestureRecognizer(target: c, action: #selector(Coordinator.pinch(_:)))
        let rotate = UIRotationGestureRecognizer(target: c, action: #selector(Coordinator.rotate(_:)))
        rotate.delegate = c
        let tap = UITapGestureRecognizer(target: c, action: #selector(Coordinator.tap(_:)))
        let hold = UILongPressGestureRecognizer(target: c, action: #selector(Coordinator.hold(_:)))
        hold.minimumPressDuration = 0.35
        hold.allowableMovement = 12
        hold.delegate = c
        let double = UITapGestureRecognizer(target: c, action: #selector(Coordinator.recenter))
        double.numberOfTapsRequired = 2
        tap.require(toFail: double)
        pan.delegate = c
        pinch.delegate = c
        for r in [pan, pinch, rotate, tap, double, hold] { view.addGestureRecognizer(r) }
        c.holdRecognizer = hold
        c.doubleTapRecognizer = double
        c.panRecognizer = pan
        c.pinchRecognizer = pinch
        c.configure(self)
        return view
    }

    func updateUIView(_ uiView: UIView, context: Context) { context.coordinator.configure(self) }

    static func dismantleUIView(_ uiView: UIView, coordinator: Coordinator) {
        coordinator.releaseVortex()
        coordinator.endPortalHold()
    }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var surface: SceneTouchSurface
        weak var holdRecognizer: UILongPressGestureRecognizer?
        weak var doubleTapRecognizer: UITapGestureRecognizer?
        weak var panRecognizer: UIPanGestureRecognizer?
        weak var pinchRecognizer: UIPinchGestureRecognizer?
        private var fingers = 0
        private var holding = false
        private var portalHolding = false
        // v8.6 rift stroke + pinch
        private var strokePoints: [CGPoint] = []
        private var strokeLayer: CAShapeLayer?
        private var pinchAccum: CGFloat = 1
        private var portalEndedAt: CFTimeInterval = 0
        init(_ surface: SceneTouchSurface) { self.surface = surface }

        private var portalCapable: Bool {
            surface.spatialMode != .vortex && surface.engine.portalGestureAvailable
        }

        private func releasePortal() {
            if portalHolding {
                portalHolding = false
                portalEndedAt = CACurrentMediaTime()
                surface.engine.endPortal()
            }
        }

        func configure(_ newSurface: SceneTouchSurface) {
            surface = newSurface
            let canHold = surface.spatialMode == .vortex || portalCapable
            if surface.spatialMode != .vortex { releaseVortex() }
            if !portalCapable { releasePortal() }
            if holdRecognizer?.isEnabled != canHold { holdRecognizer?.isEnabled = canHold }
            // Double-tap is a navigation shortcut. Scan taps respond immediately to the first touch.
            let needsDouble = (surface.engine.mode.isFree && surface.engine.workspace != .edit && surface.engine.workspace != .play) || (!surface.controlsVisible && surface.spatialMode == .shockwave)
            if doubleTapRecognizer?.isEnabled != needsDouble { doubleTapRecognizer?.isEnabled = needsDouble }
        }

        func gestureRecognizerShouldBegin(_ recognizer: UIGestureRecognizer) -> Bool {
            if recognizer is UIRotationGestureRecognizer { return movingObject || canNavigateView }
            if movingObject && recognizer is UIPinchGestureRecognizer { return false }
            if movingObject && recognizer is UIPanGestureRecognizer { return recognizer.numberOfTouches == 1 }
            guard recognizer === holdRecognizer else { return true }
            return (surface.spatialMode == .vortex || portalCapable) &&
                panRecognizer?.state == .possible && pinchRecognizer?.state == .possible
        }

        func gestureRecognizer(_ a: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith b: UIGestureRecognizer) -> Bool {
            let navigation: (UIGestureRecognizer) -> Bool = {
                $0 is UIPanGestureRecognizer || $0 is UIPinchGestureRecognizer ||
                ($0 is UIRotationGestureRecognizer && !self.movingObject)
            }
            return (navigation(a) && navigation(b)) ||
                (a === holdRecognizer && navigation(b)) || (b === holdRecognizer && navigation(a))
        }

        private var canNavigateView: Bool {
            surface.engine.mode.isFree && surface.engine.playground?.driverViewEnabled != true
        }

        private var movingObject: Bool {
            surface.engine.workspace == .edit && surface.engine.editor?.moveEnabled == true
        }

        @objc func rotate(_ recognizer: UIRotationGestureRecognizer) {
            defer { recognizer.rotation = 0 }
            if movingObject, let editor = surface.engine.editor {
                switch recognizer.state {
                case .began: editor.beginAdjustment()
                case .changed: editor.rotate(by: Float(recognizer.rotation))
                default: editor.endAdjustment()
                }
            } else if canNavigateView && recognizer.state == .changed {
                surface.engine.twistView(by: recognizer.rotation)
            }
        }

        @objc func tap(_ recognizer: UITapGestureRecognizer) {
            guard let view = recognizer.view else { return }
            if portalHolding || CACurrentMediaTime() - portalEndedAt < 0.3 { return }   // v8.5: lifting a portal hold
            if surface.engine.sceneToolTap(at: recognizer.location(in: view), size: view.bounds.size) { return }
            switch surface.spatialMode {
            case .shockwave:
                surface.engine.triggerSpatialWave()
            case .normal where surface.engine.isMapping && surface.engine.mode == .splat:
                surface.engine.sendEcho(at: recognizer.location(in: view), in: view.bounds.size)
            case .vortex:
                if !surface.controlsVisible { surface.toggleHUD() }
            default:
                surface.toggleHUD()
            }
        }

        @objc func hold(_ recognizer: UILongPressGestureRecognizer) {
            switch recognizer.state {
            case .began:
                guard let view = recognizer.view else { return }
                if surface.spatialMode == .vortex {
                    holding = true
                    surface.engine.beginSpatialVortex(at: recognizer.location(in: view), in: view.bounds.size)
                } else if portalCapable {
                    portalHolding = surface.engine.beginPortal(at: recognizer.location(in: view), in: view.bounds.size)
                }
            case .changed where recognizer.numberOfTouches != 1, .ended, .cancelled, .failed:
                releaseVortex()
                releasePortal()
            case .changed where portalHolding:
                if let view = recognizer.view {
                    surface.engine.movePortal(to: recognizer.location(in: view), in: view.bounds.size)
                }
            default:
                break
            }
        }

        func endPortalHold() { releasePortal() }

        // MARK: v8.6 finger-drawn circle -> jungle rift
        private func stroke(_ r: UIPanGestureRecognizer, in view: UIView) {
            switch r.state {
            case .began:
                strokeLayer?.removeFromSuperlayer()
                strokePoints = [r.location(in: view)]
                let layer = CAShapeLayer()
                layer.fillColor = nil
                layer.strokeColor = UIColor(red: 0.88, green: 0.91, blue: 1.0, alpha: 0.95).cgColor
                layer.lineWidth = 3
                layer.lineCap = .round
                layer.lineJoin = .round
                layer.shadowColor = UIColor(red: 0.70, green: 0.80, blue: 1.0, alpha: 1).cgColor
                layer.shadowRadius = 8
                layer.shadowOpacity = 0.9
                layer.shadowOffset = .zero
                view.layer.addSublayer(layer)
                strokeLayer = layer
            case .changed:
                guard r.numberOfTouches == 1 else { endStroke(recognized: false); return }
                strokePoints.append(r.location(in: view))
                let path = UIBezierPath()
                path.move(to: strokePoints[0])
                for p in strokePoints.dropFirst() { path.addLine(to: p) }
                strokeLayer?.path = path.cgPath
            case .ended:
                if let (c, radius) = Self.circle(strokePoints) {
                    surface.engine.openRift(center: c, radius: radius, in: view.bounds.size)
                    endStroke(recognized: true)
                } else {
                    endStroke(recognized: false)
                }
            default:
                endStroke(recognized: false)
            }
        }

        private func endStroke(recognized: Bool) {
            guard let layer = strokeLayer else { return }
            strokeLayer = nil
            strokePoints.removeAll()
            CATransaction.begin()
            CATransaction.setCompletionBlock { layer.removeFromSuperlayer() }
            let fade = CABasicAnimation(keyPath: "opacity")
            fade.fromValue = 1
            fade.toValue = 0
            fade.duration = recognized ? 0.35 : 0.25
            layer.opacity = 0
            layer.add(fade, forKey: "fade")
            CATransaction.commit()
        }

        /// Roughly closed, roughly round loop -> (centre, mean radius) in view points.
        static func circle(_ pts: [CGPoint]) -> (CGPoint, CGFloat)? {
            guard pts.count >= 12 else { return nil }
            let cx = pts.reduce(0) { $0 + $1.x } / CGFloat(pts.count)
            let cy = pts.reduce(0) { $0 + $1.y } / CGFloat(pts.count)
            let radii = pts.map { hypot($0.x - cx, $0.y - cy) }
            let mean = radii.reduce(0, +) / CGFloat(radii.count)
            guard mean > 35 else { return nil }
            let variance = radii.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / CGFloat(radii.count)
            guard variance.squareRoot() / mean < 0.38 else { return nil }
            guard hypot(pts[0].x - pts[pts.count - 1].x, pts[0].y - pts[pts.count - 1].y) < max(0.6 * mean, 40) else { return nil }
            var turn: CGFloat = 0
            var prev = atan2(pts[0].y - cy, pts[0].x - cx)
            for p in pts.dropFirst() {
                let a = atan2(p.y - cy, p.x - cx)
                var d = a - prev
                if d > .pi { d -= 2 * .pi } else if d < -.pi { d += 2 * .pi }
                turn += d
                prev = a
            }
            guard abs(turn) > 1.6 * .pi else { return nil }
            return (CGPoint(x: cx, y: cy), mean)
        }

        func releaseVortex() {
            if holding { holding = false; surface.engine.endSpatialVortex() }
        }

        @objc func recenter() {
            if !surface.controlsVisible && surface.spatialMode == .shockwave { surface.toggleHUD() }
            else if canNavigateView { surface.engine.resetOrbit() }
        }

        @objc func drag(_ r: UIPanGestureRecognizer) {
            guard let view = r.view else { return }
            let delta = r.translation(in: view)
            r.setTranslation(.zero, in: view)
            let count = r.numberOfTouches
            if movingObject, let editor = surface.engine.editor {
                switch r.state {
                case .began: if count == 1 { editor.beginAdjustment() }
                case .changed:
                    if count == 1 { surface.engine.moveSelected(dx: delta.x, dy: delta.y, size: view.bounds.size) }
                default: editor.endAdjustment()
                }
                return
            }
            if surface.engine.riftDrawAvailable && !portalHolding && !holding && !canNavigateView {
                stroke(r, in: view)
                return
            }
            if count > 1 { releaseVortex() }
            defer { fingers = count }
            guard !holding, canNavigateView, r.state == .changed, count == fingers else { return }
            if count == 1 {
                surface.engine.orbit(dx: delta.x, dy: delta.y)
            } else if count == 2 {
                surface.engine.pan(dx: delta.x, dy: delta.y, height: view.bounds.height)
            }
        }

        @objc func pinch(_ r: UIPinchGestureRecognizer) {
            if r.state == .began { releaseVortex() }
            defer { r.scale = 1 }
            if surface.engine.riftActive {
                switch r.state {
                case .began: pinchAccum = 1; surface.engine.riftPinch(0, scale: 1)
                case .changed: pinchAccum *= r.scale; surface.engine.riftPinch(1, scale: pinchAccum)
                case .ended: surface.engine.riftPinch(2, scale: pinchAccum)
                default: surface.engine.riftPinch(3, scale: 1)
                }
                return
            }
            guard r.state == .changed, canNavigateView else { return }
            surface.engine.zoom(r.scale)
        }
    }
}

struct PlaceGuide: View {
    let engine: SLAMEngine
    let tint: Color

    var body: some View {
        GeometryReader { proxy in
            TimelineView(.animation(minimumInterval: 1.0 / 24)) { _ in
                if let marker = engine.guidanceProjection(size: proxy.size) {
                    let w = proxy.size.width, h = proxy.size.height
                    let dx = (marker.uv.x - 0.5) * w, dy = (marker.uv.y - 0.5) * h
                    let off = marker.behind || abs(dx) > max(1, w / 2 - 52) || abs(dy) > max(1, h / 2 - 165)
                    let direction = marker.behind && hypot(dx, dy) < 1 ? CGPoint(x: -1, y: 0) : CGPoint(x: dx, y: dy)
                    let clip = min(max(1, w / 2 - 57) / max(abs(direction.x), 0.0001),
                                   max(1, h / 2 - 170) / max(abs(direction.y), 0.0001))
                    VStack(spacing: 3) {
                        ZStack {
                            Circle().stroke(tint, lineWidth: 1.5)
                                .background(.black.opacity(0.45), in: Circle())
                            if off {
                                Image(systemName: "location.north.fill")
                                    .font(.system(size: 11)).rotationEffect(.radians(atan2(direction.x, -direction.y)))
                            } else {
                                Circle().fill(tint).frame(width: 5, height: 5)
                            }
                        }
                        .foregroundStyle(tint).frame(width: 22, height: 22)
                        Text("\(marker.name) · \(String(format: "%.1f", marker.distance)) m")
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundStyle(.white).padding(.horizontal, 7).padding(.vertical, 3)
                            .background(.black.opacity(0.65), in: Capsule())
                    }
                    .fixedSize().position(x: w / 2 + (off ? direction.x * clip : dx),
                                          y: h / 2 + (off ? direction.y * clip : dy) + 10)
                }
            }
        }
        .ignoresSafeArea().allowsHitTesting(false).accessibilityHidden(true)
    }
}
