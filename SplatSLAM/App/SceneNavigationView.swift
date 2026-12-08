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
    }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var surface: SceneTouchSurface
        weak var holdRecognizer: UILongPressGestureRecognizer?
        weak var doubleTapRecognizer: UITapGestureRecognizer?
        weak var panRecognizer: UIPanGestureRecognizer?
        weak var pinchRecognizer: UIPinchGestureRecognizer?
        private var fingers = 0
        private var holding = false
        init(_ surface: SceneTouchSurface) { self.surface = surface }

        func configure(_ newSurface: SceneTouchSurface) {
            surface = newSurface
            let canHold = surface.spatialMode == .vortex
            if !canHold { releaseVortex() }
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
            return surface.spatialMode == .vortex && panRecognizer?.state == .possible && pinchRecognizer?.state == .possible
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
                guard surface.spatialMode == .vortex, let view = recognizer.view else { return }
                holding = true
                surface.engine.beginSpatialVortex(at: recognizer.location(in: view), in: view.bounds.size)
            case .changed where recognizer.numberOfTouches != 1, .ended, .cancelled, .failed:
                releaseVortex()
            default:
                break
            }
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
