import Foundation

/// Opt-in device exercise. Uses the same manual gestures as the UI and never opens the microphone.
final class SpatialFXScanProbe {
    enum Action {
        case select(SpatialFXMode), pulse, hold, release
    }
    private let actions: [(Double, Action)] = [
        (3, .select(.shockwave)), (3.3, .pulse), (3.9, .pulse), (4.5, .pulse),
        (5.1, .pulse), (5.7, .pulse), (6.3, .pulse), (6.9, .pulse), (7.5, .pulse),
        (8.1, .pulse), (8.7, .pulse), (9.3, .pulse),
        (10, .select(.vortex)), (10.3, .hold), (16, .release),
        (17, .select(.fold)), (24, .select(.normal))
    ]
    private var start: Double?
    private var index = 0
    static func requested() -> SpatialFXScanProbe? {
        LiveScanMetrics.isRequested && ProcessInfo.processInfo.arguments.contains("-exercise-spatial-fx")
            ? SpatialFXScanProbe() : nil
    }
    func reset() { start = nil; index = 0 }
    func cancel() { index = actions.count }
    func next(at time: Double) -> Action? {
        guard index < actions.count else { return nil }
        if start == nil { start = time }
        guard time - (start ?? time) >= actions[index].0 else { return nil }
        defer { index += 1 }
        return actions[index].1
    }
}
