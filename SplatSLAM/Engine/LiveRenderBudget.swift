/// Starts with the textured review renderer while the map is small. One sustained overload
/// can switch a scan to the lighter EWA renderer. Keep that choice until the next take.
struct LiveRenderBudget {
    private(set) var prefersEllipses = false
    private(set) var scan = 0
    private var pressure = 0

    mutating func beginScan() {
        scan += 1
        prefersEllipses = false
        pressure = 0
    }

    /// v8.1: `allowAutoFallback` false (setting liveAutoLightRender, default) keeps the textured renderer for the whole scan.
    func usesEllipses(isLive: Bool, texturesEnabled: Bool, playgroundOpen: Bool, allowAutoFallback: Bool = true) -> Bool {
        isLive && ((allowAutoFallback && prefersEllipses) || !texturesEnabled || playgroundOpen)
    }

    /// v8.1: the command-buffer span also covers GPU time on the training queue; count pressure only while frames are
    /// really presented late (lateFraction: EMA from the display; 1 when unknown keeps the v8.0 rule).
    static let lateForFallback = 0.12

    mutating func recordDetailedFrame(gpuMs: Double, requestedFPS: Double, scan: Int, lateFraction: Double = 1) {
        guard self.scan == scan, !prefersEllipses, gpuMs.isFinite, gpuMs > 0, requestedFPS > 0 else { return }

        // Reserve a quarter of each display interval for capture, keyframe ingestion and training.
        let displayBudgetMs = 750 / requestedFPS
        if gpuMs >= displayBudgetMs && lateFraction >= LiveRenderBudget.lateForFallback {
            pressure += 1
        } else {
            pressure = max(0, pressure - 2)
        }
        if pressure >= 12 { prefersEllipses = true }
    }
}
