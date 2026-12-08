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

    func usesEllipses(isLive: Bool, texturesEnabled: Bool, playgroundOpen: Bool) -> Bool {
        isLive && (prefersEllipses || !texturesEnabled || playgroundOpen)
    }

    mutating func recordDetailedFrame(gpuMs: Double, requestedFPS: Double, scan: Int) {
        guard self.scan == scan, !prefersEllipses, gpuMs.isFinite, gpuMs > 0, requestedFPS > 0 else { return }

        // Reserve a quarter of each display interval for capture, keyframe ingestion and training.
        let displayBudgetMs = 750 / requestedFPS
        if gpuMs >= displayBudgetMs {
            pressure += 1
        } else {
            pressure = max(0, pressure - 2)
        }
        if pressure >= 12 { prefersEllipses = true }
    }
}
