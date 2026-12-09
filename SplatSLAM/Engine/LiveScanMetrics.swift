import Foundation
import QuartzCore

/// Scan-wide histogram of actual presentation gaps, with one millisecond bins.
final class PresentationCadence {
    struct Snapshot {
        var intervals = 0
        var over50 = 0
        var over25 = 0
        var longestLateRun = 0
        var distinctSources = 0
        var medianMs = 0
        var p95Ms = 0
        var maxMs = 0.0
        var perMode = Array(repeating: ModeSample(), count: 4)
    }
    struct ModeSample {
        var displayed = 0, gaps = 0, late = 0
        var durationMs = 0.0, maxMs = 0.0
    }
    private var perMode = Array(repeating: ModeSample(), count: 4)
    private var previousMode: Int?
    private let lock = NSLock()
    private var bins = [Int](repeating: 0, count: 1001)
    private var count = 0, over50 = 0
    private var over25 = 0, lateRun = 0, longestLateRun = 0
    private var distinctSources = 0
    private var lastSource: Double?
    private var maximum = 0.0, previous = 0.0, since = 0.0

    func reset() {
        lock.withLock {
            bins = [Int](repeating: 0, count: bins.count)
            count = 0
            perMode = Array(repeating: ModeSample(), count: 4)
            previousMode = nil
            over50 = 0
            over25 = 0
            lateRun = 0
            longestLateRun = 0
            distinctSources = 0
            lastSource = nil
            previous = 0
            maximum = 0
            since = CACurrentMediaTime()
        }
    }
    func interrupt() {
        lock.withLock {
            previousMode = nil
            previous = 0
            lastSource = nil
            lateRun = 0
            since = CACurrentMediaTime()
        }
    }
    func record(time: Double, sourceFrameTimestamp: Double?, fxMode: UInt32 = 0) {
        lock.withLock {
            guard time.isFinite, time >= since, time > previous else { return }
            if let sourceFrameTimestamp, sourceFrameTimestamp.isFinite,
               lastSource.map({ sourceFrameTimestamp > $0 }) ?? true {
                distinctSources += 1
                lastSource = sourceFrameTimestamp
            }
            let mode = Int(fxMode)
            guard perMode.indices.contains(mode) else { return }
            perMode[mode].displayed += 1
            defer { previous = time; previousMode = mode }
            guard previous > 0 else { return }
            let gap = (time - previous) * 1000
            if previousMode == mode {
                perMode[mode].gaps += 1
                perMode[mode].durationMs += gap
                perMode[mode].maxMs = max(perMode[mode].maxMs, gap)
                if gap > 25 { perMode[mode].late += 1 }
            }
            bins[min(bins.count - 1, Int(gap.rounded()))] += 1
            count += 1
            if gap > 25 {
                over25 += 1
                lateRun += 1
                longestLateRun = max(longestLateRun, lateRun)
            } else {
                lateRun = 0
            }
            if gap > 50.01 { over50 += 1 }  // allow quantization at precisely three 60 Hz ticks
            maximum = max(maximum, gap)
        }
    }
    var snapshot: Snapshot {
        lock.withLock {
            guard count > 0 else { return Snapshot(distinctSources: distinctSources, perMode: perMode) }
            func percentile(_ q: Double) -> Int {
                let goal = Int(ceil(Double(count) * q))
                var n = 0
                for i in bins.indices { n += bins[i]; if n >= goal { return i } }
                return bins.count - 1
            }
            return Snapshot(intervals: count, over50: over50, over25: over25, longestLateRun: longestLateRun,
                            distinctSources: distinctSources, medianMs: percentile(0.5),
                            p95Ms: percentile(0.95), maxMs: maximum, perMode: perMode)
        }
    }
}


/// Opt-in device measurements. Contains counters and timings only.
final class LiveScanMetrics {
    static var isRequested: Bool {
        let p = ProcessInfo.processInfo
        return p.arguments.contains("-capture-metrics") || p.environment["AFTERFIELD_CAPTURE_METRICS"] == "1"
    }

    static func enabled() -> LiveScanMetrics? {
        isRequested ? LiveScanMetrics() : nil
    }

    private let queue = DispatchQueue(label: "Afterfield.metrics", qos: .utility)
    private let url = URL.cachesDirectory.appending(path: "afterfield-live-metrics.jsonl")
    private var start = 0.0
    private var last = -Double.infinity
    private var basePresentations = 0
    private var firstMapTime: Double?

    func begin(presented: Int) {
        basePresentations = presented
        start = ProcessInfo.processInfo.systemUptime
        last = -Double.infinity
        firstMapTime = nil
        queue.async {
            do { try Data().write(to: self.url, options: .atomic) }
            catch { print("Afterfield scan metrics: \(error)") }
        }
    }

    func sample(_ stats: EngineStats, trainer: TrainerStats, capture: CaptureCounts, pure: Bool,
                presented: Int, scale: Float, targetFPS: Int, cadence: PresentationCadence.Snapshot?, quality: LiveRenderQuality.Snapshot?, final: Bool = false) {
        guard start > 0 else { return }
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        if pure, firstMapTime == nil, stats.gaussians > 0, stats.visible > 0, presented > basePresentations {
            firstMapTime = elapsed
        }
        guard elapsed - last >= 0.95 || final else { return }
        last = elapsed
        var values: [String: Any] = [
            "seconds": elapsed, "final": final, "pure": pure, "presented": max(0, presented - basePresentations),
            "firstVisibleSample": firstMapTime ?? -1, "scale": scale, "gaussians": stats.gaussians,
            "visible": stats.visible, "keyframes": stats.keyframes, "iters": stats.iterations,
            "displayGPUms": stats.displayGpuMs, "trainingGPUms": stats.gpuMsPerIter,
            "thermal": ProcessInfo.processInfo.thermalState.rawValue, "mbMetal": stats.memoryMB,
            "predictionsRequested": capture.depthRequests, "predictionsReturned": capture.depthReturned,
            "predictionsAttached": capture.depthAttached, "timedOut": capture.depthTimeouts,
            "lastInferenceMs": capture.lastInferenceMs, "calibratedFrames": trainer.learnedDepthFrames,
            "learnedEdgeCrops": trainer.learnedEdgeCrops, "correctedSplats": trainer.learnedDepthAccepted, "photoRequests": capture.photoRequests,
            "photosAdded": capture.photosAdded, "photoWidth": capture.lastPhotoWidth, "photoHeight": capture.lastPhotoHeight
        ]
        values["selectedFX"] = stats.fxMode
        values["microphoneWaves"] = stats.micWaves
        values["manualWaves"] = stats.manualWaves
        values["playing"] = stats.playing
        values["carPlaced"] = stats.carPlaced
        values["carGrounded"] = stats.carGrounded
        values["carProbeSamples"] = stats.carProbeSamples
        values["targetFPS"] = targetFPS
        values["tbmTried"] = trainer.tbmTried          // v9 track-before-map
        values["tbmAccepted"] = trainer.tbmAccepted
        values["tbmLastMs"] = trainer.tbmLastMs
        values["tbmMeanMs"] = trainer.tbmMeanMs
        values["tbmMoveMm"] = trainer.tbmMoveMm
        values["loopTried"] = trainer.loopTried
        values["loopAccepted"] = trainer.loopAccepted
        values["loopLastMs"] = trainer.loopLastMs
        values["liveEWA"] = stats.liveEWA
        values["displayReuseFraction"] = stats.displayReuseFraction
        values["displayVisibleChunks"] = stats.displayVisibleChunks
        values["displayChunks"] = stats.displayChunks
        values["rawKeyframes"] = capture.rawKeyframes
        values["smoothedKeyframes"] = capture.smoothedKeyframes
        values["trackingFrames"] = capture.trackingFrames
        values["captureFormatFPS"] = capture.captureFormatFPS
        values["captureWidth"] = capture.captureWidth
        values["captureHeight"] = capture.captureHeight
        values["echoRequests"] = capture.echoRequests
        values["echoHits"] = capture.echoHits
        values["echoConfirmed"] = capture.echoConfirmed
        if let c = cadence {
            values["fxPresented"] = c.perMode.map(\.displayed)
            values["fxWithinModeIntervals"] = c.perMode.map(\.gaps)
            values["fxWithinModeMs"] = c.perMode.map(\.durationMs)
            values["fxGapsOver25ms"] = c.perMode.map(\.late)
            values["fxMaxGapMs"] = c.perMode.map(\.maxMs)
            values["presentationIntervals"] = c.intervals
            values["gapP50ms"] = c.medianMs
            values["gapP95ms"] = c.p95Ms
            values["gapMaxMs"] = c.maxMs
            values["distinctPresentedARFrames"] = c.distinctSources
            values["gapsOver25ms"] = c.over25
            values["maxConsecutiveLateIntervals"] = c.longestLateRun
            values["gapsOver50ms"] = c.over50
        }
        if let q = quality, q.samples > 0 {
            values["qualitySamples"] = q.samples
            values["coverage"] = q.coverage
            values["coveredPoints"] = q.coveredPoints
            values["edgePoints"] = q.edgePoints
            if let e = q.coveredRGBMAE, e.isFinite { values["coveredRGBMAE"] = e }
            if let p = q.coveredPSNRdB, p.isFinite { values["coveredPSNRdB"] = p }
            if let e = q.edgeGradientMAE, e.isFinite { values["edgeGradientMAE"] = e }
        }
        let row = values
        if final { start = 0 }
        queue.async {
            do {
                var line = try JSONSerialization.data(withJSONObject: row)
                line.append(0x0a)
                let handle = try FileHandle(forWritingTo: self.url)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: line)
            } catch { print("Afterfield scan metrics: \(error)") }
        }
    }
}
