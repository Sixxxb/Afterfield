import Foundation
import QuartzCore
import simd

// v8.5 display-only reveal effects: the Gaussian "birth" animation and the reality <-> Gaussian portal.
// Both run on the main (display) thread only and never touch the trainer.

/// Tracks which index ranges of the Gaussian map were appended recently, from the count the display
/// sees each frame. Densification appends at the end of the buffer, so a count increase between two
/// frames of the same geometry version is one birth batch. LegacyLive.metal looks up a Gaussian's
/// batch by index (batchStarts, ascending) and reads its age in seconds (formation).
struct GaussianBirthTracker {
    static let maxBatches = 8
    /// Pop (0.55 s) plus the time fallback of the colour fade (see LegacyLive.metal, SP_BIRTH_*).
    static let window: Double = 4.5

    private var batches: [(start: Int, time: Double, intensity: Float)] = []
    /// v8.5.1: a batch this small is a refill inside an already mapped area (loop / re-scan): no effect.
    /// Effect strength ramps to full at `fullBatch` (a fresh LiDAR frame of new surface seeds thousands).
    static let quietBatch = 500
    static let fullBatch = 2500
    private var lastCount = -1
    private var lastVersion = Int.min

    mutating func reset() {
        batches.removeAll(keepingCapacity: true)
        lastCount = -1
        lastVersion = Int.min
    }

    /// Call once per displayed frame with the map snapshot being drawn.
    mutating func observe(count: Int, version: Int, now: Double) {
        defer { lastCount = count; lastVersion = version }
        guard lastCount >= 0 else { return }           // first frame (or after reset): existing map is not "new"
        if version != lastVersion {
            // Compaction (prune) or a reset moved indices. Survivors keep their order, so a young batch can only
            // move towards lower indices: clamping keeps every older Gaussian out of a young batch (a young
            // surfel may finish its animation early, an established one never re-animates).
            if count < lastCount / 2 { batches.removeAll(keepingCapacity: true) }   // map reset / shrink
            batches = batches.map { (min($0.start, count), $0.time, $0.intensity) }.filter { $0.start < count }
        } else if count > lastCount {
            let added = count - lastCount
            let x = Float(added - Self.quietBatch) / Float(Self.fullBatch - Self.quietBatch)
            let t = min(max(x, 0), 1)
            batches.append((lastCount, now, t * t * (3 - 2 * t)))
        }
        batches.removeAll { now - $0.time > Self.window }
        while batches.count > Self.maxBatches {
            // merge the two oldest: the earlier start keeps its index, the younger time (never restarts the pop
            // of the older batch because by then it is past the 0.55 s pop)
            batches[1] = (batches[0].start, batches[1].time, max(batches[0].intensity, batches[1].intensity))
            batches.removeFirst()
        }
    }

    /// GPU arguments for live_ewa_preprocess buffers 7, 8, 9.
    func uniforms(now: Double) -> (starts: SIMD8<UInt32>, ages: SIMD8<Float>, count: UInt32) {
        var starts = SIMD8<UInt32>(repeating: 0)
        var ages = SIMD8<Float>(repeating: 0)
        var n = 0
        for b in batches where n < Self.maxBatches {
            starts[n] = UInt32(b.start)
            // LegacyLive.metal decodes age = v - 10 * floor(v / 10), intensity = floor(v / 10) / 20
            ages[n] = Float(min(max(0, now - b.time), 9.9)) + 10 * (b.intensity * 20).rounded()
            n += 1
        }
        return (starts, ages, UInt32(n))
    }
}

enum PortalStyle: Int, CaseIterable, Identifiable {
    case circle = 1, scanline = 2
    var id: Int { rawValue }
    var title: String { self == .circle ? "圆形扩散" : "扫描线" }
}

/// Reality <-> Gaussian portal. Inside the boundary the composite shows the Gaussian world, outside the
/// live camera image, with a glowing edge. Hold a finger in the camera / scan view to open it there;
/// switching the view to 渲染 plays it once from the centre.
struct PortalReveal {
    enum Kind { case held, auto }
    var kind: Kind
    var style: PortalStyle
    var center: SIMD2<Float>          // view uv (0...1)
    var startedAt: Double
    var releasedAt: Double?
    var radiusAtRelease: Float = 0     // fraction of the full-cover radius

    static let growSeconds = 1.6
    static let autoSeconds = 0.9
    static let collapseSeconds = 0.45

    /// Openness in 0...1 (1 = the boundary has passed the farthest screen corner), nil when finished.
    func progress(at now: Double) -> Float? {
        switch kind {
        case .auto:
            let t = (now - startedAt) / Self.autoSeconds
            if t >= 1 { return nil }
            let x = Float(max(0, t))
            return 1 - (1 - x) * (1 - x) * (1 - x)            // ease-out cubic
        case .held:
            if let releasedAt {
                let t = (now - releasedAt) / Self.collapseSeconds
                if t >= 1 { return nil }
                let x = Float(max(0, t))
                return radiusAtRelease * (1 - x * x * (3 - 2 * x))
            }
            let x = Float(min(1, max(0, (now - startedAt) / Self.growSeconds)))
            // quick first opening (a visible ring right under the finger), then a smooth sweep
            return 0.08 + 0.92 * x * x * (3 - 2 * x)
        }
    }

    /// CompositeUniforms.portal: (centre uv x, y, radius or scan-line y in drawable pixels, style); w = 0 is off.
    func uniform(at now: Double, viewport: SIMD2<Float>) -> SIMD4<Float>? {
        guard let p = progress(at: now), p > 0 else { return nil }
        switch style {
        case .circle:
            let c = center * viewport
            let far = max(simd_length(c), simd_length(c - SIMD2(viewport.x, 0)),
                          simd_length(c - SIMD2(0, viewport.y)), simd_length(c - viewport))
            return SIMD4(center.x, center.y, p * (far + 0.02 * viewport.y), Float(style.rawValue))
        case .scanline:
            return SIMD4(center.x, center.y, p * viewport.y * 1.02, Float(style.rawValue))
        }
    }

    mutating func release(at now: Double) {
        guard kind == .held, releasedAt == nil else { return }
        radiusAtRelease = progress(at: now) ?? 0
        releasedAt = now
    }
}
