import Foundation
import simd

/// v8.1: decides when the display may skip culling + sorting and redraw the last back-to-front
/// order, re-projecting only the splats that order already holds (SP_DISPLAY_INDEX_REORDER).
///
/// A reused frame is exact in geometry and colour (every drawn splat is projected with the
/// current pose and the current parameters); it can only be wrong in two bounded ways:
///  * blending order: the order is from the last sorted pose. With the pose limits below, the
///    view direction moves by well under a degree, so only near-coplanar overlaps can swap.
///  * coverage: splats that entered the view, or were appended by the trainer, since the last
///    sort are missing. `maxConsecutive` caps that at a couple of display frames.
///
/// The thresholds are first guesses for a hand-held phone at 60 Hz and still need on-device tuning.
struct DisplaySortReuse {
    /// Everything that must match the sorted frame for its order and slots to be meaningful.
    struct Key: Equatable {
        var params: ObjectIdentifier       // the map's current double-buffer half (flips on compaction)
        var geometryVersion: Int           // compaction / reset / corrections
        var width: Int
        var height: Int
        var intrinsics: SIMD4<Float>
        var nearZ: Float
        var ewa: Bool                      // EWA and surfel records use different fields
        var depth: Bool
    }

    enum Decision: Equatable {
        case full
        case reuse(fromSlot: Int)
    }

    var maxConsecutive = 2                 // at least every 3rd frame is sorted (20 Hz at 60 Hz)
    var maxRotation: Float = 0.75 * .pi / 180
    var maxTranslation: Float = 0.01       // metres
    /// Translation also matters relative to scene depth; a 1 cm step at 30 cm is like 2 degrees.
    var maxTranslationOverDepth: Float = 0.02

    private var sorted: (key: Key, camToWorld: simd_float4x4, count: Int)?
    private var lastSlot = 0
    private(set) var consecutive = 0
    private(set) var reusedFrames = 0
    private(set) var sortedFrames = 0

    /// `eligible` is false for paths whose projection is not a pure function of (pose, params):
    /// edit sessions, spatial effects, playground, echo / highlight tints.
    /// `typicalDepth` is a rough scene distance (metres) for the translation test.
    func decide(key: Key, camToWorld: simd_float4x4, count: Int, eligible: Bool,
                typicalDepth: Float = 1.0) -> Decision {
        guard eligible, let s = sorted, s.key == key, consecutive < maxConsecutive,
              count >= s.count, s.count > 0 else { return .full }
        let (angle, distance) = Self.delta(s.camToWorld, camToWorld)
        guard angle <= maxRotation, distance <= maxTranslation,
              distance <= maxTranslationOverDepth * max(typicalDepth, 0.05) else { return .full }
        return .reuse(fromSlot: lastSlot)
    }

    mutating func recordFull(key: Key, camToWorld: simd_float4x4, count: Int, slot: Int) {
        sorted = (key, camToWorld, count)
        lastSlot = slot
        consecutive = 0
        sortedFrames += 1
    }

    mutating func recordReuse(slot: Int) {
        lastSlot = slot
        consecutive += 1
        reusedFrames += 1
    }

    mutating func invalidate() {
        sorted = nil
        consecutive = 0
    }

    /// Rotation angle (radians) and camera-centre distance between two camera->world poses.
    static func delta(_ a: simd_float4x4, _ b: simd_float4x4) -> (Float, Float) {
        let ra = simd_float3x3(SIMD3(a.columns.0.x, a.columns.0.y, a.columns.0.z),
                               SIMD3(a.columns.1.x, a.columns.1.y, a.columns.1.z),
                               SIMD3(a.columns.2.x, a.columns.2.y, a.columns.2.z))
        let rb = simd_float3x3(SIMD3(b.columns.0.x, b.columns.0.y, b.columns.0.z),
                               SIMD3(b.columns.1.x, b.columns.1.y, b.columns.1.z),
                               SIMD3(b.columns.2.x, b.columns.2.y, b.columns.2.z))
        let r = ra.transpose * rb
        let c = max(-1, min(1, (r.columns.0.x + r.columns.1.y + r.columns.2.z - 1) * 0.5))
        let ta = SIMD3(a.columns.3.x, a.columns.3.y, a.columns.3.z)
        let tb = SIMD3(b.columns.3.x, b.columns.3.y, b.columns.3.z)
        return (acos(c), simd_length(ta - tb))
    }
}

/// v8.1: CPU side of chunk frustum culling. Chunk bounds are rebuilt incrementally: appended
/// Gaussians only touch the chunks from the old tail on, a geometry-version change (compaction,
/// corrections) or a new parameter buffer rebuilds all, and a periodic full refresh absorbs the
/// slow drift of positions and scales under Adam (the padding covers the drift in between).
struct DisplayChunkBounds {
    static let chunk = 256
    var refreshEvery = 30                  // frames between full refreshes (~0.5 s at 60 Hz) - guess
    var padding: Float = 0.02              // metres added to every chunk box - guess

    private var params: ObjectIdentifier?
    private var version = -1
    private(set) var builtCount = 0
    private var framesSinceFull = Int.max

    /// The chunk range [first, end) whose bounds must be (re)computed this frame, or nil.
    mutating func plan(params p: ObjectIdentifier, version v: Int, count: Int) -> Range<Int>? {
        let chunks = (count + Self.chunk - 1) / Self.chunk
        var first: Int
        if p != params || v != version || count < builtCount || framesSinceFull >= refreshEvery {
            first = 0
            framesSinceFull = 0
        } else {
            framesSinceFull += 1
            guard count > builtCount else { return nil }
            first = builtCount / Self.chunk     // the old tail chunk was partial: rebuild it too
        }
        params = p
        version = v
        builtCount = count
        first = min(first, chunks)
        return first < chunks ? first..<chunks : nil
    }

    mutating func invalidate() {
        params = nil
        builtCount = 0
    }

    /// Six world-space planes (n.xyz . X + n.w >= 0 inside) of the view frustum: near, far, left,
    /// right, top, bottom. `rows` are the world->camera (OpenCV) rows with translation in .w;
    /// `marginPx` widens the side planes so that splats on the border stay.
    static func planes(rows: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>), intrinsics k: SIMD4<Float>,
                       width: Int, height: Int, nearZ: Float, farZ: Float, marginPx: Float = 4) -> [SIMD4<Float>] {
        let fx = k.x, fy = k.y, cx = k.z, cy = k.w
        let a = (-marginPx - cx) / fx, b = (Float(width) + marginPx - cx) / fx
        let c = (-marginPx - cy) / fy, e = (Float(height) + marginPx - cy) / fy
        // camera-space planes (normal, offset)
        let cam: [(SIMD3<Float>, Float)] = [
            (SIMD3(0, 0, 1), -nearZ),
            (SIMD3(0, 0, -1), farZ),
            (SIMD3(1, 0, -a), 0),
            (SIMD3(-1, 0, b), 0),
            (SIMD3(0, 1, -c), 0),
            (SIMD3(0, -1, e), 0),
        ]
        let r0 = rows.0, r1 = rows.1, r2 = rows.2
        let t = SIMD3(r0.w, r1.w, r2.w)
        return cam.map { n, d in
            // X_c = R X_w + t  ->  (R^T n) . X_w + (n . t + d) >= 0
            let nw = n.x * SIMD3(r0.x, r0.y, r0.z) + n.y * SIMD3(r1.x, r1.y, r1.z) + n.z * SIMD3(r2.x, r2.y, r2.z)
            return SIMD4(nw, simd_dot(n, t) + d)
        }
    }
}

/// v8.1: display-side counters for the HUD and the live-scan metrics.
struct DisplaySortStats {
    enum Kind { case sorted, culled, reused }
    private(set) var sorted = 0           // full frames without chunk culling
    private(set) var culled = 0           // full frames with chunk culling
    private(set) var reused = 0           // frames that redrew the last order
    private(set) var visibleChunks = 0    // of the last completed culled frame
    private(set) var chunks = 0
    private var pending = [(kind: Kind, chunks: Int)?](repeating: nil, count: 8)

    var reuseFraction: Double {
        let total = sorted + culled + reused
        return total > 0 ? Double(reused) / Double(total) : 0
    }

    mutating func encoded(slot: Int, kind: Kind, chunks: Int) {
        switch kind {
        case .sorted: sorted += 1
        case .culled: culled += 1
        case .reused: reused += 1
        }
        pending[slot & 7] = (kind, chunks)
    }

    mutating func completed(slot: Int, visibleChunks v: Int) {
        guard let p = pending[slot & 7] else { return }
        pending[slot & 7] = nil
        if p.kind == .culled {
            visibleChunks = v
            chunks = p.chunks
        }
    }
}
