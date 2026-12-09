// v9.2 loop closure: when the camera comes back to a place an old keyframe saw, ARKit's accumulated drift
// (5-8 cm / ~5 deg on the owner's scans) is measured by point-to-plane LiDAR ICP against that old keyframe, which has a
// much wider basin than the photometric track-before-map. MapTrainer then spreads the correction over the keyframes in
// between (the closed-form answer of a chain of equal odometry edges plus the loop edge) and moves their Gaussians.
import Foundation
import CoreVideo
import simd

/// A keyframe's LiDAR depth at reduced resolution on the CPU (0 = invalid), with matching intrinsics.
struct LoopDepth {
    let width: Int
    let height: Int
    let depth: [Float]
    let K: Intrinsics

    /// Every `step`-th LiDAR sample (confidence >= minConfidence, inside [minDepth, maxDepth]).
    init?(depthMap: CVPixelBuffer, confidence: CVPixelBuffer, intrinsics: Intrinsics, step: Int = 2,
          minConfidence: UInt8 = 2, minDepth: Float = 0.2, maxDepth: Float = 3.5) {
        let dw = CVPixelBufferGetWidth(depthMap), dh = CVPixelBufferGetHeight(depthMap)
        guard CVPixelBufferGetPixelFormatType(depthMap) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferGetWidth(confidence) == dw, CVPixelBufferGetHeight(confidence) == dh, step >= 1 else { return nil }
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        CVPixelBufferLockBaseAddress(confidence, .readOnly)
        defer {
            CVPixelBufferUnlockBaseAddress(depthMap, .readOnly)
            CVPixelBufferUnlockBaseAddress(confidence, .readOnly)
        }
        guard let db = CVPixelBufferGetBaseAddress(depthMap), let cbase = CVPixelBufferGetBaseAddress(confidence) else { return nil }
        let dRow = CVPixelBufferGetBytesPerRow(depthMap), cRow = CVPixelBufferGetBytesPerRow(confidence)
        let w = dw / step, h = dh / step
        var out = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            let sy = y * step + step / 2
            let dp = db.advanced(by: sy * dRow).assumingMemoryBound(to: Float32.self)
            let cp = cbase.advanced(by: sy * cRow).assumingMemoryBound(to: UInt8.self)
            for x in 0..<w {
                let sx = x * step + step / 2
                let z = dp[sx]
                if cp[sx] >= minConfidence && z >= minDepth && z <= maxDepth && z.isFinite { out[y * w + x] = z }
            }
        }
        width = w
        height = h
        depth = out
        // sample (x, y) sits at depth pixel x * step + step / 2: K at depth resolution, then subsampled
        let Kd = intrinsics.scaled(toWidth: dw, height: dh)
        let o = Float(step / 2)
        K = Intrinsics(fx: Kd.fx / Float(step), fy: Kd.fy / Float(step), cx: (Kd.cx - o) / Float(step),
                       cy: (Kd.cy - o) / Float(step), width: w, height: h)
    }

    @inline(__always) func point(_ x: Int, _ y: Int) -> SIMD3<Double>? {
        let z = depth[y * width + x]
        guard z > 0 else { return nil }
        let zd = Double(z)
        return SIMD3((Double(x) - Double(K.cx)) / Double(K.fx) * zd, (Double(y) - Double(K.cy)) / Double(K.fy) * zd, zd)
    }

    var validCount: Int { depth.reduce(0) { $0 + ($1 > 0 ? 1 : 0) } }
}

struct ICPResult {
    var transform: simd_double4x4      // source camera -> target camera (OpenCV)
    var inliers = 0
    var inlierRatio: Double = 0        // inliers / source points that projected onto valid target depth
    var medianResidual: Double = 0     // m, |point-to-plane| over inliers
    var conditioning: Double = 0       // smallest / largest eigenvalue of the normal equations
    var information = [Double](repeating: 0, count: 36)   // Huber-weighted normal equations of the last iteration
                                                           // ((w, v) left perturbation in the target camera frame)
    /// Edge information for the pose graph: the normal equations scaled to ~200 independent samples (ICP residuals
    /// are strongly correlated) at the noise of the residual (>= 3 mm).
    var graphInformation: [Double] {
        let sigma = max(medianResidual, 0.003)
        let s = 200.0 / Double(max(inliers, 1)) / (sigma * sigma)
        return information.map { $0 * s }
    }
}

enum LoopICP {
    /// Point-to-plane ICP with projective association (source points into the target depth image), shrinking
    /// depth gates and a Huber weight (1 cm). nil when too few correspondences survive.
    static func align(source: LoopDepth, target: LoopDepth, initial: simd_double4x4, iterations: Int = 15,
                      maxPoints: Int = 6000) -> ICPResult? {
        // source points (subsampled)
        var src: [SIMD3<Double>] = []
        src.reserveCapacity(maxPoints)
        let valid = source.validCount
        guard valid >= 1500 else { return nil }
        let every = max(1, valid / maxPoints)
        var k = 0
        for y in 0..<source.height {
            for x in 0..<source.width {
                guard let p = source.point(x, y) else { continue }
                if k % every == 0 { src.append(p) }
                k += 1
            }
        }
        // target points + normals (central differences, rejected across depth edges)
        let tw = target.width, th = target.height
        var tp = [SIMD3<Double>](repeating: .zero, count: tw * th)
        var tn = [SIMD3<Double>](repeating: .zero, count: tw * th)
        var tok = [Bool](repeating: false, count: tw * th)
        for y in 0..<th { for x in 0..<tw { if let p = target.point(x, y) { tp[y * tw + x] = p; tok[y * tw + x] = true } } }
        var nok = [Bool](repeating: false, count: tw * th)
        for y in 1..<(th - 1) {
            for x in 1..<(tw - 1) {
                let i = y * tw + x
                guard tok[i], tok[i - 1], tok[i + 1], tok[i - tw], tok[i + tw] else { continue }
                let z = tp[i].z
                if abs(tp[i + 1].z - tp[i - 1].z) > 0.05 * z || abs(tp[i + tw].z - tp[i - tw].z) > 0.05 * z { continue }
                var n = simd_cross(tp[i + 1] - tp[i - 1], tp[i + tw] - tp[i - tw])
                let len = simd_length(n)
                guard len > 1e-12 else { continue }
                n /= len
                if simd_dot(n, tp[i]) > 0 { n = -n }
                tn[i] = n
                nok[i] = true
            }
        }
        var R = simd_double3x3(SIMD3(initial.columns.0.x, initial.columns.0.y, initial.columns.0.z),
                               SIMD3(initial.columns.1.x, initial.columns.1.y, initial.columns.1.z),
                               SIMD3(initial.columns.2.x, initial.columns.2.y, initial.columns.2.z))
        var t = SIMD3(initial.columns.3.x, initial.columns.3.y, initial.columns.3.z)
        let fx = Double(target.K.fx), fy = Double(target.K.fy), cx = Double(target.K.cx), cy = Double(target.K.cy)
        var result = ICPResult(transform: initial)
        for it in 0..<iterations {
            let gate = it < 4 ? 0.08 : (it < 8 ? 0.04 : 0.02)
            var H = [Double](repeating: 0, count: 36), g = [Double](repeating: 0, count: 6)
            var projected = 0, inl = 0
            var res: [Double] = []
            res.reserveCapacity(src.count)
            for p in src {
                let q = R * p + t
                guard q.z > 0.1 else { continue }
                let u = Int((fx * q.x / q.z + cx).rounded()), v = Int((fy * q.y / q.z + cy).rounded())
                guard u >= 1, v >= 1, u < tw - 1, v < th - 1 else { continue }
                let i = v * tw + u
                guard tok[i] else { continue }
                projected += 1
                guard nok[i] else { continue }
                let dz = q.z - tp[i].z
                guard abs(dz) < gate else { continue }
                let n = tn[i]
                let r = simd_dot(q - tp[i], n)
                let a = simd_cross(q, n)
                let row = [a.x, a.y, a.z, n.x, n.y, n.z]
                let w = 1.0 / max(1.0, abs(r) / 0.01)
                for m in 0..<6 {
                    g[m] -= w * row[m] * r
                    for c in 0..<6 { H[m * 6 + c] += w * row[m] * row[c] }
                }
                inl += 1
                res.append(abs(r))
            }
            guard inl >= 800, let x = solve6(H, g) else { return nil }
            let w = SIMD3(x[0], x[1], x[2])
            let th_ = simd_length(w)
            var dR = matrix_identity_double3x3
            if th_ > 1e-15 { dR = simd_double3x3(simd_quatd(angle: th_, axis: w / th_)) }
            R = dR * R
            t = dR * t + SIMD3(x[3], x[4], x[5])
            if it == iterations - 1 {
                res.sort()
                result.inliers = inl
                result.inlierRatio = Double(inl) / Double(max(1, projected))
                result.medianResidual = res[res.count / 2]
                result.information = H
                let ev = jacobiEigenvalues(H)
                result.conditioning = (ev.max() ?? 1) > 0 ? (ev.min() ?? 0) / (ev.max() ?? 1) : 0
            }
        }
        var T = matrix_identity_double4x4
        T.columns.0 = SIMD4(R.columns.0, 0)
        T.columns.1 = SIMD4(R.columns.1, 0)
        T.columns.2 = SIMD4(R.columns.2, 0)
        T.columns.3 = SIMD4(t, 1)
        result.transform = T
        return result
    }

    /// 6x6 symmetric positive (semi)definite solve by Gaussian elimination with partial pivoting.
    static func solve6(_ A0: [Double], _ b0: [Double]) -> [Double]? {
        var A = A0, b = b0
        for c in 0..<6 {
            var p = c
            for r in (c + 1)..<6 where abs(A[r * 6 + c]) > abs(A[p * 6 + c]) { p = r }
            guard abs(A[p * 6 + c]) > 1e-12 else { return nil }
            if p != c {
                for k in 0..<6 { A.swapAt(c * 6 + k, p * 6 + k) }
                b.swapAt(c, p)
            }
            for r in (c + 1)..<6 {
                let f = A[r * 6 + c] / A[c * 6 + c]
                for k in c..<6 { A[r * 6 + k] -= f * A[c * 6 + k] }
                b[r] -= f * b[c]
            }
        }
        var x = [Double](repeating: 0, count: 6)
        for r in stride(from: 5, through: 0, by: -1) {
            var s = b[r]
            for k in (r + 1)..<6 { s -= A[r * 6 + k] * x[k] }
            x[r] = s / A[r * 6 + r]
        }
        return x.allSatisfy({ $0.isFinite }) ? x : nil
    }

    /// Eigenvalues of a symmetric 6x6 matrix (cyclic Jacobi).
    static func jacobiEigenvalues(_ M: [Double]) -> [Double] {
        var a = M
        for _ in 0..<30 {
            var off = 0.0
            for p in 0..<6 { for q in (p + 1)..<6 { off += a[p * 6 + q] * a[p * 6 + q] } }
            if off < 1e-18 { break }
            for p in 0..<6 {
                for q in (p + 1)..<6 where abs(a[p * 6 + q]) > 1e-30 {
                    let theta = (a[q * 6 + q] - a[p * 6 + p]) / (2 * a[p * 6 + q])
                    let tt = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + sqrt(theta * theta + 1))
                    let c = 1 / sqrt(tt * tt + 1), s = tt * c
                    for k in 0..<6 {
                        let akp = a[k * 6 + p], akq = a[k * 6 + q]
                        a[k * 6 + p] = c * akp - s * akq
                        a[k * 6 + q] = s * akp + c * akq
                    }
                    for k in 0..<6 {
                        let apk = a[p * 6 + k], aqk = a[q * 6 + k]
                        a[p * 6 + k] = c * apk - s * aqk
                        a[q * 6 + k] = s * apk + c * aqk
                    }
                }
            }
        }
        return (0..<6).map { a[$0 * 6 + $0] }
    }
}

extension simd_float4x4 {
    var asDouble: simd_double4x4 {
        simd_double4x4(SIMD4<Double>(columns.0), SIMD4<Double>(columns.1), SIMD4<Double>(columns.2), SIMD4<Double>(columns.3))
    }
}

extension simd_double4x4 {
    var asFloat: simd_float4x4 {
        simd_float4x4(SIMD4<Float>(columns.0), SIMD4<Float>(columns.1), SIMD4<Float>(columns.2), SIMD4<Float>(columns.3))
    }
}

/// v9.2: a small pose graph over keyframe camera->world poses (OpenCV). Edge (i, j, Z, info): Z is camera j -> camera i
/// (ICP source j, target i), residual r = Log(Ti^-1 Tj Z^-1) as (rotation vector, translation) in camera i, weighted
/// by the 6x6 information (same (w, v) ordering as the ICP normal equations). Node 0 is held fixed (gauge).
/// Gauss-Newton with numeric Jacobians and dense normal equations (a few hundred unknowns at most).
enum LoopPoseGraph {
    struct Edge { var i: Int; var j: Int; var Z: simd_double4x4; var info: [Double] }

    static func log6(_ T: simd_double4x4) -> [Double] {
        let R = simd_double3x3(SIMD3(T.columns.0.x, T.columns.0.y, T.columns.0.z),
                               SIMD3(T.columns.1.x, T.columns.1.y, T.columns.1.z),
                               SIMD3(T.columns.2.x, T.columns.2.y, T.columns.2.z))
        let q = simd_quatd(R)
        let a = q.angle
        var w = SIMD3<Double>(repeating: 0)
        if a > 1e-12 && a.isFinite { w = q.axis * (a > .pi ? a - 2 * .pi : a) }
        return [w.x, w.y, w.z, T.columns.3.x, T.columns.3.y, T.columns.3.z]
    }

    static func exp6(_ d: [Double], _ o: Int) -> simd_double4x4 {
        let w = SIMD3(d[o], d[o + 1], d[o + 2])
        let th = simd_length(w)
        var R = matrix_identity_double3x3
        if th > 1e-15 { R = simd_double3x3(simd_quatd(angle: th, axis: w / th)) }
        return simd_double4x4(SIMD4(R.columns.0, 0), SIMD4(R.columns.1, 0), SIMD4(R.columns.2, 0),
                              SIMD4(d[o + 3], d[o + 4], d[o + 5], 1))
    }

    static func residual(_ Ti: simd_double4x4, _ Tj: simd_double4x4, _ Z: simd_double4x4) -> [Double] {
        log6(Ti.inverse * Tj * Z.inverse)
    }

    static func solve(nodes initial: [simd_double4x4], edges: [Edge], iterations: Int = 8) -> [simd_double4x4] {
        var T = initial
        let n = T.count
        guard n > 1 else { return T }
        let m = 6 * (n - 1)                       // node 0 fixed
        let eps = 1e-6
        for _ in 0..<iterations {
            var A = [Double](repeating: 0, count: m * m), b = [Double](repeating: 0, count: m)
            for e in edges {
                let r0 = residual(T[e.i], T[e.j], e.Z)
                // Jacobian columns for the free node parameters (right perturbation T <- T Exp(d))
                var cols: [(Int, [Double])] = []
                for (node, isI) in [(e.i, true), (e.j, false)] where node > 0 {
                    for k in 0..<6 {
                        var d = [Double](repeating: 0, count: 6)
                        d[k] = eps
                        let Tp = T[node] * exp6(d, 0)
                        let rp = isI ? residual(Tp, T[e.j], e.Z) : residual(T[e.i], Tp, e.Z)
                        cols.append((6 * (node - 1) + k, (0..<6).map { (rp[$0] - r0[$0]) / eps }))
                    }
                }
                // A += J^T Info J, b -= J^T Info r
                var infoJ: [[Double]] = []
                for (_, col) in cols {
                    infoJ.append((0..<6).map { r in (0..<6).reduce(0) { $0 + e.info[r * 6 + $1] * col[$1] } })
                }
                let infoR = (0..<6).map { r in (0..<6).reduce(0) { $0 + e.info[r * 6 + $1] * r0[$1] } }
                for (a, (ia, colA)) in cols.enumerated() {
                    _ = a
                    b[ia] -= (0..<6).reduce(0) { $0 + colA[$1] * infoR[$1] }
                    for (bIdx, (ib, _)) in cols.enumerated() {
                        let ij = infoJ[bIdx]
                        A[ia * m + ib] += (0..<6).reduce(0) { $0 + colA[$1] * ij[$1] }
                    }
                }
            }
            for k in 0..<m { A[k * m + k] += 1e-9 + 1e-6 * A[k * m + k] }
            guard let x = cholSolve(A, b, m) else { break }
            var maxStep = 0.0
            for node in 1..<n {
                T[node] = T[node] * exp6(x, 6 * (node - 1))
                for k in 0..<6 { maxStep = max(maxStep, abs(x[6 * (node - 1) + k])) }
            }
            if maxStep < 1e-7 { break }
        }
        return T
    }

    static func cholSolve(_ A0: [Double], _ b: [Double], _ n: Int) -> [Double]? {
        var L = A0
        for j in 0..<n {
            var s = L[j * n + j]
            for k in 0..<j { s -= L[j * n + k] * L[j * n + k] }
            guard s > 1e-18 else { return nil }
            let d = sqrt(s)
            L[j * n + j] = d
            for i in (j + 1)..<n {
                var t = L[i * n + j]
                for k in 0..<j { t -= L[i * n + k] * L[j * n + k] }
                L[i * n + j] = t / d
            }
        }
        var y = [Double](repeating: 0, count: n)
        for i in 0..<n {
            var t = b[i]
            for k in 0..<i { t -= L[i * n + k] * y[k] }
            y[i] = t / L[i * n + i]
        }
        var x = [Double](repeating: 0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var t = y[i]
            for k in (i + 1)..<n { t -= L[k * n + i] * x[k] }
            x[i] = t / L[i * n + i]
        }
        return x.allSatisfy { $0.isFinite } ? x : nil
    }
}
