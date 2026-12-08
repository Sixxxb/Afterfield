import CoreVideo
import Foundation

/// The network has arbitrary per-image scale and shift. The fit maps network output to 1 / camera-z.
enum DepthFusionCalibration {
    struct Sample {
        let relative: Float
        let inverseZ: Float
    }

    // x/y = positive slope and intercept, z/w = empirically supported inverse-depth interval.
    static func fit(training: [Sample], validation: [Sample]) -> SIMD4<Float>? {
        guard training.count >= 96, validation.count >= 32 else { return nil }
        let ordered = training.map(\.inverseZ).sorted()
        let low = ordered[ordered.count / 10], high = ordered[ordered.count * 9 / 10]
        guard high - low > max(0.07, 0.15 * low) else { return nil }
        func agrees(_ p: Sample, _ a: Float, _ b: Float) -> Bool {
            abs(a * p.relative + b - p.inverseZ) <= 0.085 * p.inverseZ
        }
        var best = 0, slope: Float = 0, shift: Float = 0
        // Deterministic hypotheses over spatially distributed samples. A cluster of bad returns
        // or moving objects should not set the frame scale.
        var state: UInt32 = 73
        func next() -> Sample {
            state = state &* 1664525 &+ 1013904223
            return training[Int(state >> 8) % training.count]
        }
        for _ in 0..<72 {
            let p = next(), q = next()
            guard abs(p.inverseZ - q.inverseZ) > 0.3 * (high - low), p.relative != q.relative else { continue }
            let a = (p.inverseZ - q.inverseZ) / (p.relative - q.relative)
            guard a.isFinite, a > 0 else { continue }
            let b = p.inverseZ - a * p.relative
            let count = training.reduce(0) { $0 + (agrees($1, a, b) ? 1 : 0) }
            if count > best { best = count; slope = a; shift = b }
        }
        guard best * 4 >= training.count * 3 else { return nil }
        // Centering avoids cancellation for network outputs carrying a large arbitrary offset.
        let inliers = training.filter { agrees($0, slope, shift) }
        let n = Double(inliers.count)
        let mx = inliers.reduce(0.0) { $0 + Double($1.relative) } / n
        let my = inliers.reduce(0.0) { $0 + Double($1.inverseZ) } / n
        var xx = 0.0, xy = 0.0
        for p in inliers {
            let x = Double(p.relative) - mx
            xx += x * x
            xy += x * (Double(p.inverseZ) - my)
        }
        guard xx > 0 else { return nil }
        slope = Float(xy / xx)
        shift = Float(my - xy / xx * mx)
        guard slope.isFinite, shift.isFinite, slope > 0 else { return nil }
        let mid = (low + high) * 0.5
        var near = 0, far = 0, nearGood = 0, farGood = 0
        var checkedDepths = [Float]()
        for p in validation {
            let good = agrees(p, slope, shift)
            if good { checkedDepths.append(p.inverseZ) }
            if p.inverseZ >= mid { near += 1; nearGood += good ? 1 : 0 }
            else { far += 1; farGood += good ? 1 : 0 }
        }
        guard near >= 6, far >= 6, nearGood * 4 >= 3 * near, farGood * 4 >= 3 * far,
              checkedDepths.count * 5 >= validation.count * 4 else { return nil }
        checkedDepths.sort()
        // Trim the outer 2% of independently checked ranges. Small tolerance admits measurement noise.
        return SIMD4(slope, shift, 0.96 * checkedDepths[checkedDepths.count / 50],
                     1.04 * checkedDepths[checkedDepths.count - 1 - checkedDepths.count / 50])
    }

    static func estimate(relative: [Float], width: Int, height: Int, depth: CVPixelBuffer,
                         confidence: CVPixelBuffer, minDepth: Float, maxDepth: Float) -> SIMD4<Float>? {
        let w = CVPixelBufferGetWidth(depth), h = CVPixelBufferGetHeight(depth)
        guard width > w, height > h, width <= 4096, height <= 4096, relative.count == width * height,
              abs(Float(width) / Float(height) - Float(w) / Float(h)) < 0.015,
              w == CVPixelBufferGetWidth(confidence), h == CVPixelBufferGetHeight(confidence),
              CVPixelBufferGetPixelFormatType(depth) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8,
              CVPixelBufferLockBaseAddress(depth, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(depth, .readOnly) }
        guard CVPixelBufferLockBaseAddress(confidence, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(confidence, .readOnly) }
        guard let db = CVPixelBufferGetBaseAddress(depth), let cb = CVPixelBufferGetBaseAddress(confidence) else { return nil }
        let ds = CVPixelBufferGetBytesPerRow(depth), cs = CVPixelBufferGetBytesPerRow(confidence)
        var training = [Sample](), validation = [Sample]()
        let sx = max(1, w / 32), sy = max(1, h / 24)
        for (iy, y) in stride(from: sy / 2, to: h, by: sy).enumerated() {
            let d = (db + y * ds).assumingMemoryBound(to: Float.self)
            let c = (cb + y * cs).assumingMemoryBound(to: UInt8.self)
            for (ix, x) in stride(from: sx / 2, to: w, by: sx).enumerated() {
                guard c[x] == 2, d[x].isFinite, d[x] > minDepth, d[x] < maxDepth else { continue }
                let u = (Float(x) + 0.5) * Float(width) / Float(w) - 0.5
                let v = (Float(y) + 0.5) * Float(height) / Float(h) - 0.5
                let x0 = Int(u), y0 = Int(v), ax = u - Float(x0), ay = v - Float(y0)
                let j = y0 * width + x0
                let r = (1-ay) * ((1-ax)*relative[j] + ax*relative[j+1]) +
                        ay * ((1-ax)*relative[j+width] + ax*relative[j+width+1])
                guard r.isFinite else { continue }
                let point = Sample(relative: r, inverseZ: 1 / d[x])
                if (ix + 2 * iy) % 4 == 0 { validation.append(point) }
                else { training.append(point) }
            }
        }
        return fit(training: training, validation: validation)
    }
}
