import CoreVideo
import Foundation

@main
struct CalibrationCheck {
    static func main() throws {
        typealias S = DepthFusionCalibration.Sample
        func points(_ n: Int, shift: Float = 0, reverse: Bool = false, flat: Bool = false) -> [S] {
            (0..<n).map { i in
                let z: Float = flat ? 0.7 : 0.28 + Float(i % 37) / 37
                return S(relative: 5 + (reverse ? -3 : 3) * z, inverseZ: z + shift)
            }
        }
        let fit = DepthFusionCalibration.fit
        let train = points(300), validation = points(100)
        let clean = fit(train, validation)!
        precondition(abs(clean.x - 1.0 / 3) < 0.00002 && abs(clean.y + 5.0 / 3) < 0.00002)
        var dirty = train
        for j in stride(from: 0, to: dirty.count, by: 5) { dirty[j] = S(relative: 9, inverseZ: 0.3) }
        precondition(fit(dirty, validation) != nil)
        precondition(fit(points(300, reverse: true), points(100, reverse: true)) == nil)
        precondition(fit(points(300, flat: true), points(100, flat: true)) == nil)
        precondition(fit(train, points(100, shift: 0.4)) == nil)
        precondition(fit(Array(train.prefix(20)), validation) == nil)
        // Even a dominant, accurate background must not validate a wrong foreground range.
        let far = S(relative: 6.5, inverseZ: 0.5), near = S(relative: 8, inverseZ: 1)
        precondition(fit(Array(repeating: far,count: 180) + Array(repeating: near,count: 120),
                         Array(repeating: far,count: 90) + Array(repeating: S(relative:7.1,inverseZ:1),count:10)) == nil)
        print("checked global calibration: scale/shift, 20% outliers, reversed, flat, independent holdout mismatch, coverage, bad minority layer")

        // Optional empirical check: 256x192 depth (metres) and co-registered 512x384 model output, raw little-endian float32.
        guard CommandLine.arguments.count == 3 else { return }
        func floats(_ name: String) throws -> [Float] {
            let bytes = try Data(contentsOf: URL(fileURLWithPath: name))
            return bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let z = try floats(CommandLine.arguments[1]), relative = try floats(CommandLine.arguments[2])
        let w = 256, h = 192
        precondition(z.count == w*h && relative.count == 4*w*h)
        func buffer(_ format: OSType) -> CVPixelBuffer {
            var out: CVPixelBuffer?
            precondition(CVPixelBufferCreate(nil, w, h, format, nil, &out) == kCVReturnSuccess)
            return out!
        }
        let d = buffer(kCVPixelFormatType_DepthFloat32), c = buffer(kCVPixelFormatType_OneComponent8)
        CVPixelBufferLockBaseAddress(d, []); CVPixelBufferLockBaseAddress(c, [])
        for y in 0..<h {
            let depth = (CVPixelBufferGetBaseAddress(d)! + y*CVPixelBufferGetBytesPerRow(d)).assumingMemoryBound(to: Float.self)
            let conf = (CVPixelBufferGetBaseAddress(c)! + y*CVPixelBufferGetBytesPerRow(c)).assumingMemoryBound(to: UInt8.self)
            for x in 0..<w { depth[x] = z[y*w+x]; conf[x] = z[y*w+x] > 0 ? 2 : 0 }
        }
        CVPixelBufferUnlockBaseAddress(c, []); CVPixelBufferUnlockBaseAddress(d, [])
        if let result = DepthFusionCalibration.estimate(relative: relative, width: 512, height: 384,
                                                       depth: d, confidence: c, minDepth: 0.15, maxDepth: 4.5) {
            print("accepted scale \(result.x) shift \(result.y) inverse range \(result.z) \(result.w)")
        } else { print("rejected") }
    }
}
