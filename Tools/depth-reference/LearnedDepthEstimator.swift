import CoreImage
import CoreML
import CoreVideo
import Foundation
import OSLog

struct LearnedDepthFrame {
    let timestamp: TimeInterval
    let width: Int
    let height: Int
    /// Raw model units, increasing toward the camera. Rows follow the original capturedImage.
    let relativeInverseDepth: [Float]
}

/// The AR session submits selected keyframes. Model loading, prediction and resampling run off its queue.
final class LearnedDepthEstimator {
    private static let modelWidth = 518
    private static let modelHeight = 392
    private static let log = Logger(subsystem: "com.sixxxb.Afterfield", category: "LearnedDepth")

    private let modelURL: URL?
    private let queue = DispatchQueue(label: "Afterfield.learned-depth", qos: .utility)
    private let lock = NSLock()
    private var busy = false
    private var warmed = false
    private var generation: UInt = 0
    private var lastTimestamp: TimeInterval?
    private var retryAfter: TimeInterval = 0

    // These resources belong to the serial inference queue.
    private var model: MLModel?
    private var inputBuffer: CVPixelBuffer?
    private lazy var context = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!

    init(modelURL: URL? = Bundle.main.url(forResource: "DepthAnythingV2SmallF16P6", withExtension: "mlmodelc")) {
        self.modelURL = modelURL
    }

    /// Warms the model with a neutral image before the first keyframe. Never queues a frame behind it.
    func prepare() {
        guard modelURL != nil, Self.minimumInterval != nil else { return }
        let accepted = lock.withLock {
            guard !busy, !warmed, ProcessInfo.processInfo.systemUptime >= retryAfter else { return false }
            busy = true
            return true
        }
        guard accepted else { return }
        queue.async {
            do {
                try autoreleasepool {
                    let input = try self.modelInput()
                    let image = CIImage(color: CIColor(red: 0.5, green: 0.5, blue: 0.5))
                    self.context.render(image, to: input, bounds: Self.modelBounds, colorSpace: self.colorSpace)
                    _ = try self.predict(input)
                }
                self.lock.withLock { self.warmed = true }
            } catch {
                self.recordFailure(error)
            }
            self.lock.withLock { self.busy = false }
        }
    }

    /// On acceptance calls completion once on the utility queue. Busy, hot, and throttled frames are dropped.
    @discardableResult
    func submit(_ image: CVPixelBuffer, timestamp: TimeInterval, outputWidth: Int, outputHeight: Int,
                completion: @escaping (LearnedDepthFrame?) -> Void) -> Bool {
        guard modelURL != nil, timestamp.isFinite, let interval = Self.minimumInterval,
              outputWidth > 0, outputHeight > 0,
              outputWidth <= CVPixelBufferGetWidth(image), outputHeight <= CVPixelBufferGetHeight(image) else { return false }
        let token: UInt? = lock.withLock {
            guard !busy, ProcessInfo.processInfo.systemUptime >= retryAfter else { return nil }
            if let lastTimestamp, timestamp >= lastTimestamp, timestamp - lastTimestamp < interval { return nil }
            busy = true
            lastTimestamp = timestamp
            return generation
        }
        guard let token else { return false }
        queue.async {
            var frame: LearnedDepthFrame?
            do {
                if Self.minimumInterval != nil, self.lock.withLock({ token == self.generation }) {
                    frame = try autoreleasepool {
                        try self.estimate(image, timestamp: timestamp, width: outputWidth, height: outputHeight)
                    }
                }
            } catch {
                self.recordFailure(error)
            }
            let current = self.lock.withLock {
                self.busy = false
                if frame != nil { self.warmed = true }
                return self.generation == token
            }
            completion(current ? frame : nil)
        }
        return true
    }

    func reset() {
        lock.withLock {
            generation &+= 1
            lastTimestamp = nil
        }
    }

    private static var minimumInterval: TimeInterval? {
        let process = ProcessInfo.processInfo
        switch process.thermalState {
        case .nominal: return process.isLowPowerModeEnabled ? 1.0 : 0.25
        case .fair: return process.isLowPowerModeEnabled ? 1.0 : 0.5
        default: return nil
        }
    }

    private func recordFailure(_ error: Error) {
        Self.log.error("Depth estimation failed: \(error.localizedDescription, privacy: .public)")
        lock.withLock { retryAfter = ProcessInfo.processInfo.systemUptime + 5 }
    }

    private static var modelBounds: CGRect {
        CGRect(x: 0, y: 0, width: modelWidth, height: modelHeight)
    }

    private enum EstimationError: Error { case missingModel, inputBufferUnavailable, unexpectedOutput }

    private func modelInput() throws -> CVPixelBuffer {
        if let inputBuffer { return inputBuffer }
        var buffer: CVPixelBuffer?
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Int]] as CFDictionary
        let status = CVPixelBufferCreate(nil, Self.modelWidth, Self.modelHeight, kCVPixelFormatType_32BGRA,
                                         attributes, &buffer)
        guard status == kCVReturnSuccess, let buffer else { throw EstimationError.inputBufferUnavailable }
        self.inputBuffer = buffer
        return buffer
    }

    private func predict(_ input: CVPixelBuffer) throws -> CVPixelBuffer {
        if model == nil {
            guard let modelURL else { throw EstimationError.missingModel }
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndNeuralEngine
            model = try MLModel(contentsOf: modelURL, configuration: config)
        }
        let features = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: input)])
        guard let output = try model?.prediction(from: features).featureValue(for: "depth")?.imageBufferValue,
              CVPixelBufferGetPixelFormatType(output) == kCVPixelFormatType_OneComponent16Half,
              CVPixelBufferGetWidth(output) == Self.modelWidth,
              CVPixelBufferGetHeight(output) == Self.modelHeight else { throw EstimationError.unexpectedOutput }
        return output
    }

    private func estimate(_ source: CVPixelBuffer, timestamp: TimeInterval, width: Int, height: Int) throws -> LearnedDepthFrame {
        let input = try modelInput()
        let image = CIImage(cvPixelBuffer: source)
        let scale = min(Self.modelBounds.width / image.extent.width, Self.modelBounds.height / image.extent.height)
        let used = CGSize(width: image.extent.width * scale, height: image.extent.height * scale)
        let pad = CGPoint(x: (Self.modelBounds.width - used.width) / 2, y: (Self.modelBounds.height - used.height) / 2)
        let transform = CGAffineTransform(a: scale, b: 0, c: 0, d: scale,
                                          tx: pad.x - scale * image.extent.minX, ty: pad.y - scale * image.extent.minY)
        // Edge replication fills wide/portrait letterboxes without cropping or stretching sensor pixels.
        let padded = image.clampedToExtent().transformed(by: transform).cropped(to: Self.modelBounds)
        context.render(padded, to: input, bounds: Self.modelBounds, colorSpace: colorSpace)
        let output = try predict(input)
        guard CVPixelBufferLockBaseAddress(output, .readOnly) == kCVReturnSuccess else { throw EstimationError.unexpectedOutput }
        defer { CVPixelBufferUnlockBaseAddress(output, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(output)?.assumingMemoryBound(to: UInt16.self) else {
            throw EstimationError.unexpectedOutput
        }
        let stride = CVPixelBufferGetBytesPerRow(output) / MemoryLayout<UInt16>.stride
        let xs = Self.samples(count: width, pad: pad.x, extent: used.width, limit: Self.modelWidth)
        let ys = Self.samples(count: height, pad: pad.y, extent: used.height, limit: Self.modelHeight)
        var values = [Float](repeating: 0, count: width * height)
        for (y, sy) in ys.enumerated() {
            let top = base.advanced(by: sy.lower * stride)
            let bottom = base.advanced(by: sy.upper * stride)
            for (x, sx) in xs.enumerated() {
                let a = Float(Float16(bitPattern: top[sx.lower]))
                let b = Float(Float16(bitPattern: top[sx.upper]))
                let c = Float(Float16(bitPattern: bottom[sx.lower]))
                let d = Float(Float16(bitPattern: bottom[sx.upper]))
                let u = a + (b - a) * sx.fraction
                let v = c + (d - c) * sx.fraction
                values[y * width + x] = u + (v - u) * sy.fraction
            }
        }
        return LearnedDepthFrame(timestamp: timestamp, width: width, height: height, relativeInverseDepth: values)
    }

    private struct Sample { let lower: Int; let upper: Int; let fraction: Float }

    // Pixel centers have a 0.5 offset in both grids. Symmetric padding preserves the raw top-down convention.
    private static func samples(count: Int, pad: CGFloat, extent: CGFloat, limit: Int) -> [Sample] {
        (0..<count).map { i in
            let center = (CGFloat(i) + 0.5) * extent / CGFloat(count) + pad - 0.5
            let position = min(max(center, 0), CGFloat(limit - 1))
            let lower = Int(position)
            return Sample(lower: lower, upper: min(lower + 1, limit - 1), fraction: Float(position - CGFloat(lower)))
        }
    }
}
