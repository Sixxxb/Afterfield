import CoreVideo
import Foundation
import ImageIO
import Vision
import simd

/// Observes an existing rear camera stream. No image is saved and no new capture session is opened.
final class HandGestureController {
    private let onOpenPalm: @MainActor () -> Void
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "Afterfield.hand-pose", qos: .utility)
    private let request: VNDetectHumanHandPoseRequest = {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 1
        return request
    }()

    private var enabled = false
    private var generation: UInt = 0
    private var busy = false
    private var lastSubmitted: TimeInterval?
    private var hold = HandPoseHold()

    init(onOpenPalm: @escaping @MainActor () -> Void) {
        self.onOpenPalm = onOpenPalm
    }

    func setEnabled(_ value: Bool) {
        lock.withLock {
            guard enabled != value else { return }
            enabled = value
            generation &+= 1
            lastSubmitted = nil
            hold = HandPoseHold()
        }
    }

    /// Accepts at most four images a second, dropping intervening images while Vision is busy.
    /// Portrait rear ARKit frames use .right. Call setEnabled(false) when leaving review.
    func submit(_ buffer: CVPixelBuffer, timestamp: TimeInterval, orientation: CGImagePropertyOrientation = .right) {
        guard timestamp.isFinite, ProcessInfo.processInfo.thermalState.rawValue < ProcessInfo.ThermalState.serious.rawValue else { return }
        let token: UInt? = lock.withLock {
            guard enabled, !busy else { return nil }
            if let lastSubmitted, timestamp >= lastSubmitted, timestamp - lastSubmitted < 0.245 { return nil }
            self.lastSubmitted = timestamp
            busy = true
            return generation
        }
        guard let token else { return }

        queue.async { [weak self] in
            guard let self else { return }
            defer { self.lock.withLock { self.busy = false } }
            let center: SIMD2<Double>?
            do {
                center = try autoreleasepool {
                    let handler = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: orientation)
                    try handler.perform([self.request])
                    guard let hand = self.request.results?.first else { return nil }
                    let swapped: Bool
                    switch orientation {
                    case .left, .leftMirrored, .right, .rightMirrored: swapped = true
                    default: swapped = false
                    }
                    let width = Double(CVPixelBufferGetWidth(buffer))
                    let height = Double(CVPixelBufferGetHeight(buffer))
                    let size = swapped ? SIMD2(height, width) : SIMD2(width, height)
                    return Self.openHandCenter(hand, size: size)
                }
            } catch {
                // Failure to analyze a frame provides no evidence that the user lowered a hand.
                return
            }
            let fired = self.lock.withLock {
                guard self.enabled, self.generation == token else { return false }
                return self.hold.observe(center, at: timestamp)
            }
            if fired {
                Task { @MainActor [weak self] in
                    guard let self, self.lock.withLock({ self.enabled && self.generation == token }) else { return }
                    self.onOpenPalm()
                }
            }
        }
    }

    private static func openHandCenter(_ hand: VNHumanHandPoseObservation, size: SIMD2<Double>) -> SIMD2<Double>? {
        guard let points = try? hand.recognizedPoints(.all) else { return nil }
        func joint(_ name: VNHumanHandPoseObservation.JointName) -> SIMD2<Double>? {
            guard let point = points[name], point.confidence >= 0.45 else { return nil }
            return SIMD2(point.location.x, point.location.y) * size
        }
        guard let wrist = joint(.wrist), let index = joint(.indexMCP), let pinky = joint(.littleMCP) else { return nil }
        let palmWidth = simd_distance(index, pinky)
        guard palmWidth >= min(size.x, size.y) * 0.055 else { return nil }

        let fingers: [(VNHumanHandPoseObservation.JointName, VNHumanHandPoseObservation.JointName, VNHumanHandPoseObservation.JointName)] = [
            (.indexMCP, .indexPIP, .indexTip), (.middleMCP, .middlePIP, .middleTip),
            (.ringMCP, .ringPIP, .ringTip), (.littleMCP, .littlePIP, .littleTip)
        ]
        for (baseJoint, middleJoint, tipJoint) in fingers {
            guard let base = joint(baseJoint), let middle = joint(middleJoint), let tip = joint(tipJoint) else { return nil }
            let first = middle - base, second = tip - middle
            let lengthProduct = simd_length(first) * simd_length(second)
            guard lengthProduct > 1, simd_dot(first, second) > 0.70 * lengthProduct,
                  simd_distance(tip, wrist) > simd_distance(middle, wrist) + palmWidth * 0.23 else { return nil }
        }
        guard let indexTip = joint(.indexTip), let littleTip = joint(.littleTip),
              simd_distance(indexTip, littleTip) > palmWidth * 0.92 else { return nil }
        return (wrist + (index + pinky) * 0.5) * 0.5 / size
    }
}

/// A held pose emits once. Lowering the hand rearms it; a gap in observations cannot complete a hold.
struct HandPoseHold {
    private var started: TimeInterval?
    private var initialCenter: SIMD2<Double>?
    private var lastObservation: TimeInterval?
    private var released: TimeInterval?
    private var latched = false

    mutating func observe(_ center: SIMD2<Double>?, at time: TimeInterval) -> Bool {
        if let previous = lastObservation, time < previous || time - previous > 0.60 {
            started = nil
            initialCenter = nil
            released = nil
        }
        lastObservation = time
        guard let center else {
            started = nil
            initialCenter = nil
            if released == nil { released = time }
            if let released, time - released >= 0.60 { latched = false }
            return false
        }
        released = nil
        guard !latched else { return false }
        if let initialCenter, let started, simd_distance(initialCenter, center) <= 0.11 {
            if time - started >= 0.65 {
                latched = true
                return true
            }
        } else {
            initialCenter = center
            started = time
        }
        return false
    }
}
