import Foundation

/// Preserve the metered shutter × ISO exposure while shortening the shutter as far as this format allows.
enum CaptureExposure {
    static func motionLimited(seconds: Double, iso: Float, targetSeconds: Double,
                              minimumSeconds: Double, minimumISO: Float, maximumISO: Float)
        -> (seconds: Double, iso: Float)? {
        guard seconds.isFinite, iso.isFinite, targetSeconds.isFinite, minimumSeconds.isFinite,
              seconds > 0, iso > 0, targetSeconds > 0, minimumSeconds > 0,
              minimumISO > 0, maximumISO >= minimumISO, maximumISO.isFinite else { return nil }
        let exposure = seconds * Double(iso)
        let shutter = min(seconds, max(targetSeconds, minimumSeconds, exposure / Double(maximumISO)))
        return (shutter, min(maximumISO, max(minimumISO, Float(exposure / shutter))))
    }
}
