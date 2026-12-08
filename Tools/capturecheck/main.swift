import Foundation

func check(_ seconds: Double, _ iso: Float, _ expectedSeconds: Double, _ expectedISO: Float,
           minSeconds: Double = 0.0001, target: Double = 0.01) {
    let value = CaptureExposure.motionLimited(seconds: seconds, iso: iso, targetSeconds: target,
                                              minimumSeconds: minSeconds, minimumISO: 32, maximumISO: 1600)!
    precondition(abs(value.seconds - expectedSeconds) < 0.000001 && abs(value.iso - expectedISO) < 0.01)
    precondition(abs(value.seconds * Double(value.iso) - seconds * Double(iso)) < 0.00001)
}

check(0.03, 100, 0.01, 300)
check(1.0 / 30, 800, 1.0 / 60, 1600)
check(0.03, 1600, 0.03, 1600)
check(0.02, 100, 0.016, 125, minSeconds: 0.016)
check(0.005, 120, 0.005, 120)
precondition(CaptureExposure.motionLimited(seconds: .nan, iso: 100, targetSeconds: 0.01,
                                          minimumSeconds: 0.001, minimumISO: 32, maximumISO: 1600) == nil)
print("Exposure lock preserves the metered shutter × ISO at both sensitivity limits.")
