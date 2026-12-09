// v9: the adaptive probe in LiveTrainingBudget against a toy GPU: the display misses frames once training
// asks for more than `capacity` it/s. The probe must climb well above the old 15 it/s floor, settle near the
// capacity, and keep the late fraction low.
import Foundation

var budget = LiveTrainingBudget()
let capacity = 45.0
var late = 0.0, t = 0.0, sumRate = 0.0, lateFrames = 0, frames = 0
var rate = 0.0
while t < 30 {
    rate = budget.rate(at: t, displayLoad: 950, lateFraction: late, estimatedGPU: 16, estimatedWall: 16,
                       share: 0.5, maximumRate: 150, thermalFactor: 1, adaptive: true)
    // one 60 Hz frame
    let missed = rate > capacity && Double.random(in: 0..<1) < min(1, (rate - capacity) / capacity) ? 1.0 : 0.0
    late = 0.967 * late + 0.033 * missed
    if t > 10 { sumRate += rate; frames += 1; lateFrames += Int(missed) }
    t += 1.0 / 60
}
let mean = sumRate / Double(frames), lateShare = Double(lateFrames) / Double(frames)
print(String(format: "adaptive: mean %.1f it/s (capacity %.0f, old floor 15), late frames %.2f %%", mean, capacity, 100 * lateShare))
precondition(mean > 30, "probe did not climb")
precondition(lateShare < 0.03, "too many late frames")
var off = LiveTrainingBudget()
let old = off.rate(at: 0, displayLoad: 950, lateFraction: 0, estimatedGPU: 16, estimatedWall: 16, share: 0.5,
                   maximumRate: 150, thermalFactor: 1)
precondition(abs(old - 15) < 0.001, "adaptive off must keep the v8.1 behaviour")
print("PASS adaptive training budget")
