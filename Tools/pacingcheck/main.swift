import Foundation

func close(_ a: Double, _ b: Double) -> Bool { abs(a-b) < 0.0001 }
let now = 100.0
var budget = LiveTrainingBudget()
func offered(_ time: TimeInterval, display: Double, late: Double = 0, wall: Double = 20, share: Double = 0.5, thermal: Double = 1) -> Double {
    budget.rate(at: time, displayLoad: display, lateFraction: late, estimatedGPU: 20, estimatedWall: wall,
                share: share, maximumRate: 150, thermalFactor: thermal)
}
// Measured headroom above the floor behaves as before.
precondition(close(offered(now, display: 300), 15))
// v8.1 floor: a display whose measured span fills the second, but which presents on time,
// still leaves 250 ms/s / 20 ms = 12.5 it/s for training (was 0, the baseline-60 freeze).
precondition(close(offered(now, display: 900), 12.5) && close(offered(now, display: 1200), 12.5))
// Frames actually going late shrink the floor: x1 at 2 %, x2/3 at 7 %, x1/3 at >= 12 %.
precondition(close(offered(now, display: 900, late: 0.02), 12.5))
precondition(close(offered(now, display: 900, late: 0.07), 12.5 * 2 / 3))
precondition(close(offered(now, display: 900, late: 0.5), 12.5 / 3))
// The floor stays inside 5...15 it/s whatever an iteration costs.
precondition(close(LiveTrainingBudget.floorRate(cost: 5, lateFraction: 0), 15))
precondition(close(LiveTrainingBudget.floorRate(cost: 100, lateFraction: 0), 5))
budget.recordIngest(milliseconds: 100, at: now)
precondition(close(offered(now, display: 300), 12.5))
budget.recordIngest(milliseconds: 100, at: now)
precondition(close(offered(now, display: 300), 12.5))   // 10 measured, floor 12.5 wins
precondition(close(offered(now, display: 720), 12.5))   // was 0
precondition(offered(now+1, display: 300) > 13 && offered(now+10, display: 300) > 14.99)
// Queue contention: wall 120 ms -> cost 40 ms -> measured 5, floor 250/40 = 6.25.
precondition(close(offered(now, display: 300, wall: 120), 6.25))
precondition(close(offered(now, display: 300, thermal: 0.2), 3))
precondition(offered(now, display: 0, share: 0) == 0)    // a training share of 0 still turns it off
let cold = budget.rate(at: now, displayLoad: 0, estimatedGPU: 0, estimatedWall: 0, share: 0.5, maximumRate: 6, thermalFactor: 1)
precondition(close(cold, 6))
print("PASS live admission: training floor under display saturation, late-frame backoff, ingest bursts, recovery, queue contention, thermal, cold-start ceiling")
