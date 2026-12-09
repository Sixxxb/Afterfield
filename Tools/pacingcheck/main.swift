import Foundation

func close(_ a: Double, _ b: Double) -> Bool { abs(a-b) < 0.0001 }
let now = 100.0
var budget = LiveTrainingBudget()
func offered(_ time: TimeInterval, display: Double, wall: Double = 20, share: Double = 0.5, thermal: Double = 1) -> Double {
    budget.rate(at: time, displayLoad: display, estimatedGPU: 20, estimatedWall: wall,
                share: share, maximumRate: 150, thermalFactor: thermal)
}
precondition(close(offered(now, display: 300), 15))
precondition(offered(now, display: 900) == 0 && offered(now, display: 1200) == 0)
budget.recordIngest(milliseconds: 100, at: now)
precondition(close(offered(now, display: 300), 12.5))
budget.recordIngest(milliseconds: 100, at: now)
precondition(close(offered(now, display: 300), 10))
precondition(offered(now, display: 720) == 0)
precondition(offered(now+1, display: 300) > 13 && offered(now+10, display: 300) > 14.99)
precondition(close(offered(now, display: 300, wall: 120), 5))
precondition(close(offered(now, display: 300, thermal: 0.2), 2))
precondition(offered(now, display: 0, share: 0) == 0)
let cold = budget.rate(at: now, displayLoad: 0, estimatedGPU: 0, estimatedWall: 0, share: 0.5, maximumRate: 6, thermalFactor: 1)
precondition(close(cold, 6))
print("PASS live admission: display saturation, measured ingest bursts, recovery, queue contention, thermal, cold-start ceiling")
