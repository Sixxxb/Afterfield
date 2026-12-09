import Foundation

/// GPU time already spent ingesting keyframes decays over one second. Display demand is
/// measured separately, in milliseconds per second at its requested presentation cadence.
///
/// v8.1: online training keeps a guaranteed floor while mapping. The display's measured
/// demand (command-buffer GPU span x fps) overstates what it needs once training runs beside
/// it, because the span also covers time the GPU spent on the other queue. In the baseline-60
/// run it reached ~900 ms/s at ~15 ms/frame and froze training at 692 iterations from 17 s on,
/// while 60 Hz presentation stayed on time. So the floor gives way only to frames that are
/// actually presented late, not to the measured span.
struct LiveTrainingBudget {
    /// Share of each second the floor reserves for training, in GPU ms. GUESS: 25 %.
    static let floorGPUms = 250.0
    /// The floor in iterations per second stays inside this range. GUESS: 5...15 it/s.
    static let floorMinRate = 5.0
    static let floorMaxRate = 15.0
    /// Late-presentation fraction below which the display counts as keeping up. GUESS: 2 %.
    static let lateTolerance = 0.02
    /// At this late fraction the floor has shrunk to a third. GUESS: 12 %.
    static let lateSevere = 0.12

    /// v9: adaptive probe (AIMD on the measured late-presentation fraction). The display's measured demand counts
    /// GPU time it spent waiting for training, so at ~16 ms x 60 Hz it claims the whole GPU and training sat on the
    /// 5-15 it/s floor while presentation stayed on time (baseline-60: 692 iterations in 28 s, frozen from 17 s on).
    /// The probe raises the training rate while frames land on time and cuts it as soon as they start to slip.
    static let probeInterval = 0.25            // s between adjustments (the late EMA spans ~0.5 s)
    static let probeGrow = 1.12                // x per interval (+1 it/s) once the late EMA has decayed below 1 %
    static let probeCut = 0.75                 // x per interval while it is above lateTolerance (one late frame
                                               // lifts the EMA to 3.3 %, so a single slip already backs off)
    private var probeRate = floorMinRate
    private var lastProbe: TimeInterval = 0

    private var ingestLoad = 0.0
    private var lastIngest: TimeInterval?

    mutating func recordIngest(milliseconds: Double, at now: TimeInterval) {
        guard milliseconds.isFinite, milliseconds > 0 else { return }
        ingestLoad = recentIngest(at: now) + milliseconds
        lastIngest = now
    }

    private func recentIngest(at now: TimeInterval) -> Double {
        guard let lastIngest else { return 0 }
        return ingestLoad * exp(-max(0, now-lastIngest))
    }

    /// Iterations per second the floor guarantees for one iteration of the given cost, scaled
    /// down as presentation goes late (x1 at <= 2 % late, x1/3 at >= 12 % late).
    static func floorRate(cost: Double, lateFraction: Double) -> Double {
        let base = min(floorMaxRate, max(floorMinRate, floorGPUms / max(1, cost)))
        let late = lateFraction.isFinite ? max(0, lateFraction) : 0
        let overshoot = (late - lateTolerance) / (lateSevere - lateTolerance)
        let scale = 1 - (2.0 / 3.0) * min(1, max(0, overshoot))
        return base * scale
    }

    mutating func rate(at now: TimeInterval, displayLoad: Double, lateFraction: Double = 0, estimatedGPU: Double,
                       estimatedWall: Double, share: Double, maximumRate: Double, thermalFactor: Double,
                       adaptive: Bool = false) -> Double {
        // A training share of 0 still turns online training off.
        guard share > 0 else { return 0 }
        // Reserve 100 ms/s for unmetered AR/capture work. Scale only genuinely available
        // time by the user's training share.
        let available = max(0, 900 - max(0, displayLoad) - recentIngest(at: now)) * share
        let gpuCost = estimatedGPU > 0 ? estimatedGPU : 8
        // Expensive queue waits during contention should slow the next submission too.
        let cost = max(gpuCost, min(estimatedWall, 2 * gpuCost))
        let measured = available / max(1, cost)
        let floor = LiveTrainingBudget.floorRate(cost: cost, lateFraction: lateFraction)
        guard adaptive else { return thermalFactor * min(maximumRate, max(measured, floor)) }
        if now - lastProbe >= LiveTrainingBudget.probeInterval {
            lastProbe = now
            let late = lateFraction.isFinite ? max(0, lateFraction) : 1
            if late < 0.5 * LiveTrainingBudget.lateTolerance {
                probeRate = min(maximumRate, probeRate * LiveTrainingBudget.probeGrow + 1)
            } else if late > LiveTrainingBudget.lateTolerance {
                probeRate = max(LiveTrainingBudget.floorMinRate, probeRate * LiveTrainingBudget.probeCut)
            }
            // never below what the old rule allowed, so the probe only ever adds training
            probeRate = max(probeRate, min(measured, maximumRate))
        }
        // the user's share still scales the probe (0.5 default -> half of the headroom the probe found is left free)
        let probe = probeRate * min(1, 2 * share)
        return thermalFactor * min(maximumRate, max(measured, floor, probe))
    }
}
