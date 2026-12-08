@inline(never) func check(_ ok: Bool, line: Int = #line) {
    if !ok { fatalError("failed at line \(line)") }
}

check(DisplayMode.splat.needsSplats && !DisplayMode.splat.isFree)
check(DisplayMode.free.needsSplats && DisplayMode.free.isFree)

var budget = LiveRenderBudget()
budget.beginScan()
let firstScan = budget.scan
func fallback() -> Bool { budget.usesEllipses(isLive: true, texturesEnabled: true, playgroundOpen: false) }
check(!fallback())
check(budget.usesEllipses(isLive: true, texturesEnabled: true, playgroundOpen: true))
check(budget.usesEllipses(isLive: true, texturesEnabled: false, playgroundOpen: false))
for _ in 0..<11 { budget.recordDetailedFrame(gpuMs: 15, requestedFPS: 60, scan: firstScan) }
check(!fallback())
for _ in 0..<7 { budget.recordDetailedFrame(gpuMs: 5, requestedFPS: 60, scan: firstScan) }
for _ in 0..<11 { budget.recordDetailedFrame(gpuMs: 15, requestedFPS: 60, scan: firstScan) }
check(!fallback())
budget.recordDetailedFrame(gpuMs: 15, requestedFPS: 60, scan: firstScan)
check(fallback() && !budget.usesEllipses(isLive: false, texturesEnabled: true, playgroundOpen: false))
for _ in 0..<60 { budget.recordDetailedFrame(gpuMs: 4, requestedFPS: 60, scan: firstScan) }
check(fallback())
budget.beginScan()
for _ in 0..<12 { budget.recordDetailedFrame(gpuMs: 25, requestedFPS: 60, scan: firstScan) }
check(!fallback())

let clock = PresentationCadence()
clock.reset()
let t = CACurrentMediaTime() + 1
func present(_ ticks: Int, _ source: Double?) {
    clock.record(time: t + Double(ticks) / 60, sourceFrameTimestamp: source)
}
present(0, 10)
present(1, 10)
present(3, 11)
present(5, 12)
present(6, nil)
present(5, 13)   // Callback arrived out of order.
present(10, 13)
let sample = clock.snapshot
check(sample.intervals == 5 && sample.distinctSources == 4)
check(sample.over25 == 3 && sample.over50 == 1 && sample.longestLateRun == 2)
check(sample.medianMs == 33 && sample.p95Ms == 67)
clock.interrupt()
present(100, 100)
check(clock.snapshot.intervals == 5 && clock.snapshot.distinctSources == 5)
clock.reset()
check(clock.snapshot.intervals == 0 && clock.snapshot.distinctSources == 0)
clock.record(time: t + 11, sourceFrameTimestamp: 201, fxMode: 2)
clock.record(time: t + 11.04, sourceFrameTimestamp: 202, fxMode: 2)
clock.record(time: t + 11.08, sourceFrameTimestamp: 203, fxMode: 3)
let vortex = clock.snapshot.perMode[2]
check(vortex.displayed == 2 && vortex.gaps == 1 && vortex.late == 1 && abs(vortex.durationMs - 40) < 0.01)
check(clock.snapshot.perMode[3].displayed == 1 && clock.snapshot.perMode[3].gaps == 0)
print("Startup texture, sustained fallback, actual presentation gaps and distinct AR source cadence passed.")
