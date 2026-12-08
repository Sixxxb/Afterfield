import Foundation
import simd

enum SpatialFXMode: UInt32, CaseIterable {
    case normal = 0, shockwave, vortex, fold
}

/// Main-thread interaction state. All positions are in the same world coordinates as the map.
final class SpatialFXState {
    private struct Wave {
        var origin: SIMD3<Float>
        var time: Double
        var amplitude: Float
    }

    private(set) var mode = SpatialFXMode.normal
    private var waves: [Wave] = []
    private var center = SIMD3<Float>.zero
    private var axis = SIMD3<Float>(0, 1, 0)
    private var foldForward = SIMD3<Float>(0, 0, -1)
    private var transitionTime = 0.0
    private var transitionStart: Float = 0
    private var foldTarget: Float = 0
    private var foldDuration = 0.5
    private var holdingVortex = false

    init() {
        precondition(MemoryLayout<SpatialFXUniforms>.stride == 208 &&
                     MemoryLayout<SpatialFXUniforms>.alignment == 16 &&
                     MemoryLayout<SpatialWaveGPU>.stride == 32)
        waves.reserveCapacity(4)
    }

    func reset() {
        mode = .normal
        waves.removeAll(keepingCapacity: true)
        holdingVortex = false
        transitionStart = 0
        foldTarget = 0
    }

    func select(_ mode: SpatialFXMode, origin: SIMD3<Float>, forward: SIMD3<Float>, at time: Double) {
        reset()
        guard time.isFinite && Self.valid(origin) else { return }
        self.mode = mode
        center = origin
        transitionTime = time
        if mode == .fold {
            foldForward = Self.unit(SIMD3(forward.x, 0, forward.z), fallback: SIMD3(0, 0, -1))
            foldTarget = 0.45
            foldDuration = 0.5
        }
    }

    func emitWave(origin: SIMD3<Float>, amplitude: Float, at time: Double) {
        guard mode == .shockwave, time.isFinite, amplitude.isFinite, Self.valid(origin) else { return }
        waves.removeAll { time - $0.time >= 3.5 }
        if waves.count == 4 { waves.removeFirst() }
        waves.append(Wave(origin: origin, time: time, amplitude: min(0.16, max(0.04, amplitude))))
    }

    func beginVortex(center: SIMD3<Float>, axis: SIMD3<Float>, at time: Double) {
        guard mode == .vortex, time.isFinite, Self.valid(center) else { return }
        transitionStart = vortexStrength(at: time)
        transitionTime = time
        holdingVortex = true
        self.center = center
        self.axis = Self.unit(axis, fallback: SIMD3(0, 1, 0))
    }

    func endVortex(at time: Double) {
        guard mode == .vortex, holdingVortex, time.isFinite else { return }
        transitionStart = vortexStrength(at: time)
        transitionTime = time
        holdingVortex = false
    }

    func setCurvature(_ value: Float, at time: Double) {
        guard mode == .fold, value.isFinite, time.isFinite else { return }
        transitionStart = foldCurvature(at: time)
        transitionTime = time
        foldTarget = min(0.65, max(0, value))
        foldDuration = 0.10
    }

    func uniforms(at time: Double) -> SpatialFXUniforms? {
        guard mode != .normal, time.isFinite else { return nil }
        var u = SpatialFXUniforms()
        u.mode = mode.rawValue
        switch mode {
        case .normal:
            return nil
        case .shockwave:
            waves.removeAll { time - $0.time >= 3.5 }
            guard let first = waves.first, first.time <= time else { return nil }
            // Keep every GPU float timestamp close to zero, even after days of system uptime.
            u.currentTime = Float(time - first.time)
            withUnsafeMutableBytes(of: &u.waves) { storage in
                let slots = storage.bindMemory(to: SpatialWaveGPU.self)
                for wave in waves where wave.time <= time {
                    let localTime = Float(wave.time - first.time)
                    slots[Int(u.activeWaveCount)] = SpatialWaveGPU(
                        originStart: SIMD4(wave.origin, localTime),
                        parameters: SIMD4(3.2, wave.amplitude, 0.22, 1.6))
                    u.activeWaveCount += 1
                }
            }
        case .vortex:
            let strength = vortexStrength(at: time)
            guard strength > 0.0001 else { return nil }
            u.vortexCenterRadius = SIMD4(center, 1.1)
            u.vortexAxisStrength = SIMD4(axis, strength)
        case .fold:
            let curvature = foldCurvature(at: time)
            guard curvature > 0.0001 else { return nil }
            u.foldOriginStart = SIMD4(center, 1)
            u.foldForwardCurvature = SIMD4(foldForward, curvature)
        }
        return u
    }

    private func vortexStrength(at time: Double) -> Float {
        let elapsed = max(0, time - transitionTime)
        if holdingVortex {
            return transitionStart + (1 - transitionStart) * Self.smooth(elapsed / 0.26)
        }
        guard elapsed < 0.56 && transitionStart > 0 else { return 0 }
        let oscillation = cos(10 * elapsed)
        return transitionStart * Float(exp(-9 * elapsed) * oscillation * oscillation)
    }

    private func foldCurvature(at time: Double) -> Float {
        transitionStart + (foldTarget - transitionStart) * Self.smooth((time - transitionTime) / foldDuration)
    }

    private static func smooth(_ t: Double) -> Float {
        let t = Float(max(0, min(1, t)))
        return t * t * (3 - 2 * t)
    }

    private static func valid(_ point: SIMD3<Float>) -> Bool {
        point.x.isFinite && point.y.isFinite && point.z.isFinite
    }

    private static func unit(_ v: SIMD3<Float>, fallback: SIMD3<Float>) -> SIMD3<Float> {
        let length = simd_length(v)
        return length.isFinite && length > 0.0001 ? v / length : fallback
    }
}
