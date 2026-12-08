import Foundation
import simd

@main
struct SpatialStateChecks {
    static func main() {
        let fx = SpatialFXState()
        let origin = SIMD3<Float>(1, 2, 3)
        let forward = SIMD3<Float>(3, 17, 4)
        let t = 12_000_000.0
        func close(_ a: Float, _ b: Float) -> Bool { abs(a - b) < 0.0001 }

        precondition(MemoryLayout<SpatialFXUniforms>.size == 208)
        precondition(MemoryLayout<SpatialFXUniforms>.offset(of: \.vortexCenterRadius) == 16)
        precondition(MemoryLayout<SpatialFXUniforms>.offset(of: \.waves) == 80)
        precondition(fx.uniforms(at: t) == nil)
        fx.select(.shockwave, origin: origin, forward: forward, at: t)
        precondition(fx.uniforms(at: t) == nil)
        for i in 0..<5 {
            fx.emitWave(origin: SIMD3(Float(i), 0, 0), amplitude: i.isMultiple(of: 2) ? 1 : 0,
                        at: t + Double(i) * 0.1)
        }
        let wave = fx.uniforms(at: t + 0.41)!
        precondition(wave.mode == 1 && wave.activeWaveCount == 4 && close(wave.currentTime, 0.31))
        precondition(wave.waves.0.originStart.x == 1 && wave.waves.3.originStart.x == 4)
        precondition(close(wave.waves.3.originStart.w, 0.30))
        precondition(wave.waves.0.parameters == SIMD4(3.2, 0.04, 0.22, 1.6))
        precondition(wave.waves.3.parameters == SIMD4(3.2, 0.16, 0.22, 1.6))
        let tail = fx.uniforms(at: t + 3.72)!
        precondition(tail.activeWaveCount == 2 && tail.waves.0.originStart.x == 3)
        precondition(close(tail.currentTime, 3.42))
        precondition(fx.uniforms(at: t + 4) == nil)

        fx.select(.vortex, origin: origin, forward: forward, at: t)
        precondition(fx.uniforms(at: t) == nil)
        fx.beginVortex(center: origin, axis: .zero, at: t)
        let mid = fx.uniforms(at: t + 0.13)!
        precondition(mid.mode == 2 && mid.vortexCenterRadius == SIMD4(origin, 1.1))
        precondition(mid.vortexAxisStrength.y == 1 && close(mid.vortexAxisStrength.w, 0.5))
        precondition(close(fx.uniforms(at: t + 0.28)!.vortexAxisStrength.w, 1))
        fx.endVortex(at: t + 0.30)
        let released = fx.uniforms(at: t + 0.38)!.vortexAxisStrength.w
        precondition(released > 0 && released < 1)
        fx.beginVortex(center: origin, axis: SIMD3(0, 0, 12), at: t + 0.38)
        precondition(close(fx.uniforms(at: t + 0.38)!.vortexAxisStrength.w, released))
        fx.endVortex(at: t + 0.50)
        precondition(fx.uniforms(at: t + 1.07) == nil)

        fx.select(.fold, origin: origin, forward: forward, at: t)
        precondition(fx.uniforms(at: t) == nil)
        let bent = fx.uniforms(at: t + 0.25)!
        precondition(bent.mode == 3 && bent.foldOriginStart == SIMD4(origin, 1))
        precondition(close(bent.foldForwardCurvature.x, 0.6) && bent.foldForwardCurvature.y == 0)
        precondition(close(bent.foldForwardCurvature.z, 0.8) && close(bent.foldForwardCurvature.w, 0.225))
        precondition(close(fx.uniforms(at: t + 0.50)!.foldForwardCurvature.w, 0.45))
        fx.setCurvature(1.2, at: t + 0.50)
        precondition(close(fx.uniforms(at: t + 0.61)!.foldForwardCurvature.w, 0.65))
        fx.setCurvature(-1, at: t + 0.62)
        precondition(fx.uniforms(at: t + 0.73) == nil)
        fx.select(.shockwave, origin: origin, forward: forward, at: t + 1)
        precondition(fx.uniforms(at: t + 1) == nil)
        fx.reset()
        precondition(fx.mode == .normal && fx.uniforms(at: t + 1) == nil)

        var clap = ShockwaveOnsetDetector()
        for i in 0..<24 { precondition(clap.amplitude(rms: 0.012, at: Double(i) * 0.02) == nil) }
        let first = clap.amplitude(rms: 0.25, at: 0.5)!
        precondition(first >= 0.04 && first <= 0.16)
        precondition(clap.amplitude(rms: 0.62, at: 0.59) == nil)
        precondition(clap.amplitude(rms: 0.80, at: 0.71) == 0.16)
        for i in 0..<30 { precondition(clap.amplitude(rms: 0.16, at: 0.73 + Double(i) * 0.02) == nil) }
        precondition(clap.amplitude(rms: .nan, at: 1.5) == nil)
        precondition(clap.amplitude(rms: 0.7, at: .infinity) == nil)
        var input = ShockwaveOnsetDetector()
        var pcm = [Float](repeating: 0, count: 2 * 1024)
        for i in 0..<1024 { pcm[2 * i + 1] = 1 }
        pcm.withUnsafeBufferPointer { buffer in
            precondition(input.amplitude(channel: buffer.baseAddress!, frames: 1024, stride: 2, at: 1) == nil)
        }
        for i in 32..<96 { pcm[2 * i] = i.isMultiple(of: 2) ? 1 : -1 }
        pcm.withUnsafeBufferPointer { buffer in
            let signal = input.amplitude(channel: buffer.baseAddress!, frames: 1024, stride: 2, at: 2)
            precondition(signal != nil && signal! > 0.04 && signal! < 0.16)
        }
        print("Spatial FX timing, interpolation, ABI, mode transitions, and clap onset checks passed.")
    }
}
