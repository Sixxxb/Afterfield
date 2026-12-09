import Foundation
import Metal
import simd

// v8.6 procedural sci-fi jungle behind the finger-drawn rift (RiftPortal). Built once per rift on a
// background queue as ordinary GaussianParams, so the live EWA display path renders it unchanged.
final class JungleScene {
    let buffer: MTLBuffer
    let count: Int

    private init(buffer: MTLBuffer, count: Int) {
        self.buffer = buffer
        self.count = count
    }

    /// - origin: rift centre (world). floorY: ground height. forward: horizontal camera -> rift direction.
    /// - clearing: horizontal radius around `camera` kept free of trees, so nothing stands between the phone
    ///   and the window and the user arrives in a small glade.
    static func make(device: MTLDevice, origin: SIMD3<Float>, floorY: Float, forward: SIMD3<Float>,
                     camera: SIMD3<Float>, clearing: Float) -> JungleScene? {
        var b = Builder(seed: 0x5EED_A17E)
        b.build(center: SIMD3(origin.x, floorY, origin.z), camera: SIMD3(camera.x, floorY, camera.z),
                forward: forward, clearing: clearing)
        guard !b.out.isEmpty,
              let buffer = b.out.withUnsafeBytes({ raw in
                  device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
              }) else { return nil }
        buffer.label = "jungle.params"
        return JungleScene(buffer: buffer, count: b.out.count)
    }

    private struct Builder {
        var rng: UInt64
        var out: [GaussianParams] = []
        init(seed: UInt64) { rng = seed; out.reserveCapacity(230_000) }

        // SplitMix64
        mutating func next() -> UInt64 {
            rng &+= 0x9E37_79B9_7F4A_7C15
            var z = rng
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func r() -> Float { Float(next() >> 40) / Float(1 << 24) }
        mutating func r(_ a: Float, _ b: Float) -> Float { a + (b - a) * r() }
        mutating func unit() -> SIMD3<Float> {
            while true {
                let v = SIMD3(r(-1, 1), r(-1, 1), r(-1, 1))
                let l = simd_length(v)
                if l > 0.05 && l <= 1 { return v / l }
            }
        }

        static func logit(_ a: Float) -> Float { let x = min(max(a, 0.01), 0.99); return log(x / (1 - x)) }

        /// A flat surfel (2DGS-style disk; 3rd axis 0.15 x the smaller one, like the trainer) facing `normal`.
        mutating func surfel(_ p: SIMD3<Float>, normal: SIMD3<Float>, sx: Float, sy: Float,
                             color: SIMD3<Float>, alpha: Float, spin: Float? = nil) {
            var q = simd_quatf(from: SIMD3(0, 0, 1), to: simd_normalize(normal))
            q = q * simd_quatf(angle: spin ?? r(0, 2 * .pi), axis: SIMD3(0, 0, 1))
            add(p, scale: SIMD3(sx, sy, 0.15 * min(sx, sy)), q: q, color: color, alpha: alpha)
        }

        mutating func blob(_ p: SIMD3<Float>, radius: Float, color: SIMD3<Float>, alpha: Float) {
            add(p, scale: SIMD3(repeating: radius), q: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), color: color, alpha: alpha)
        }

        mutating func add(_ p: SIMD3<Float>, scale: SIMD3<Float>, q: simd_quatf, color: SIMD3<Float>, alpha: Float) {
            let s = simd_max(scale, SIMD3(repeating: 1.0e-3))
            let c = simd_clamp(color, SIMD3(repeating: 0), SIMD3(repeating: 1))
            out.append(GaussianParams(posOpacity: SIMD4(p, Self.logit(alpha)),
                                      scaleOwner: SIMD4(log(s.x), log(s.y), log(s.z), 0),
                                      rotation: SIMD4(q.real, q.imag.x, q.imag.y, q.imag.z),
                                      color: SIMD4(c, 0)))
        }

        func mixc(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ t: Float) -> SIMD3<Float> { a + (b - a) * t }

        mutating func build(center: SIMD3<Float>, camera: SIMD3<Float>, forward fw: SIMD3<Float>, clearing: Float) {
            let radius: Float = 14
            let up = SIMD3<Float>(0, 1, 0)
            var forward = SIMD3(fw.x, 0, fw.z)
            forward = simd_length(forward) > 1e-3 ? simd_normalize(forward) : SIMD3(0, 0, -1)
            let floorY = center.y
            func ground(_ x: Float, _ z: Float) -> Float {
                floorY + 0.06 * sin(0.9 * x + 0.4) * cos(0.7 * z) + 0.03 * sin(2.3 * x + 1.7 * z)
            }

            // --- ground: moss with sparse glowing patches
            let mossDark = SIMD3<Float>(0.045, 0.12, 0.10), mossLight = SIMD3<Float>(0.10, 0.24, 0.17)
            let glowMoss = SIMD3<Float>(0.16, 0.62, 0.55)
            for _ in 0..<48_000 {
                let a = r(0, 2 * .pi), d = radius * sqrt(r())
                let x = center.x + d * cos(a), z = center.z + d * sin(a)
                let patch = 0.5 + 0.5 * sin(1.3 * x) * sin(1.1 * z + 0.6)
                var col = mixc(mossDark, mossLight, r() * patch)
                if r() < 0.025 { col = mixc(col, glowMoss, r(0.5, 1)) }
                let n = simd_normalize(up + 0.25 * SIMD3(r(-1, 1), 0, r(-1, 1)))
                let s = r(0.05, 0.10)
                surfel(SIMD3(x, ground(x, z), z), normal: n, sx: s, sy: s * r(0.6, 1), color: col, alpha: r(0.85, 0.98))
            }

            // --- trees
            var trees: [SIMD2<Float>] = []
            var tries = 0
            while trees.count < 70 && tries < 4000 {
                tries += 1
                let a = r(0, 2 * .pi), d = radius * sqrt(r(0.02, 1))
                let p = SIMD2(center.x + d * cos(a), center.z + d * sin(a))
                if simd_distance(p, SIMD2(camera.x, camera.z)) < clearing + 0.6 { continue }
                if trees.contains(where: { simd_distance($0, p) < 1.3 }) { continue }
                trees.append(p)
            }
            let bark = SIMD3<Float>(0.10, 0.085, 0.11), barkMoss = SIMD3<Float>(0.07, 0.22, 0.16)
            let vein = SIMD3<Float>(0.40, 0.92, 0.88)
            let leafA = SIMD3<Float>(0.05, 0.28, 0.19), leafB = SIMD3<Float>(0.24, 0.62, 0.43)
            let leafViolet = SIMD3<Float>(0.40, 0.34, 0.70)
            for (ti, t) in trees.enumerated() {
                let h = r(4.0, 9.0), rad = r(0.12, 0.34)
                let lean = SIMD2(r(-0.25, 0.25), r(-0.25, 0.25))
                let glowing = ti % 4 == 0
                let base = SIMD3(t.x, ground(t.x, t.y) - 0.05, t.y)
                let rings = Int(h / 0.09)
                for k in 0..<rings {
                    let v = Float(k) / Float(rings)
                    let y = v * h
                    let off = lean * v * v * h * 0.25
                    let rr = rad * (1.25 - 0.45 * v) * (k < 3 ? 1.5 - 0.17 * Float(k) : 1)
                    let around = max(6, Int(2 * .pi * rr / 0.07))
                    for j in 0..<around {
                        let a = (Float(j) + r(0, 0.6)) / Float(around) * 2 * .pi
                        let n = SIMD3(cos(a), 0, sin(a))
                        let p = base + SIMD3(off.x, y, off.y) + rr * n
                        var col = mixc(bark, barkMoss, max(0, sin(a * 2 + v * 5)) * r(0.4, 1))
                        if glowing && abs(sin(a * 1 - v * 14 + Float(ti))) < 0.08 { col = vein }
                        surfel(p, normal: n, sx: 0.05, sy: 0.07, color: col, alpha: 0.97, spin: 0)
                    }
                }
                // canopy clusters
                let top = base + SIMD3(lean.x * h * 0.25, h, lean.y * h * 0.25)
                let clusters = Int(r(4, 7))
                for _ in 0..<clusters {
                    let cc = top + SIMD3(r(-1.6, 1.6), r(-0.8, 1.0), r(-1.6, 1.6))
                    let cr = r(0.9, 2.2)
                    let violet = r() < 0.18
                    for _ in 0..<230 {
                        let dir = unit()
                        let p = cc + dir * cr * pow(r(), 0.33) * SIMD3(1, 0.55, 1)
                        var col = mixc(leafA, leafB, r() * (0.4 + 0.6 * max(0, dir.y)))
                        if violet { col = mixc(col, leafViolet, r(0.4, 0.9)) }
                        surfel(p, normal: unit(), sx: r(0.06, 0.11), sy: r(0.03, 0.05), color: col, alpha: r(0.7, 0.95))
                    }
                }
                // hanging vines with glowing beads
                if r() < 0.55 {
                    for _ in 0..<Int(r(1, 4)) {
                        let start = top + SIMD3(r(-1.4, 1.4), r(-0.6, 0), r(-1.4, 1.4))
                        let len = r(1.5, start.y - floorY - 0.6)
                        let steps = max(4, Int(len / 0.08))
                        for k in 0..<steps {
                            let y = Float(k) * 0.08
                            let p = start + SIMD3(0.05 * sin(y * 3), -y, 0.05 * cos(y * 2.5))
                            surfel(p, normal: unit(), sx: 0.035, sy: 0.02, color: SIMD3(0.10, 0.32, 0.22), alpha: 0.9)
                        }
                        blob(start + SIMD3(0, -len, 0), radius: 0.025, color: SIMD3(0.65, 1.0, 0.85), alpha: 0.95)
                    }
                }
            }

            // --- ferns
            let fernA = SIMD3<Float>(0.07, 0.36, 0.24), fernB = SIMD3<Float>(0.20, 0.56, 0.36)
            for _ in 0..<360 {
                let a = r(0, 2 * .pi), d = radius * sqrt(r())
                let x = center.x + d * cos(a), z = center.z + d * sin(a)
                if simd_distance(SIMD2(x, z), SIMD2(camera.x, camera.z)) < clearing * 0.7 { continue }
                let root = SIMD3(x, ground(x, z), z)
                let size = r(0.35, 0.9)
                for f in 0..<12 {
                    let fa = Float(f) / 12 * 2 * .pi + r(0, 0.4)
                    let out = SIMD3(cos(fa), 0, sin(fa))
                    for k in 0..<8 {
                        let v = Float(k + 1) / 8
                        let p = root + out * size * v + up * size * (0.9 * v - 0.75 * v * v)
                        let n = simd_normalize(up * 0.7 + out * (v - 0.4))
                        surfel(p, normal: n, sx: 0.07 * (1.1 - v * 0.6), sy: 0.025, color: mixc(fernA, fernB, v * r(0.6, 1)),
                               alpha: 0.92, spin: atan2(out.z, out.x))
                    }
                }
            }

            // --- bioluminescent mushrooms
            let cyanGlow = SIMD3<Float>(0.50, 0.95, 1.0), pinkGlow = SIMD3<Float>(1.0, 0.55, 0.92)
            for i in 0..<240 {
                let base: SIMD2<Float>
                if !trees.isEmpty && r() < 0.6 {
                    let t = trees[Int(r() * Float(trees.count)) % trees.count]
                    let a = r(0, 2 * .pi)
                    base = t + r(0.3, 0.8) * SIMD2(cos(a), sin(a))
                } else {
                    let a = r(0, 2 * .pi), d = radius * sqrt(r())
                    base = SIMD2(center.x + d * cos(a), center.z + d * sin(a))
                }
                let g = ground(base.x, base.y)
                let h = r(0.05, 0.18), capR = r(0.03, 0.08)
                let cap = i % 3 == 0 ? pinkGlow : cyanGlow
                for k in 0..<4 { blob(SIMD3(base.x, g + h * Float(k) / 4, base.y), radius: 0.012, color: SIMD3(0.75, 0.78, 0.82), alpha: 0.9) }
                for k in 0..<8 {
                    let a = Float(k) / 8 * 2 * .pi
                    surfel(SIMD3(base.x + 0.6 * capR * cos(a), g + h, base.y + 0.6 * capR * sin(a)),
                           normal: simd_normalize(up + 0.6 * SIMD3(cos(a), 0, sin(a))), sx: capR * 0.6, sy: capR * 0.5,
                           color: cap, alpha: 0.95)
                }
                blob(SIMD3(base.x, g + h + 0.01, base.y), radius: capR * 0.7, color: cap, alpha: 0.35)   // glow halo
            }

            // --- fireflies / spores
            for _ in 0..<750 {
                let a = r(0, 2 * .pi), d = radius * sqrt(r())
                let p = SIMD3(center.x + d * cos(a), floorY + r(0.3, 3.2), center.z + d * sin(a))
                let warm = r() < 0.7
                blob(p, radius: r(0.012, 0.028), color: warm ? SIMD3(0.95, 1.0, 0.62) : SIMD3(0.70, 0.90, 1.0), alpha: 0.95)
            }

            // --- low mist
            for _ in 0..<520 {
                let a = r(0, 2 * .pi), d = radius * sqrt(r(0.01, 1))
                let p = SIMD3(center.x + d * cos(a), floorY + r(0.1, 1.4), center.z + d * sin(a))
                if simd_distance(SIMD2(p.x, p.z), SIMD2(camera.x, camera.z)) < clearing { continue }
                let s = r(0.5, 1.0)
                add(p, scale: SIMD3(s, s * 0.45, s), q: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                    color: SIMD3(0.36, 0.56, 0.58), alpha: 0.05)
            }
            _ = forward
        }
    }
}
