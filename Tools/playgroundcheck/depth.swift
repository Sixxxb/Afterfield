import Foundation
import Metal
import simd

func checkDepth(_ device: MTLDevice, _ queue: MTLCommandQueue, _ gpu: PlaygroundGPU) {
    // Descending-depth indirect list, same binding layout as the app's compact draw.
    // Per-pixel expected results are computed in near-to-far order.
    typealias Fixture = (hits: [(Float, Float)], expected: Float, pixelX: Int, tilt: Float)
    let tests: [Fixture] = [
        ([], 100000, 16, 0), ([(1, 0.07)], 100000, 16, 0), ([(1, 0.25)], 1, 16, 0),
        ([(1, 0.2), (3, 0.25)], 2, 16, 0), ([(1, 0.4), (3, 0.3)], 3, 16, 0),
        ([(1, 0.75), (3, 0.9)], 1, 16, 0)
    ]
    let tilted: [Fixture] = [([(1,0.9)],1+0.05/(4-17*0.05),17,0.05),
                             ([(1,0.9)],1-0.05/(4-15*0.05),15,0.05)]
    for ewa in [true, false] {
        for (hits, expected, pixelX, tilt) in tests + (ewa ? [] : tilted) {
            let n = max(1, hits.count)
            let splats = device.makeBuffer(length: n*MemoryLayout<DisplaySplat>.stride, options: .storageModeShared)!
            let order = device.makeBuffer(length: n*4, options: .storageModeShared)!
            let ids = order.contents().assumingMemoryBound(to: UInt32.self)
            let output = splats.contents().assumingMemoryBound(to: DisplaySplat.self)
            for (i, hit) in hits.reversed().enumerated() {
                let (z, opacity) = hit
                var splat = DisplaySplat()
                if ewa {
                    splat.bbox = SIMD4(1/32, -1/32, 9, z)
                    splat.h0 = SIMD4(0.5, 0, 0, 0.5)
                    splat.h1.x = opacity
                } else {
                    splat.bbox = SIMD4(0, 0, 1, 1)
                    splat.h0 = SIMD4(4*z, 0, 16*z, z)
                    splat.h1 = SIMD4(0, 4*z, 16*z, 9)
                    splat.h2 = SIMD4(tilt, 0, z, opacity)
                }
                ids[i] = UInt32(i)
                output[i] = splat
            }
            let countAndArgs: [UInt32] = [UInt32(hits.count), 0, 0, 0, 4, UInt32(hits.count), 0, 0]
            let args = device.makeBuffer(bytes: countAndArgs, length: 32, options: .storageModeShared)!
            var camera = DisplayCamera()
            camera.targetSize = SIMD2(32, 32)
            camera.nearZ = 0.05
            let cb = queue.makeCommandBuffer()!
            let depth = gpu.encodeDepth(commandBuffer: cb, splats: splats, order: order, visibleCount: args,
                                        countOffset: 0, drawArgs: args, argsOffset: 16, camera: camera, ewa: ewa)!
            let result = device.makeBuffer(length: 256, options: .storageModeShared)!
            let blit = cb.makeBlitCommandEncoder()!
            blit.copy(from: depth, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: pixelX, y: 16, z: 0),
                      sourceSize: MTLSize(width: 1, height: 1, depth: 1), to: result, destinationOffset: 0,
                      destinationBytesPerRow: 256, destinationBytesPerImage: 256)
            blit.endEncoding()
            cb.commit(); cb.waitUntilCompleted()
            precondition(cb.status == .completed, cb.error.debugDescription)
            let value = result.contents().load(as: Float.self)
            precondition(abs(value-expected) < 0.001, "EWA \(ewa) expected \(expected), saw \(value)")
        }
    }
    print("Both display footprints passed median, fallback, empty/low coverage. Tilted surfel depth varies per ray as predicted.")
}
