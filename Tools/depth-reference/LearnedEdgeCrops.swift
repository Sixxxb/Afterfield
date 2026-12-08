import CoreVideo
import Foundation

/// Locations for spending existing photo-training iterations. All coordinates use the unrotated camera image.
enum LearnedEdgeCrops {
    struct Candidate {
        let uv: SIMD2<Float>
        let score: Float
    }

    static func find(relative: [Float], width pw: Int, height ph: Int, photo: CVPixelBuffer,
                     depth: CVPixelBuffer, confidence: CVPixelBuffer,
                     minDepth: Float, maxDepth: Float, minConfidence: UInt32) -> [SIMD2<Float>] {
        let dw = CVPixelBufferGetWidth(depth), dh = CVPixelBufferGetHeight(depth)
        guard dw >= 9, dh >= 9, pw > dw, ph > dh, pw <= 4096, ph <= 4096, relative.count == pw * ph,
              CVPixelBufferGetPixelFormatType(depth) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8,
              dw == CVPixelBufferGetWidth(confidence), dh == CVPixelBufferGetHeight(confidence),
              CVPixelBufferGetPlaneCount(photo) >= 2 else { return [] }
        let yw = CVPixelBufferGetWidthOfPlane(photo, 0), yh = CVPixelBufferGetHeightOfPlane(photo, 0)
        let aspect = Float(dw) / Float(dh)
        guard abs(Float(pw) / Float(ph) - aspect) < 0.015,
              abs(Float(yw) / Float(yh) - aspect) < 0.015,
              CVPixelBufferLockBaseAddress(photo, .readOnly) == kCVReturnSuccess else { return [] }
        defer { CVPixelBufferUnlockBaseAddress(photo, .readOnly) }
        guard CVPixelBufferLockBaseAddress(depth, .readOnly) == kCVReturnSuccess else { return [] }
        defer { CVPixelBufferUnlockBaseAddress(depth, .readOnly) }
        guard CVPixelBufferLockBaseAddress(confidence, .readOnly) == kCVReturnSuccess else { return [] }
        defer { CVPixelBufferUnlockBaseAddress(confidence, .readOnly) }
        guard let z = CVPixelBufferGetBaseAddress(depth)?.assumingMemoryBound(to: Float.self),
              let c = CVPixelBufferGetBaseAddress(confidence)?.assumingMemoryBound(to: UInt8.self),
              let y = CVPixelBufferGetBaseAddressOfPlane(photo, 0)?.assumingMemoryBound(to: UInt8.self) else { return [] }
        let ds = CVPixelBufferGetBytesPerRow(depth) / MemoryLayout<Float>.size
        let cs = CVPixelBufferGetBytesPerRow(confidence), ys = CVPixelBufferGetBytesPerRowOfPlane(photo, 0)
        let predictionScale = SIMD2(Float(pw) / Float(dw), Float(ph) / Float(dh))
        let photoScale = SIMD2(Float(yw) / Float(dw), Float(yh) / Float(dh))
        // A relative contrast threshold needs the frame's scale. Percentiles ignore noisy outliers.
        var range = [Float]()
        for v in stride(from: ph / 32, to: ph, by: max(1,ph/16)) {
            for u in stride(from: pw / 48, to: pw, by: max(1,pw/24)) {
                let value = relative[v*pw+u]
                if value.isFinite { range.append(value) }
            }
        }
        guard range.count >= 48 else { return [] }
        range.sort()
        let span = range[range.count*9/10]-range[range.count/10]
        guard span.isFinite else { return [] }
        let requiredContrast = max(0.025 * span, 1e-6 * max(1, abs(range[range.count/2])))
        let requiredConfidence = max(1, minConfidence)
        func measured(_ x: Int, _ v: Int) -> Float {
            let d = z[v*ds+x]
            return UInt32(c[v*cs+x]) >= requiredConfidence && d > minDepth && d < maxDepth ? d : 0
        }
        func relativeAt(_ q: SIMD2<Float>) -> Float {
            let p = q * predictionScale - 0.5
            let ix = Int(p.x), iy = Int(p.y), ax = p.x-Float(ix), ay = p.y-Float(iy)
            let j = iy*pw+ix
            return (1-ay)*((1-ax)*relative[j]+ax*relative[j+1]) + ay*((1-ax)*relative[j+pw]+ax*relative[j+pw+1])
        }
        func lumaAt(_ q: SIMD2<Float>) -> Float {
            let p = q * photoScale - 0.5
            let ix = Int(p.x), iy = Int(p.y), ax = p.x-Float(ix), ay = p.y-Float(iy)
            let j = iy*ys+ix
            return ((1-ay)*((1-ax)*Float(y[j])+ax*Float(y[j+1])) +
                     ay*((1-ax)*Float(y[j+ys])+ax*Float(y[j+ys+1]))) / 255
        }
        var best = [Candidate?](repeating: nil, count: 12)
        var support = [Int](repeating: 0, count: best.count)
        var lastRay = [Int](repeating: -1, count: best.count)
        let step = max(3, max(dw/64, dh/48))
        for (row, v) in stride(from: 3, to: dh-3, by: step).enumerated() {
            for x in stride(from: 3 + row % step, to: dw-3, by: step) {
                for axis in 0..<2 {
                    let dx = axis==0 ? 1 : 0, dy = axis==0 ? 0 : 1
                    let za = measured(x-dx,v-dy), zb = measured(x+dx,v+dy)
                    let gap = abs(za-zb)
                    guard za > 0, zb > 0, gap > 0.06 + 0.045 * min(za,zb),
                          abs(measured(x-2*dx,v-2*dy)-za) < 0.012+0.02*za,
                          abs(measured(x+2*dx,v+2*dy)-zb) < 0.012+0.02*zb else { continue }
                    let center = SIMD2(Float(x)+0.5, Float(v)+0.5), dir = SIMD2(Float(dx),Float(dy))
                    let sign: Float = za > zb ? 1 : -1
                    var prior = relativeAt(center-dir), luma = lumaAt(center-dir)
                    let first = prior
                    var strongest: Float = 0, colorJump: Float = 0, depthIndex = 0, colorIndex = 0
                    for j in 1...4 {
                        let loc = center + dir * (0.5*Float(j)-1)
                        let next = relativeAt(loc), photoValue = lumaAt(loc)
                        let contrast = (next-prior)*sign, brightness = abs(photoValue-luma)
                        if contrast > strongest { strongest = contrast; depthIndex = j }
                        if brightness > colorJump { colorJump = brightness; colorIndex = j }
                        prior = next; luma = photoValue
                    }
                    let contrast = (prior-first)*sign
                    guard contrast.isFinite, contrast > requiredContrast, strongest > 0.32*contrast,
                          colorJump >= 0.045, abs(depthIndex-colorIndex) <= 1 else { continue }
                    let location = center + dir * (0.5*Float(colorIndex)-1.25)
                    let uv = location / SIMD2(Float(dw),Float(dh))
                    let index = min(2,Int(uv.y*3))*4+min(3,Int(uv.x*4))
                    let score = min(gap/min(za,zb),0.8) * colorJump * min(strongest/requiredContrast,6)
                    // Require support at multiple sensor locations; x/y tests at one ray count only once.
                    let ray = v*dw+x
                    if ray != lastRay[index] { support[index] += 1; lastRay[index] = ray }
                    if score > (best[index]?.score ?? 0) { best[index] = Candidate(uv: uv, score: score) }
                }
            }
        }
        let supported = best.indices.compactMap { i -> Candidate? in
            guard support[i] >= 2, let winner = best[i] else { return nil }
            return Candidate(uv: winner.uv, score: winner.score * sqrt(Float(min(9,support[i]))))
        }
        return supported.sorted { $0.score > $1.score }.map(\.uv)
    }

    static func origin(center: SIMD2<Float>, width: Int, height: Int, cropWidth: Int, cropHeight: Int) -> (Int, Int) {
        let x = min(max(0, Int(center.x*Float(width))-cropWidth/2), width-cropWidth)
        let y = min(max(0, Int(center.y*Float(height))-cropHeight/2), height-cropHeight)
        return (x,y)
    }
}
