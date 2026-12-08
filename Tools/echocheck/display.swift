import Foundation
import Metal
import simd

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let library = try device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let size = 64

func buffer(_ bytes: Int) -> MTLBuffer {
    device.makeBuffer(length: bytes, options: .storageModeShared)!
}

let params = buffer(2 * MemoryLayout<GaussianParams>.stride)
let gains = buffer(8 * MemoryLayout<Float>.stride)
let splats = buffer(2 * MemoryLayout<DisplaySplat>.stride)
let keys = buffer(8)
let order = buffer(8)
let visible = buffer(4)
let textures = buffer(2 * 48 * MemoryLayout<Float>.stride)
let points = params.contents().bindMemory(to: GaussianParams.self, capacity: 2)
let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm,
                                                           width: size, height: size, mipmapped: false)
descriptor.storageMode = .shared
descriptor.usage = .renderTarget
let target = device.makeTexture(descriptor: descriptor)!
for i in 0..<2 {
    var point = GaussianParams()
    point.posOpacity = SIMD4(0, 0, i == 0 ? 2 : 1, 6)
    point.scaleOwner = SIMD4(log(0.1), log(0.1), log(0.003), 0)
    point.rotation = SIMD4(1, 0, 0, 0)
    point.color = i == 0 ? SIMD4(0.25, 0.15, 0.35, 0) : SIMD4(0.5, 0.1, 0.1, 0)
    points[i] = point
}

func verify(_ prefix: String) throws {
    let isEWA = prefix == "live_ewa"
    let name = isEWA ? "live_ewa_preprocess" : "display_preprocess"
    let prepare = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    let render = MTLRenderPipelineDescriptor()
    render.vertexFunction = library.makeFunction(name: prefix + "_vertex")
    render.fragmentFunction = library.makeFunction(name: prefix + "_fragment")
    let attachment = render.colorAttachments[0]!
    attachment.pixelFormat = .rgba8Unorm
    attachment.isBlendingEnabled = true
    attachment.sourceRGBBlendFactor = .one
    attachment.sourceAlphaBlendFactor = .one
    attachment.destinationRGBBlendFactor = .oneMinusSourceAlpha
    attachment.destinationAlphaBlendFactor = .oneMinusSourceAlpha
    let draw = try device.makeRenderPipelineState(descriptor: render)

    func sample(count: Int, event: SIMD4<Float>) -> [UInt8] {
        var cam = DisplayCamera()
        cam.row0 = SIMD4(1, 0, 0, 0)
        cam.row1 = SIMD4(0, 1, 0, 0)
        cam.row2 = SIMD4(0, 0, 1, 0)
        cam.targetSize = SIMD2(repeating: UInt32(size))
        cam.intrinsics = SIMD4(100, 100, 31.5, 31.5)
        cam.nearZ = 0.05
        cam.farZ = 100
        cam.limX = 0.42
        cam.limY = 0.42
        cam.numGaussians = UInt32(count)
        var reviewEffect = SIMD2<Float>(-1, 15)
        var batchCount: UInt32 = 0
        var echo = event
        visible.contents().storeBytes(of: UInt32(0), as: UInt32.self)
        let cb = queue.makeCommandBuffer()!
        let compute = cb.makeComputeCommandEncoder()!
        compute.setComputePipelineState(prepare)
        compute.setBuffer(params, offset: 0, index: 0)
        compute.setBytes(&cam, length: MemoryLayout.size(ofValue: cam), index: 1)
        compute.setBuffer(splats, offset: 0, index: 2)
        compute.setBuffer(keys, offset: 0, index: 3)
        compute.setBuffer(order, offset: 0, index: 4)
        compute.setBuffer(visible, offset: 0, index: 5)
        compute.setBytes(&reviewEffect, length: 8, index: 6)
        compute.setBuffer(gains, offset: 0, index: 7)
        compute.setBuffer(gains, offset: 0, index: 8)
        compute.setBytes(&batchCount, length: 4, index: 9)
        compute.setBytes(&echo, length: 16, index: 10)
        compute.setBuffer(visible, offset: 0, index: 15)   // v8.1 index-mode inputs (unused in direct mode)
        compute.setBuffer(visible, offset: 0, index: 16)
        compute.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        compute.endEncoding()

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        let encoder = cb.makeRenderCommandEncoder(descriptor: pass)!
        encoder.setRenderPipelineState(draw)
        encoder.setVertexBuffer(splats, offset: 0, index: 0)
        // These two points already have back-to-front source order in one SIMD group.
        encoder.setVertexBuffer(order, offset: 0, index: 1)
        var viewport = SIMD2<Float>(repeating: Float(size))
        encoder.setVertexBytes(&viewport, length: 8, index: 2)
        var fp = DisplayFragParams()
        fp.nearZ = cam.nearZ
        encoder.setFragmentBytes(&fp, length: MemoryLayout.size(ofValue: fp), index: 0)
        encoder.setFragmentBuffer(textures, offset: 0, index: 1)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: count)
        encoder.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        precondition(cb.status == .completed, cb.error.debugDescription)
        precondition(visible.contents().load(as: UInt32.self) == UInt32(count))
        var rgba = [UInt8](repeating: 0, count: 4)
        target.getBytes(&rgba, bytesPerRow: 4, from: MTLRegionMake2D(31, 31, 1, 1), mipmapLevel: 0)
        return rgba
    }

    let off = SIMD4<Float>(0, 0, 0, -1)
    let shell = SIMD4<Float>(0.225, 0, 2, 0.5)
    let outside = SIMD4<Float>(0.34, 0, 2, 0.5)
    let background = sample(count: 1, event: off)
    let glowing = sample(count: 1, event: shell)
    let obscured = sample(count: 2, event: shell)
    let foreground = sample(count: 2, event: off)
    precondition(Int(glowing[1]) - Int(background[1]) > 65)
    precondition(glowing[3] == background[3])
    precondition(sample(count: 1, event: outside) == background)
    precondition((0..<4).allSatisfy { abs(Int(obscured[$0]) - Int(foreground[$0])) <= 5 })
    print("\(prefix) passed shell tint, unchanged coverage, outside shell and foreground occlusion.")
}

try verify("splat")
try verify("live_ewa")
