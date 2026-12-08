import Metal

/// Used on the display command queue. The returned full-size depth is linear positive camera Z
/// in metres and remains valid until the next depth pass on this queue.
final class PlaygroundGPU {
    let device: MTLDevice
    let library: MTLLibrary
    private let ewaDepth: MTLRenderPipelineState
    private let surfelDepth: MTLRenderPipelineState
    private(set) lazy var drive: PlaygroundDriveGPU? = try? PlaygroundDriveGPU(device: device, library: library)
    private var sceneDepth: MTLTexture?
    private var depthSums: MTLTexture?

    init(device: MTLDevice, library: MTLLibrary) throws {
        self.device = device
        self.library = library
        func depthPipeline(_ mode: String) throws -> MTLRenderPipelineState {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = "Play depth " + mode
            descriptor.vertexFunction = library.makeFunction(name: "play_depth_" + mode + "_vertex")
            descriptor.fragmentFunction = library.makeFunction(name: "play_depth_" + mode + "_fragment")
            descriptor.colorAttachments[0].pixelFormat = .r32Float
            descriptor.colorAttachments[1].pixelFormat = .rg32Float
            return try device.makeRenderPipelineState(descriptor: descriptor)
        }
        ewaDepth = try depthPipeline("ewa")
        surfelDepth = try depthPipeline("surfel")
    }

    func encodeDepth(commandBuffer: MTLCommandBuffer, splats: MTLBuffer, order: MTLBuffer,
                     visibleCount: MTLBuffer, countOffset: Int, drawArgs: MTLBuffer, argsOffset: Int,
                     camera: DisplayCamera, ewa: Bool) -> MTLTexture? {
        let width = Int(camera.targetSize.x), height = Int(camera.targetSize.y)
        guard width > 0 && height > 0 else { return nil }
        if sceneDepth?.width != width || sceneDepth?.height != height || depthSums == nil {
            let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: width,
                                                             height: height, mipmapped: false)
            td.usage = [.renderTarget, .shaderRead]
            td.storageMode = .private
            sceneDepth = device.makeTexture(descriptor: td)
            sceneDepth?.label = "Play scene median depth"
            td.pixelFormat = .rg32Float
            td.usage = .renderTarget
            td.storageMode = .memoryless
            depthSums = device.makeTexture(descriptor: td)
            depthSums?.label = "Play tile coverage and depth sum"
        }
        guard let sceneDepth, let depthSums else { return nil }
        let pass = MTLRenderPassDescriptor()
        let z = pass.colorAttachments[0]!, sums = pass.colorAttachments[1]!
        z.texture = sceneDepth
        z.loadAction = .clear
        z.clearColor = MTLClearColorMake(100000, 0, 0, 0)
        z.storeAction = .store
        sums.texture = depthSums
        sums.loadAction = .clear
        sums.clearColor = MTLClearColorMake(0, 0, 0, 0)
        sums.storeAction = .dontCare
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return nil }
        encoder.label = "Front-to-back Gaussian median depth"
        encoder.setRenderPipelineState(ewa ? ewaDepth : surfelDepth)
        encoder.setVertexBuffer(splats, offset: 0, index: 0)
        encoder.setVertexBuffer(order, offset: 0, index: 1)
        encoder.setVertexBuffer(visibleCount, offset: countOffset, index: 2)
        if !ewa {
            var nearZ = camera.nearZ
            encoder.setFragmentBytes(&nearZ, length: MemoryLayout<Float>.size, index: 0)
        }
        encoder.drawPrimitives(type: .triangleStrip, indirectBuffer: drawArgs, indirectBufferOffset: argsOffset)
        encoder.endEncoding()
        return sceneDepth
    }
}
