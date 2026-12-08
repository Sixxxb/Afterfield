import Foundation
import Metal
import simd

private struct PlaygroundCarUniforms {
    var centerSteer, rotation, spin, shadow: SIMD4<Float>
}

final class PlaygroundDriveGPU {
    let probe: MTLComputePipelineState
    let pipeline: MTLRenderPipelineState
    let solidDepth: MTLDepthStencilState
    let mesh: MTLBuffer
    let vertexCount: Int
    private let readback: [MTLBuffer]
    private let lock = NSLock()
    private var busy = [false,false]
    var carZ: MTLTexture?

    init(device: MTLDevice, library: MTLLibrary) throws {
        guard let fn = library.makeFunction(name: "probeSplatSurface") else { throw CocoaError(.fileReadCorruptFile) }
        probe = try device.makeComputePipelineState(function: fn)
        let pd = MTLRenderPipelineDescriptor()
        pd.label = "Play vehicle"
        pd.vertexFunction = library.makeFunction(name: "play_car_vertex")
        pd.fragmentFunction = library.makeFunction(name: "play_car_fragment")
        pd.depthAttachmentPixelFormat = .depth32Float
        let color = pd.colorAttachments[0]!
        color.pixelFormat = .rgba16Float
        color.isBlendingEnabled = true
        color.sourceRGBBlendFactor = .one
        color.destinationRGBBlendFactor = .oneMinusSourceAlpha
        color.sourceAlphaBlendFactor = .one
        color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        pipeline = try device.makeRenderPipelineState(descriptor: pd)
        let ds = MTLDepthStencilDescriptor()
        ds.depthCompareFunction = .lessEqual
        ds.isDepthWriteEnabled = true
        precondition(MemoryLayout<PlaygroundMeshVertex>.stride == 48 && MemoryLayout<PlaygroundCarUniforms>.stride == 64)
        let vertices = PlaygroundCarMesh.make()
        guard let depthState = device.makeDepthStencilState(descriptor: ds),
              let vb = vertices.withUnsafeBufferPointer({ ptr in
                  device.makeBuffer(bytes: ptr.baseAddress!, length: ptr.count*MemoryLayout<PlaygroundMeshVertex>.stride,
                                    options: .storageModeShared)
              }),
              let a = device.makeBuffer(length: 32, options: .storageModeShared),
              let b = device.makeBuffer(length: 32, options: .storageModeShared) else { throw CocoaError(.fileReadUnknown) }
        solidDepth = depthState
        mesh = vb
        vertexCount = vertices.count
        readback = [a,b]
    }

    func acquire() -> (Int, MTLBuffer)? {
        lock.lock(); defer { lock.unlock() }
        guard let i = busy.firstIndex(of: false) else { return nil }
        busy[i] = true
        return (i, readback[i])
    }

    func release(_ index: Int) {
        lock.lock()
        busy[index] = false
        lock.unlock()
    }
}

extension PlaygroundGPU {
    @discardableResult
    func encodeProbes(commandBuffer: MTLCommandBuffer, gaussians: MTLBuffer, count: Int,
                      car: PlaygroundCarController, completion: @escaping (PlaygroundContacts) -> Void) -> Bool {
        guard car.isPlaced, count >= 0, count <= gaussians.length/MemoryLayout<GaussianParams>.stride,
              let drive, let (slot, buffer) = drive.acquire() else { return false }
        // This slot cannot be reused until its completion callback has copied all six results.
        let result = buffer.contents().assumingMemoryBound(to: Int32.self)
        for i in 0..<5 { result[i] = PlaygroundContacts.missing }
        result[5] = 0
        if count > 0 {
            guard let e = commandBuffer.makeComputeCommandEncoder() else { drive.release(slot); return false }
            let radius = 0.035 * car.scale, centerRadius = 0.025 * car.scale
            var points = (0..<4).map { SIMD4(car.wheelPosition($0), radius * radius) }
            points.append(SIMD4(car.position, centerRadius * centerRadius))
            points.append(SIMD4(car.bumper, radius * radius))
            points.append(SIMD4(0.11, PlaygroundCarController.stepHeight, 0.14, 0) * car.scale)
            var n = UInt32(count)
            e.label = "Six live terrain probes"
            e.setComputePipelineState(drive.probe)
            e.setBuffer(gaussians, offset: 0, index: 0)
            points.withUnsafeBytes { e.setBytes($0.baseAddress!, length: $0.count, index: 1) }
            e.setBuffer(buffer, offset: 0, index: 2)
            e.setBytes(&n, length: 4, index: 3)
            e.dispatchThreads(MTLSize(width: count,height: 1,depth: 1),
                              threadsPerThreadgroup: MTLSize(width: min(256,drive.probe.maxTotalThreadsPerThreadgroup),
                                                            height: 1,depth: 1))
            e.endEncoding()
        }
        let heading = car.bumperHeading
        commandBuffer.addCompletedHandler { cb in
            let p = buffer.contents().assumingMemoryBound(to: Int32.self)
            let contacts = PlaygroundContacts(wheelMM: SIMD4(p[0],p[1],p[2],p[3]), centerMM: p[4],
                                               obstacles: p[5], probeHeading: heading)
            drive.release(slot)
            if cb.status == .completed { completion(contacts) }
        }
        return true
    }

    @discardableResult
    func drawCar(commandBuffer: MTLCommandBuffer, target: MTLTexture, sceneDepth: MTLTexture,
                 camera: DisplayCamera, car: PlaygroundCarController) -> Bool {
        guard car.isPlaced, target.pixelFormat == .rgba16Float, target.width == sceneDepth.width,
              target.height == sceneDepth.height, target.width == Int(camera.targetSize.x),
              target.height == Int(camera.targetSize.y), let drive else { return false }
        if drive.carZ?.width != target.width || drive.carZ?.height != target.height {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: target.width,
                                                            height: target.height, mipmapped: false)
            d.usage = .renderTarget
            d.storageMode = .memoryless
            drive.carZ = device.makeTexture(descriptor: d)
            drive.carZ?.label = "Play chassis depth"
        }
        guard let carZ = drive.carZ else { return false }
        let pass = MTLRenderPassDescriptor()
        let c = pass.colorAttachments[0]!
        c.texture = target
        c.loadAction = .load
        c.storeAction = .store
        pass.depthAttachment.texture = carZ
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .dontCare
        guard let e = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return false }
        let ground = car.shadowHeight
        let shade = ground.map { max(0,1-max(0,car.position.y-$0)/(0.12*car.scale))*0.34 } ?? 0
        var uniforms = PlaygroundCarUniforms(centerSteer: SIMD4(car.position,car.steeringAngle),
                                            rotation: car.bodyRotation.vector, spin: car.spin,
                                            shadow: SIMD4(ground ?? car.position.y,shade,car.scale,0))
        var camera = camera
        e.label = "Vehicle and contact shadow"
        e.setRenderPipelineState(drive.pipeline)
        e.setVertexBuffer(drive.mesh, offset: 0, index: 0)
        e.setVertexBytes(&camera, length: MemoryLayout<DisplayCamera>.stride, index: 1)
        e.setVertexBytes(&uniforms, length: MemoryLayout<PlaygroundCarUniforms>.stride, index: 2)
        e.setFragmentTexture(sceneDepth, index: 0)
        if shade > 0 { e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6) }
        e.setDepthStencilState(drive.solidDepth)
        e.drawPrimitives(type: .triangle, vertexStart: 6, vertexCount: drive.vertexCount-6)
        e.endEncoding()
        return true
    }
}
