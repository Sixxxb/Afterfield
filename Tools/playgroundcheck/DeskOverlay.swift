import Foundation
import Metal

/// The RGB-D screenshot harness calls this after projection and the indirect sort. Physics and
/// drawing are production implementations. Only the negative control clears the measured depth.
final class DeskOverlay {
    private let gpu: PlaygroundGPU
    private let depth: MTLTexture
    private var car = PlaygroundCarController()
    private let overlay: String
    init(device: MTLDevice, queue: MTLCommandQueue, world: MTLBuffer, count: Int, splats: MTLBuffer,
         order: MTLBuffer, visible: MTLBuffer, args: MTLBuffer, camera: DisplayCamera, ewa: Bool) throws {
        let lib = try device.makeLibrary(URL: URL(fileURLWithPath: "play.metallib"))
        gpu = try PlaygroundGPU(device: device,library: lib)
        let spot = CommandLine.arguments[7]
        overlay = CommandLine.arguments[8]
        let c = try String(contentsOfFile: spot+".spot",encoding:.utf8).split(separator:" ").map {Float($0)!}
        car.drop(at: SIMD3(c[0],c[1],c[2]),heading: 1.23)
        var contacts: PlaygroundContacts?
        for _ in 0..<95 {
            let cb = queue.makeCommandBuffer()!, ready = DispatchSemaphore(value: 0)
            precondition(gpu.encodeProbes(commandBuffer: cb,gaussians: world,count: count,car: car) {
                contacts = $0
                ready.signal()
            })
            cb.commit()
            precondition(ready.wait(timeout: .now()+5) == .success)
            car.step(deltaTime: 1/60,drive: .zero,contacts: contacts)
        }
        let cb = queue.makeCommandBuffer()!
        depth = gpu.encodeDepth(commandBuffer: cb,splats: splats,order: order,visibleCount: visible,
                                countOffset: 0,drawArgs: args,argsOffset: 0,camera: camera,ewa: ewa)!
        cb.commit(); cb.waitUntilCompleted()
        precondition(cb.status == .completed && car.grounded)
    }
    func draw(_ cb: MTLCommandBuffer, target: MTLTexture, camera: DisplayCamera) {
        if overlay == "empty" { return }
        if overlay == "no-occlusion" {
            let clear = MTLRenderPassDescriptor()
            let att = clear.colorAttachments[0]!
            att.texture = depth
            att.clearColor = MTLClearColorMake(100000,0,0,0)
            att.loadAction = .clear
            att.storeAction = .store
            cb.makeRenderCommandEncoder(descriptor: clear)!.endEncoding()
        }
        precondition(gpu.drawCar(commandBuffer: cb,target: target,sceneDepth: depth,camera: camera,car: car))
    }
}
