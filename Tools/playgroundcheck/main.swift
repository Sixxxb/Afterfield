import Foundation
import Metal
guard CommandLine.arguments.count == 2, let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else { fatalError("Expected a Metal library and an Apple GPU.") }
let library = try device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let gpu = try PlaygroundGPU(device: device,library: library)
checkDepth(device,queue,gpu)
checkDynamics()
checkDriveStick()
checkCockpitAndScale()
checkProbes(device,queue,gpu)
checkCarOcclusion(device,queue,gpu)
