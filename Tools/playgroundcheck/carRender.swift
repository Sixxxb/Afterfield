import Foundation
import Metal
import simd

func checkCarOcclusion(_ device: MTLDevice, _ queue: MTLCommandQueue, _ gpu: PlaygroundGPU) {
    let width = 128, height = 96
    var camera = DisplayCamera()
    camera.row0 = SIMD4(1,0,0,0)
    camera.row1 = SIMD4(0,-1,0,0.024)
    camera.row2 = SIMD4(0,0,1,0)
    camera.intrinsics = SIMD4(500,500,63.5,47.5)
    camera.targetSize = SIMD2(UInt32(width),UInt32(height))
    camera.nearZ = 0.05; camera.farZ = 10
    let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width,
                                                       height: height, mipmapped: false)
    td.usage = [.renderTarget, .shaderRead]
    td.storageMode = .shared
    let target = device.makeTexture(descriptor: td)!
    let splats = device.makeBuffer(length: 2*MemoryLayout<DisplaySplat>.stride, options: .storageModeShared)!
    let gs = splats.contents().assumingMemoryBound(to: DisplaySplat.self)
    for i in 0..<2 {
        var s = DisplaySplat()
        // The near projected Gaussian covers only the left-hand side of the car's silhouette.
        s.bbox = SIMD4(i == 0 ? 0 : -0.57,0,4,i == 0 ? 1.7 : 0.65)
        s.h0 = i == 0 ? SIMD4(10,0,0,10) : SIMD4(1.15,0,0,2)
        s.h1.x = 0.98
        gs[i] = s
    }
    let order: [UInt32] = [0,1]
    let indices = device.makeBuffer(bytes:order, length:8, options:.storageModeShared)!
    var car = PlaygroundCarController()
    car.drop(at: SIMD3(0,-0.2,1), heading: 0.27)
    var baseline: [Float16] = []
    var silhouettePixels: [Int] = []
    let passes: [(Float,Int)] = [(0.6,1),(1,1),(1,2),(1.7,1)]
    for (scale,count) in passes {
        car.setScale(scale)
        let a: [UInt32] = [UInt32(count),0,0,0,4,UInt32(count),0,0]
        let args = device.makeBuffer(bytes:a,length:32,options:.storageModeShared)!
        let cb = queue.makeCommandBuffer()!
        let z = gpu.encodeDepth(commandBuffer: cb, splats: splats, order: indices, visibleCount: args,
                                countOffset: 0, drawArgs: args, argsOffset: 16, camera: camera, ewa: true)!
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0,0,0,0)
        pass.colorAttachments[0].storeAction = .store
        cb.makeRenderCommandEncoder(descriptor: pass)!.endEncoding()
        precondition(gpu.drawCar(commandBuffer: cb,target: target,sceneDepth: z,camera: camera,car: car))
        let depth = device.makeBuffer(length: width*height*4, options:.storageModeShared)!
        let blit = cb.makeBlitCommandEncoder()!
        blit.copy(from:z,sourceSlice:0,sourceLevel:0,sourceOrigin:MTLOrigin(x:0,y:0,z:0),
                  sourceSize:MTLSize(width:width,height:height,depth:1),to:depth,destinationOffset:0,
                  destinationBytesPerRow:width*4,destinationBytesPerImage:width*height*4)
        blit.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        precondition(cb.status == .completed, cb.error.debugDescription)
        var rgba = [Float16](repeating:0,count:width*height*4)
        target.getBytes(&rgba,bytesPerRow:width*8,from:MTLRegionMake2D(0,0,width,height),mipmapLevel:0)
        if count == 1 {
            silhouettePixels.append((0..<(width*height)).filter { rgba[4*$0+3] > 0.5 }.count)
            if scale == 1 { baseline = rgba }
            continue
        }
        let measured = depth.contents().assumingMemoryBound(to: Float.self)
        var hidden = 0, visible = 0, errors = 0
        for i in 0..<(width*height) where baseline[4*i+3] > 0.5 {
            if measured[i] < 0.75 {
                hidden += 1
                if rgba[4*i+3] != 0 { errors += 1 }
            } else if measured[i] > 1.15 {
                visible += 1
                if rgba[4*i+3] != baseline[4*i+3] { errors += 1 }
            }
        }
        precondition(hidden > 100 && visible > 100 && errors == 0,
                     "Required both sides. Hidden \(hidden), visible \(visible), errors \(errors).")
        print("Actual car mesh on 2-layer Gaussian depth: \(hidden) pixels occluded, \(visible) visible, \(errors) mismatches.")
    }
    precondition(silhouettePixels[1] > 2 * silhouettePixels[0] && silhouettePixels[2] > 2 * silhouettePixels[1])
    print("Rendered car coverage at 0.6×, 1×, 1.7× on the same camera: \(silhouettePixels) pixels.")

}
