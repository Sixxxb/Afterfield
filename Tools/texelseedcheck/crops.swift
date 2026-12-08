import CoreVideo
import Foundation

@main
struct CropCheck {
    static func makeBuffer(_ width: Int, _ height: Int, _ format: OSType) -> CVPixelBuffer {
        var out: CVPixelBuffer?
        precondition(CVPixelBufferCreate(nil, width, height, format, nil, &out) == kCVReturnSuccess)
        return out!
    }
    static func detect(z: [Float], confidence: [UInt8], y: [UInt8], p: [Float], w: Int, h: Int,
                       yw: Int, yh: Int, pw: Int, ph: Int) -> [SIMD2<Float>] {
        let d = makeBuffer(w,h,kCVPixelFormatType_DepthFloat32), c = makeBuffer(w,h,kCVPixelFormatType_OneComponent8)
        let photo = makeBuffer(yw,yh,kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
        CVPixelBufferLockBaseAddress(d, []); CVPixelBufferLockBaseAddress(c, []); CVPixelBufferLockBaseAddress(photo, [])
        for row in 0..<h {
            let a = CVPixelBufferGetBaseAddress(d)! + row*CVPixelBufferGetBytesPerRow(d)
            let b = CVPixelBufferGetBaseAddress(c)! + row*CVPixelBufferGetBytesPerRow(c)
            z.withUnsafeBufferPointer { a.copyMemory(from:$0.baseAddress!+row*w,byteCount:w*4) }
            confidence.withUnsafeBufferPointer { b.copyMemory(from:$0.baseAddress!+row*w,byteCount:w) }
        }
        for row in 0..<yh {
            let a = CVPixelBufferGetBaseAddressOfPlane(photo,0)! + row*CVPixelBufferGetBytesPerRowOfPlane(photo,0)
            y.withUnsafeBufferPointer { a.copyMemory(from:$0.baseAddress!+row*yw,byteCount:yw) }
        }
        CVPixelBufferUnlockBaseAddress(photo, []); CVPixelBufferUnlockBaseAddress(c, []); CVPixelBufferUnlockBaseAddress(d, [])
        return LearnedEdgeCrops.find(relative:p, width:pw,height:ph,photo:photo,depth:d,confidence:c,
                                     minDepth:0.15,maxDepth:4.5,minConfidence:1)
    }
    static func main() throws {
        let w=127, h=95, pw=w*2, ph=h*2, yw=w*4, yh=h*4
        // Non-contiguous CVPixelBuffer strides; a thin, off-centre near leg above the midline.
        func leg(_ u: Float, _ v: Float) -> Bool { u >= 17.7 && u < 20.3 && v > 8 && v < 38 }
        func z(_ mask: Bool)->Float { mask ? 1 : 2 }
        let depth=(0..<w*h).map { z(leg(Float($0%w)+0.5,Float($0/w)+0.5)) }
        let confidence=[UInt8](repeating:2,count:w*h)
        for mode in 0..<8 {
            let photo=(0..<yw*yh).map { p -> UInt8 in
                let u=(Float(p%yw)+0.5)/4, v=(Float(p/yw)+0.5)/4
                return mode != 4 && leg(u+(mode==5 ? 13 : 0),v) ? 224 : 35
            }
            let relative=(0..<pw*ph).map { p -> Float in
                let u=(Float(p%pw)+0.5)/2, v=(Float(p/pw)+0.5)/2
                return mode == 1 ? 8 : 14 + (mode==2 ? -4 : 4)/z(leg(u+(mode==3 ? 15 : 0),v))
            }
            let result=detect(z: mode==7 ? [Float](repeating:2,count:w*h) : depth,confidence:mode==6 ? [UInt8](repeating:0,count:w*h) : confidence,
                              y:photo,p:relative,w:w,h:h,yw:yw,yh:yh,pw:pw,ph:ph)
            print("crop control",mode,result.count)
            precondition((mode==0) == !result.isEmpty && result.count<=12)
            for uv in result {
                precondition(uv.x>0.12 && uv.x<0.19 && uv.y<0.45)
                for (ww,hh) in [(960,720),(1920,1440)] {
                    let o=LearnedEdgeCrops.origin(center:uv,width:ww,height:hh,cropWidth:384,cropHeight:288)
                    let x=Int(uv.x*Float(ww)), y=Int(uv.y*Float(hh))
                    precondition(o.0>=0 && o.1>=0 && o.0+384<=ww && o.1+288<=hh && o.0<=x && x<o.0+384 && o.1<=y && y<o.1+288)
                }
            }
        }
        let corner=LearnedEdgeCrops.origin(center:SIMD2(0.997,0.996),width:960,height:720,cropWidth:384,cropHeight:288)
        precondition(corner.0==576 && corner.1==432)
        // Optional: actual 256x192 metric f32, camera 640x480 Y8, and 512x384 raw Core ML Float32.
        if CommandLine.arguments.count==4 {
            let paths=CommandLine.arguments
            func bytes(_ i: Int) throws -> Data { try Data(contentsOf: URL(fileURLWithPath:paths[i])) }
            let z=try bytes(1).withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
            let y=[UInt8](try bytes(2)), p=try bytes(3).withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
            precondition(z.count==256*192 && y.count==640*480 && p.count==512*384)
            var result=[SIMD2<Float>](), ms=[Double]()
            for _ in 0..<11 {
                let start=ProcessInfo.processInfo.systemUptime
                result=detect(z:z,confidence:z.map{$0>0 ? 2 : 0},y:y,p:p,w:256,h:192,yw:640,yh:480,pw:512,ph:384)
                ms.append(1000*(ProcessInfo.processInfo.systemUptime-start))
            }
            print("end-to-end M4 fixture ms",ms.sorted()[5],"(includes buffer copy)")
            for uv in result { print("uv",uv.x,uv.y) }
        }
    }
}
