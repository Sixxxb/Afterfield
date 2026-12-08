import Foundation
import Metal
import simd

let d = MTLCreateSystemDefaultDevice()!
let q = d.makeCommandQueue()!
let originalGPU = CommandLine.arguments[4] == "native"
let libraryFolder = originalGPU ? "native" : "instrumented"
let lib = try d.makeLibrary(
  URL: URL(fileURLWithPath: libraryFolder + "/" + CommandLine.arguments[1] + ".metallib"))
let bg = MTLClearColorMake(0.12, 0.16, 0.2, 1)
func pipeline(
  _ vertex: String, _ fragment: String, _ topology: MTLPrimitiveTopologyClass,
  _ fmt: MTLPixelFormat = .rgba8Unorm
) throws -> MTLRenderPipelineState {
  let p = MTLRenderPipelineDescriptor()
  p.vertexFunction = lib.makeFunction(name: vertex)
  p.fragmentFunction = lib.makeFunction(name: fragment)
  p.inputPrimitiveTopology = topology
  let c = p.colorAttachments[0]!
  c.pixelFormat = fmt
  c.isBlendingEnabled = true
  c.sourceRGBBlendFactor = .one
  c.destinationRGBBlendFactor = .oneMinusSourceAlpha
  c.sourceAlphaBlendFactor = .one
  c.destinationAlphaBlendFactor = .oneMinusSourceAlpha
  return try d.makeRenderPipelineState(descriptor: p)
}

let isEWA = ["ewa", "live"].contains(CommandLine.arguments[1])
let vertex = isEWA ? "live_ewa_vertex" : "splat_vertex"
let fragment = isEWA ? "live_ewa_fragment" : "splat_fragment"
let fxUniforms = try ProcessInfo.processInfo.environment["AFTERFIELD_TEST_FX_UNIFORMS"].map {
  let data = try Data(contentsOf: URL(fileURLWithPath: $0))
  precondition(data.count == MemoryLayout<SpatialFXUniforms>.stride)
  return data
}
let projection = (isEWA ? "live_ewa_preprocess" : "display_preprocess") + (fxUniforms == nil ? "" : "_fx")
let prep = try d.makeComputePipelineState(
  function: lib.makeFunction(name: projection)!)
func texture(_ w: Int, _ h: Int, _ fmt: MTLPixelFormat) -> MTLTexture {
  let td = MTLTextureDescriptor.texture2DDescriptor(
    pixelFormat: fmt, width: w, height: h, mipmapped: false)
  td.usage = [.renderTarget, .shaderRead]
  td.storageMode = .shared
  return d.makeTexture(descriptor: td)!
}
func buf(_ n: Int) -> MTLBuffer { d.makeBuffer(length: n, options: .storageModeShared)! }
func enc(_ cb: MTLCommandBuffer, _ t: MTLTexture) -> MTLRenderCommandEncoder {
  let rp = MTLRenderPassDescriptor()
  let c = rp.colorAttachments[0]!
  c.texture = t
  c.loadAction = .clear
  c.clearColor = bg
  c.storeAction = .store
  return cb.makeRenderCommandEncoder(descriptor: rp)!
}
func finish(_ cb: MTLCommandBuffer) {
  cb.commit()
  cb.waitUntilCompleted()
  precondition(cb.status == .completed, cb.error.debugDescription)
}
func read(_ t: MTLTexture) -> [UInt8] {
  var rgb = [UInt8](repeating: 0, count: t.width * t.height * 4)
  t.getBytes(
    &rgb, bytesPerRow: t.width * 4, from: MTLRegionMake2D(0, 0, t.width, t.height), mipmapLevel: 0)
  return rgb
}
let scene = CommandLine.arguments[2]
let fixture = scene == "fixture"
// A seeded map measured against one of the two public 640×480 RGB-D fixtures.
let rgbd = scene == "rgbd"
let mapPrefix = rgbd ? CommandLine.arguments[5] : ""
let paramPath = rgbd ? mapPrefix + ".bin" : (fixture ? "fixture.bin" : "map.raw")
let raw = try Data(
  contentsOf: URL(fileURLWithPath: paramPath), options: .mappedIfSafe)
let total = raw.count / 64
let world = raw.withUnsafeBytes {
  d.makeBuffer(bytes: $0.baseAddress!, length: raw.count, options: .storageModeShared)!
}
let allS = buf(total * MemoryLayout<DisplaySplat>.stride)
let key = buf(total * 4)
let value = buf(total * 4)
let counter = buf(4)
let width = rgbd ? 640 : (fixture ? 768 : 1206)
let height = rgbd ? 480 : (fixture ? 512 : 2622)
let hp = try pipeline(vertex, fragment, .triangle, .rgba16Float)
let stagingK = buf(total * 4)
let stagingV = buf(total * 4)
let hist = buf(256 * 256 * 4)
let histPSO = try d.makeComputePipelineState(function: lib.makeFunction(name: "radix_histogram")!)
let prefixPSO = try d.makeComputePipelineState(function: lib.makeFunction(name: "radix_scan_hist")!)
let scatterPSO = try d.makeComputePipelineState(function: lib.makeFunction(name: "radix_scatter")!)
func sortGPU(_ e: MTLComputeCommandEncoder) {
  var srcK = key
  var srcV = value
  var dstK = stagingK
  var dstV = stagingV
  func dispatch(_ pipeline: MTLComputePipelineState, _ n: Int) {
    e.setComputePipelineState(pipeline)
    e.dispatchThreadgroups(
      MTLSize(width: n, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  }
  for i in [0, 8] {
    var shift = UInt32(i)
    e.setBuffer(srcK, offset: 0, index: 0)
    e.setBuffer(hist, offset: 0, index: 1)
    e.setBuffer(counter, offset: 0, index: 2)
    e.setBytes(&shift, length: 4, index: 3)
    dispatch(histPSO, 256)
    e.setBuffer(hist, offset: 0, index: 0)
    dispatch(prefixPSO, 1)
    e.setBuffer(srcK, offset: 0, index: 0)
    e.setBuffer(srcV, offset: 0, index: 1)
    e.setBuffer(dstK, offset: 0, index: 2)
    e.setBuffer(dstV, offset: 0, index: 3)
    e.setBuffer(hist, offset: 0, index: 4)
    e.setBuffer(counter, offset: 0, index: 5)
    e.setBytes(&shift, length: 4, index: 6)
    dispatch(scatterPSO, 256)
    swap(&srcK, &dstK)
    swap(&srcV, &dstV)
  }
}

let name = CommandLine.arguments[1]
let scale = Float(CommandLine.arguments[3])!
let n = total
let tw = Int(Float(width) * scale)
let th = Int(Float(height) * scale)
let picture = texture(tw, th, .rgba16Float)
let screen = texture(width, height, .rgba8Unorm)
let placeholder = texture(1, 1, .rgba8Unorm)
let params = buf(48 * 4 * n)
memset(params.contents(), 0, params.length)
let idBuffer = buf(n * 4)
if fixture || rgbd {
  let td = try Data(contentsOf: URL(fileURLWithPath: rgbd ? mapPrefix + ".tex" : "fixture.texture.bin"))
  td.copyBytes(to: params.contents().assumingMemoryBound(to: UInt8.self), count: td.count)
}
let draw = buf(16)
let argsPSO = try d.makeComputePipelineState(function: lib.makeFunction(name: "make_draw_args")!)
let cp = try pipeline("composite_vertex", "composite_fragment", .triangle)
var cam = DisplayCamera()
var fp = DisplayFragParams()
cam.row0 = SIMD4(-1, 0, 0, 1.7)
cam.row1 = SIMD4(0, -1, 0, -0.1)
cam.row2 = SIMD4(0, 0, 1, -4.05)
let sx = Float(tw) / Float(width)
let sy = Float(th) / Float(height)
cam.intrinsics = SIMD4(1780 * sx, 1780 * sy, 610.75 * sx - 0.5, 1301.25 * sy - 0.5)
cam.targetSize = SIMD2(UInt32(tw), UInt32(th))
cam.numGaussians = UInt32(n)
cam.nearZ = 0.05
cam.farZ = 100
cam.limX = 1.3 * 610.75 / 1780
cam.limY = 1.3 * 1321 / 1780
if scene == "angle" {
  let yaw: Float = 0.15
  let c = cos(yaw)
  let s = sin(yaw)
  let eye = SIMD3<Float>(1.82, -0.08, 4.03)
  let right = SIMD3<Float>(-c, 0, s)
  let down = SIMD3<Float>(0, -1, 0)
  let forward = SIMD3<Float>(s, 0, c)
  cam.row0 = SIMD4(right, -simd_dot(right, eye))
  cam.row1 = SIMD4(down, -simd_dot(down, eye))
  cam.row2 = SIMD4(forward, -simd_dot(forward, eye))
}
if fixture {
  cam.row0 = SIMD4(1, 0, 0, 0)
  cam.row1 = SIMD4(0, 1, 0, 0)
  cam.row2 = SIMD4(0, 0, 1, 0)
  cam.intrinsics = SIMD4(700 * sx, 700 * sy, 384 * sx - 0.5, 256 * sy - 0.5)
  cam.limX = 1.3 * 384 / 700
  cam.limY = 1.3 * 256 / 700
}
if rgbd {
  let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[6]))
  let pose: [Float] = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
  precondition(pose.count == 16)
  func row(_ r: Int) -> SIMD4<Float> {
    let axis = SIMD3(pose[r], pose[4+r], pose[8+r])
    return SIMD4(axis, -simd_dot(axis, SIMD3(pose[3], pose[7], pose[11])))
  }
  cam.row0 = row(0)
  cam.row1 = row(1)
  cam.row2 = row(2)
  cam.intrinsics = SIMD4(525 * sx, 525 * sy, 320 * sx - 0.5, 240 * sy - 0.5)
  cam.limX = 1.3 * 320 / 525
  cam.limY = 1.3 * 240 / 525
}
cam.useTex = 1
fp.nearZ = cam.nearZ
fp.useTex = 1
var echo = SIMD4<Float>(0, 0, 0, -1)
var u = CompositeUniforms()
u.mode = 1
u.hasSplats = 1
u.viewport = SIMD4(Float(width), Float(height), 1 / Float(width), 1 / Float(height))
u.cropRect = SIMD4(0, 0, 1, 1)
u.viewToImage0 = SIMD4(1, 0, 0, 0)
u.viewToImage1 = SIMD4(0, 1, 0, 0)
var ef = SIMD2<Float>(-1, 15)
var b: UInt32 = 0
var k: UInt32 = 0
var f: Float = 0
let calls = rgbd ? 1 : 4
// Current production shaders retain their source ID in the projected record.
let stableProductionOrder = rgbd && originalGPU && ProcessInfo.processInfo.environment["AFTERFIELD_TEST_STABLE_ORDER"] == "1"
let stable = CommandLine.arguments[4] == "fixed" || stableProductionOrder
for i in 0..<calls {
  counter.contents().storeBytes(of: UInt32(0), as: UInt32.self)
  let cb = q.makeCommandBuffer()!
  let ce = cb.makeComputeCommandEncoder()!
  ce.setComputePipelineState(prep)
  ce.setBuffer(world, offset: 0, index: 0)
  ce.setBytes(&cam, length: MemoryLayout.size(ofValue: cam), index: 1)
  ce.setBuffer(allS, offset: 0, index: 2)
  ce.setBuffer(key, offset: 0, index: 3)
  ce.setBuffer(value, offset: 0, index: 4)
  ce.setBuffer(counter, offset: 0, index: 5)
  ce.setBytes(&ef, length: 8, index: 6)
  ce.setBytes(&b, length: 4, index: 7)
  ce.setBytes(&f, length: 4, index: 8)
  ce.setBytes(&k, length: 4, index: 9)
  ce.setBytes(&echo, length: 16, index: 10)
  ce.setBuffer(counter, offset: 0, index: 15)   // v8.1 index-mode inputs (unused in direct mode)
  ce.setBuffer(counter, offset: 0, index: 16)
  if let fxUniforms {
    fxUniforms.withUnsafeBytes { ce.setBytes($0.baseAddress!, length: $0.count, index: 11) }
  }
  ce.setBuffer(idBuffer, offset: 0, index: 12)
  ce.dispatchThreads(
    MTLSize(width: n, height: 1, depth: 1),
    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  if !stable { sortGPU(ce) }
  ce.setComputePipelineState(argsPSO)
  ce.setBuffer(counter, offset: 0, index: 0)
  ce.setBuffer(draw, offset: 0, index: 1)
  ce.dispatchThreads(
    MTLSize(width: 1, height: 1, depth: 1),
    threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
  ce.endEncoding()
  finish(cb)
  let kptr = key.contents().assumingMemoryBound(to: UInt32.self)
  let sid = idBuffer.contents().assumingMemoryBound(to: UInt32.self)
  if stable {
    let vis = Int(counter.contents().load(as: UInt32.self))
    let records = allS.contents().assumingMemoryBound(to: DisplaySplat.self)
    func sourceID(_ i: Int) -> UInt32 { stableProductionOrder ? records[i].surfelIndex : sid[i] }
    let sorted = (0..<vis).sorted { kptr[$0] == kptr[$1] ? sourceID($0) < sourceID($1) : kptr[$0] < kptr[$1] }
    let dest = value.contents().assumingMemoryBound(to: UInt32.self)
    for (i, from) in sorted.enumerated() { dest[i] = UInt32(from) }
  }
  let renderCB = q.makeCommandBuffer()!
  let rp = MTLRenderPassDescriptor()
  let att = rp.colorAttachments[0]!
  att.texture = picture
  att.loadAction = .clear
  att.clearColor = MTLClearColorMake(0, 0, 0, 0)
  att.storeAction = .store
  let re = renderCB.makeRenderCommandEncoder(descriptor: rp)!
  var vp = SIMD2(Float(tw), Float(th))
  re.setVertexBytes(&vp, length: 8, index: 2)
  re.setRenderPipelineState(hp)
  re.setVertexBuffer(allS, offset: 0, index: 0)
  re.setVertexBuffer(value, offset: 0, index: 1)
  re.setFragmentBytes(&fp, length: MemoryLayout.size(ofValue: fp), index: 0)
  re.setFragmentBuffer(params, offset: 0, index: 1)
  re.drawPrimitives(type: .triangleStrip, indirectBuffer: draw, indirectBufferOffset: 0)
  re.endEncoding()
  let comp = enc(renderCB, screen)
  comp.setRenderPipelineState(cp)
  for j in [0, 1, 3] { comp.setFragmentTexture(placeholder, index: j) }
  comp.setFragmentTexture(picture, index: 2)
  comp.setFragmentBytes(&u, length: MemoryLayout.size(ofValue: u), index: 0)
  comp.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
  comp.endEncoding()
  finish(renderCB)
  if rgbd {
    var rgba = [UInt16](repeating: 0, count: tw * th * 4)
    picture.getBytes(&rgba, bytesPerRow: tw * 8, from: MTLRegionMake2D(0, 0, tw, th), mipmapLevel: 0)
    try rgba.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: mapPrefix + ".render")) }
    continue
  }
  let base = "out/\(scene)-\(name)-\(CommandLine.arguments[4])-\(i)"
  try Data(read(screen)).write(to: URL(fileURLWithPath: base + ".rgba"))
  if stable && i == 1 { break }
}
print(scene, name, CommandLine.arguments[4], "visible", counter.contents().load(as: UInt32.self))
