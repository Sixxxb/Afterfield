// v9 Phase 0: replay a recorded Afterfield scan on a Mac through the real engine (MapTrainer + Metal kernels)
// and report held-out PSNR / SSIM, Gaussian count and training rate. See README.md.
import Foundation
import Metal
import CoreVideo
import CoreImage
import simd

struct Options {
    var dataset = ""
    var holdout = 8           // every Nth keyframe is never trained, only evaluated
    var refinedPoses = false  // v9.2: use "transform" (refined) even when the dataset has "arkitTransform"
    var ipk = 40              // training iterations between keyframes (deterministic mode)
    var realtime = false      // submit keyframes at their recorded timestamps instead
    var displayMs = 0.0       // GPU ms/s to report as display load (emulates the phone's live view)
    var refine = 0            // extra iterations after the last keyframe
    var limit = Int.max
    var out = ""
    var set: [(String, String)] = []
    var dump = ""             // write render / target .rgb32f / .rgba8 per evaluated view + views.json
    var evalAll = false       // evaluate every training view (not every 8th)
    var profileTBM = false
    var posesOut = ""       // v9: write a copy of the dataset folder with the trained keyframe poses
    var evalAlign = 0         // v9: also report PSNR after N steps of test-time pose alignment per view
}

func usage() -> Never {
    print("""
    usage: replay <dataset dir> [--holdout 8] [--ipk 40 | --realtime] [--display-ms 0] [--refine 0]
                  [--limit N] [--out results.json] [--set key=value ...]
      dataset dir: an unzipped 设置 → 数据集 → 导出数据集 folder (frames.json, images/, depth/, conf/)
      --set: override a settings field, e.g. --set voxelMin=0.008 (see the switch in main.swift)
    """)
    exit(2)
}

var opt = Options()
var args = Array(CommandLine.arguments.dropFirst())
while !args.isEmpty {
    let a = args.removeFirst()
    func next() -> String { guard !args.isEmpty else { usage() }; return args.removeFirst() }
    switch a {
    case "--holdout": opt.holdout = Int(next()) ?? 8
    case "--refined-poses": opt.refinedPoses = true
    case "--ipk": opt.ipk = Int(next()) ?? 40
    case "--realtime": opt.realtime = true
    case "--display-ms": opt.displayMs = Double(next()) ?? 0
    case "--refine": opt.refine = Int(next()) ?? 0
    case "--limit": opt.limit = Int(next()) ?? .max
    case "--out": opt.out = next()
    case "--dump": opt.dump = next()
    case "--eval-all": opt.evalAll = true
    case "--eval-align": opt.evalAlign = Int(next()) ?? 30
    case "--profile-tbm": opt.profileTBM = true
    case "--poses-out": opt.posesOut = next()
    case "--set":
        let kv = next().split(separator: "=", maxSplits: 1).map(String.init)
        guard kv.count == 2 else { usage() }
        opt.set.append((kv[0], kv[1]))
    case "-mapping-diagnostics": break      // MapTrainer runs its self-test + benchmark first (reads the process args)
    case "-h", "--help": usage()
    default: if opt.dataset.isEmpty { opt.dataset = a } else { usage() }
    }
}
if opt.dataset.isEmpty { usage() }

// ---------- dataset ----------
struct Frame { let id: Int; let ts: Double; let image: String; let depth: String; let conf: String; let T: simd_float4x4; let K: [Float] }
let root = URL(fileURLWithPath: opt.dataset)
guard let jdata = try? Data(contentsOf: root.appendingPathComponent("frames.json")),
      let meta = try? JSONSerialization.jsonObject(with: jdata) as? [String: Any],
      let jframes = meta["frames"] as? [[String: Any]] else { print("cannot read frames.json"); exit(1) }
let imgW = meta["width"] as? Int ?? 960, imgH = meta["height"] as? Int ?? 720
let depW = meta["depthWidth"] as? Int ?? 256, depH = meta["depthHeight"] as? Int ?? 192
let metaK = (meta["intrinsics"] as? [Double] ?? []).map(Float.init)
let frames: [Frame] = jframes.compactMap { f in
    // v9.2: datasets from v9.2 on also carry ARKit's own transform; the replay starts from it unless --refined-poses
    let raw = opt.refinedPoses ? nil : f["arkitTransform"] as? [Double]
    guard let id = f["id"] as? Int, let m = raw ?? f["transform"] as? [Double], m.count == 16,
          let image = f["image"] as? String, let depth = f["depth"] as? String, let conf = f["confidence"] as? String
    else { return nil }
    var T = simd_float4x4()
    for r in 0..<4 { for c in 0..<4 { T[c][r] = Float(m[r * 4 + c]) } }      // row-major in the file
    let K = (f["intrinsics"] as? [Double])?.map(Float.init) ?? metaK
    guard K.count == 4 else { return nil }
    return Frame(id: id, ts: f["timestamp"] as? Double ?? 0, image: image, depth: depth, conf: conf, T: T, K: K)
}.sorted { $0.id < $1.id }
print("dataset: \(frames.count) keyframes \(imgW)x\(imgH), depth \(depW)x\(depH)")

let ci = CIContext(options: [.cacheIntermediates: false])
func makeBuffer(_ w: Int, _ h: Int, _ fmt: OSType) -> CVPixelBuffer {
    var pb: CVPixelBuffer?
    let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
                                kCVPixelBufferMetalCompatibilityKey as String: true]
    CVPixelBufferCreate(nil, w, h, fmt, attrs as CFDictionary, &pb)
    return pb!
}
func fill(_ pb: CVPixelBuffer, _ data: Data, bpp: Int) {
    CVPixelBufferLockBaseAddress(pb, [])
    let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), stride = CVPixelBufferGetBytesPerRow(pb)
    let base = CVPixelBufferGetBaseAddress(pb)!
    data.withUnsafeBytes { src in
        for y in 0..<min(h, data.count / max(1, w * bpp)) { memcpy(base + y * stride, src.baseAddress! + y * w * bpp, w * bpp) }
    }
    CVPixelBufferUnlockBaseAddress(pb, [])
}
/// JPEG -> 420f (BT.601 full range, what ARKit delivers and the ingest kernel expects)
func loadImage(_ path: URL) -> CVPixelBuffer? {
    guard let img = CIImage(contentsOf: path), let cg = ci.createCGImage(img, from: img.extent) else { return nil }
    let w = cg.width / 2 * 2, h = cg.height / 2 * 2
    var rgba = [UInt8](repeating: 0, count: w * h * 4)
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ok = rgba.withUnsafeMutableBytes { buf -> Bool in
        guard let c = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
        c.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return true
    }
    guard ok else { return nil }
    let pb = makeBuffer(w, h, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
    CVPixelBufferLockBaseAddress(pb, [])
    let yb = CVPixelBufferGetBaseAddressOfPlane(pb, 0)!.assumingMemoryBound(to: UInt8.self)
    let cb = CVPixelBufferGetBaseAddressOfPlane(pb, 1)!.assumingMemoryBound(to: UInt8.self)
    let ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0), cs2 = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
    func clamp8(_ v: Float) -> UInt8 { UInt8(max(0, min(255, v.rounded()))) }
    for y in 0..<h { for x in 0..<w {
        let k = (y * w + x) * 4
        yb[y * ys + x] = clamp8(0.299 * Float(rgba[k]) + 0.587 * Float(rgba[k + 1]) + 0.114 * Float(rgba[k + 2]))
    } }
    for y in 0..<(h / 2) { for x in 0..<(w / 2) {
        var r: Float = 0, g: Float = 0, b: Float = 0
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let k = ((2 * y + dy) * w + 2 * x + dx) * 4
            r += Float(rgba[k]); g += Float(rgba[k + 1]); b += Float(rgba[k + 2])
        }
        r /= 4; g /= 4; b /= 4
        let Y = 0.299 * r + 0.587 * g + 0.114 * b
        cb[y * cs2 + 2 * x] = clamp8((b - Y) / 1.772 + 128)
        cb[y * cs2 + 2 * x + 1] = clamp8((r - Y) / 1.402 + 128)
    } }
    CVPixelBufferUnlockBaseAddress(pb, [])
    return pb
}
func loadInput(_ f: Frame) -> KeyframeInput? {
    guard let image = loadImage(root.appendingPathComponent(f.image)),
          let d = try? Data(contentsOf: root.appendingPathComponent(f.depth)),
          let c = try? Data(contentsOf: root.appendingPathComponent(f.conf)) else { return nil }
    let dpb = makeBuffer(depW, depH, kCVPixelFormatType_DepthFloat32); fill(dpb, d, bpp: 4)
    let cpb = makeBuffer(depW, depH, kCVPixelFormatType_OneComponent8); fill(cpb, c, bpp: 1)
    let K = Intrinsics(fx: f.K[0], fy: f.K[1], cx: f.K[2], cy: f.K[3], width: CVPixelBufferGetWidth(image),
                       height: CVPixelBufferGetHeight(image))
    return KeyframeInput(id: f.id, capturedImage: image, depthMap: dpb, confidenceMap: cpb, arkitTransform: f.T,
                         intrinsics: K, timestamp: f.ts)
}

// ---------- settings ----------
var cfg = SLAMSettings.deviceDefaults()
func flag(_ v: String) -> Bool { v == "1" || v == "true" }
for (k, v) in opt.set {
    switch k {
    case "voxelMin": cfg.voxelMin = Float(v)!
    case "flatPlanarCoarsen": cfg.flatPlanarCoarsen = Int(v)!
    case "densifyColorErr": cfg.densifyColorErr = Float(v)!
    case "kfReplayShare": cfg.kfReplayShare = Float(v)!
    case "sparseTileError": cfg.sparseTileError = Float(v)!
    case "hrTraining": cfg.hrTraining = flag(v)
    case "detailSeeds": cfg.detailSeeds = flag(v)
    case "exposureComp": cfg.exposureComp = flag(v)
    case "tsdfCarve": cfg.tsdfCarve = flag(v)
    case "maxItersPerSecond": cfg.maxItersPerSecond = Double(v)!
    case "gpuBudget": cfg.gpuBudget = Double(v)!
    case "fusedSeeding": cfg.fusedSeeding = Int(v)!
    case "fusedSeedMinWeight": cfg.fusedSeedMinWeight = Float(v)!
    case "initOpacity": cfg.initOpacity = Float(v)!
    case "freezeConverged": cfg.freezeConverged = flag(v)
    case "rasterRowSkip": cfg.rasterRowSkip = flag(v)
    case "poseRefine": cfg.poseRefine = flag(v)
    case "depthWeight": cfg.depthWeight = Float(v)!
    case "lrPos": cfg.lrPos = Float(v)!
    case "poseMaxT": cfg.poseMaxT = Float(v)!
    case "poseMaxRDeg": cfg.poseMaxRDeg = Float(v)!
    case "randomBackground": cfg.randomBackground = flag(v)
    case "trainWidth": cfg.trainWidth = Int(v)!
    case "trainHeight": cfg.trainHeight = Int(v)!
    case "freezeSteps": cfg.freezeSteps = Float(v)!
    case "freezeSNR": cfg.freezeSNR = Float(v)!
    case "freezeWake": cfg.freezeWake = Int(v)!
    case "adaptiveTrainBudget": cfg.adaptiveTrainBudget = flag(v)
    case "trackBeforeMap": cfg.trackBeforeMap = flag(v)
    case "tbmSteps": cfg.tbmSteps = Int(v)!
    case "tbmLrT": cfg.tbmLrT = Float(v)!
    case "tbmLrR": cfg.tbmLrR = Float(v)!
    case "tbmMinCoverage": cfg.tbmMinCoverage = Float(v)!
    case "tbmMinGain": cfg.tbmMinGain = Float(v)!
    case "tbmMaxT": cfg.tbmMaxT = Float(v)!
    case "tbmMaxRDeg": cfg.tbmMaxRDeg = Float(v)!
    case "tbmBlend": cfg.tbmBlend = Float(v)!
    case "tbmMinStep": cfg.tbmMinStep = Float(v)!
    case "tbmScale": cfg.tbmScale = Int(v)!
    case "tbmCoarseSteps": cfg.tbmCoarseSteps = Int(v)!
    case "tbmLegacy": cfg.tbmLegacy = flag(v)
    case "tbmTileMask": cfg.tbmTileMask = Int(v)!
    case "tbmRounds": cfg.tbmRounds = Int(v)!
    case "tbmEscalateGain": cfg.tbmEscalateGain = Float(v)!
    case "viewDependentColor": cfg.viewDependentColor = flag(v)
    case "lrSH": cfg.lrSH = Float(v)!
    case "loopClosure": cfg.loopClosure = flag(v)
    case "loopMinGap": cfg.loopMinGap = Int(v)!
    case "loopMaxDist": cfg.loopMaxDist = Float(v)!
    case "loopMaxAngleDeg": cfg.loopMaxAngleDeg = Float(v)!
    case "loopMinInlierRatio": cfg.loopMinInlierRatio = Float(v)!
    case "loopMaxResidual": cfg.loopMaxResidual = Float(v)!
    case "loopMaxT": cfg.loopMaxT = Float(v)!
    case "loopMaxRDeg": cfg.loopMaxRDeg = Float(v)!
    case "loopMinCorrection": cfg.loopMinCorrection = Float(v)!
    case "loopCooldown": cfg.loopCooldown = Int(v)!
    case "loopRotWeight": cfg.loopRotWeight = Float(v)!
    case "loopMinInliers": cfg.loopMinInliers = Int(v)!
    case "loopFreshCheck": cfg.loopFreshCheck = flag(v)
    case "loopFreshMinGain": cfg.loopFreshMinGain = Float(v)!
    case "loopMoveOld": cfg.loopMoveOld = flag(v)
    case "loopCleanup": cfg.loopCleanup = flag(v)
    case "loopCleanupPrunes": cfg.loopCleanupPrunes = Int(v)!
    case "loopCleanupMargin": cfg.loopCleanupMargin = Float(v)!
    case "loopCleanupMinViolations": cfg.loopCleanupMinViolations = Int(v)!
    case "loopCleanupSupportRatio": cfg.loopCleanupSupportRatio = Float(v)!
    case "loopCleanupBehind": cfg.loopCleanupBehind = Float(v)!
    case "poseYawOnly": cfg.poseYawOnly = flag(v)
    case "loopGraph": cfg.loopGraph = flag(v)
    case "loopPriorRDeg": cfg.loopPriorRDeg = Float(v)!
    case "loopPriorT": cfg.loopPriorT = Float(v)!
    case "loopAgreeT": cfg.loopAgreeT = Float(v)!
    case "loopAgreeRDeg": cfg.loopAgreeRDeg = Float(v)!
    case "loopRequireTwoEdges": cfg.loopRequireTwoEdges = flag(v)
    case "loopPhotoCheck": cfg.loopPhotoCheck = flag(v)
    case "loopPhotoTolerance": cfg.loopPhotoTolerance = Float(v)!
    default: print("unknown --set key \(k) (add it to Tools/replay/main.swift)"); exit(2)
    }
}

// ---------- run ----------
guard let ctx = MetalContext() else { print("Metal init failed (set AFTERFIELD_METALLIB)"); exit(1) }
print("GPU: \(ctx.device.name)")
let settings = Locked(cfg)
let trainer = MapTrainer(ctx: ctx, settings: settings)
trainer.displayLoad.set(opt.displayMs)
trainer.mappingEnabled.set(true)
trainer.start()

var held: [Frame] = [], trained: [Frame] = []
for (i, f) in frames.prefix(opt.limit).enumerated() {
    if opt.holdout > 0 && i % opt.holdout == opt.holdout / 2 { held.append(f) } else { trained.append(f) }
}
let t0 = Date()
let ts0 = trained.first?.ts ?? 0
for (n, f) in trained.enumerated() {
    guard let input = autoreleasepool(invoking: { loadInput(f) }) else { print("skip \(f.id)"); continue }
    if opt.realtime {
        let due = f.ts - ts0, now = Date().timeIntervalSince(t0)
        if due > now { Thread.sleep(forTimeInterval: due - now) }
    }
    while !trainer.canAcceptKeyframe { Thread.sleep(forTimeInterval: 0.002) }
    trainer.submit(input)
    if !opt.realtime {
        while trainer.pendingKeyframes > 0 { Thread.sleep(forTimeInterval: 0.001) }
        let target = trainer.iterationsDone.get() + opt.ipk
        while trainer.iterationsDone.get() < target { Thread.sleep(forTimeInterval: 0.001) }
    }
    if n % 10 == 0 || n == trained.count - 1 {
        let s = trainer.stats()
        print(String(format: "kf %4d/%d  gaussians %8d  iters %6d  %.1f it/s  train PSNR %.2f", n + 1, trained.count,
                     s.gaussians, trainer.iterationsDone.get(), s.itersPerSecond, s.psnr))
    }
}
if opt.refine > 0 {
    let target = trainer.iterationsDone.get() + opt.refine
    while trainer.iterationsDone.get() < target { Thread.sleep(forTimeInterval: 0.002) }
}
let wall = Date().timeIntervalSince(t0)
let final = trainer.stats()
let iters = trainer.iterationsDone.get()
trainer.stop()
while !trainer.isStopped { Thread.sleep(forTimeInterval: 0.01) }

var dumpRows: [[String: Any]] = []
func evalSet(_ fs: [Frame], tag: String, align: Int = 0) -> [MapTrainer.EvalResult] {
    var out: [MapTrainer.EvalResult] = []
    for f in fs {
        guard let inp = loadInput(f) else { continue }
        let r = trainer.evaluate([inp], alignSteps: align)
        if align > 0 { out += r; continue }
        out += r
        if !opt.dump.isEmpty, let e = r.first, let img = trainer.lastEvalImages {
            let dir = URL(fileURLWithPath: opt.dump)
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            img.render.withUnsafeBytes { try? Data($0).write(to: dir.appendingPathComponent("kf\(f.id)_render.f32")) }
            try? Data(img.target).write(to: dir.appendingPathComponent("kf\(f.id)_target.u8"))
            dumpRows.append(["id": f.id, "set": tag, "psnr": e.psnr, "psnrCovered": e.psnrCovered, "ssim": e.ssim,
                             "coverage": e.coverage, "width": img.width, "height": img.height, "image": f.image])
        }
    }
    return out
}
func mean(_ r: [MapTrainer.EvalResult], _ k: KeyPath<MapTrainer.EvalResult, Float>) -> Float {
    r.isEmpty ? 0 : r.map { $0[keyPath: k] }.reduce(0, +) / Float(r.count)
}
let heldR = evalSet(held, tag: "held")
let trainR = evalSet(opt.evalAll ? trained : trained.enumerated().filter { $0.offset % 8 == 0 }.map { $0.element },
                     tag: "train")
if !opt.dump.isEmpty, let data = try? JSONSerialization.data(withJSONObject: dumpRows, options: [.prettyPrinted]) {
    try? data.write(to: URL(fileURLWithPath: opt.dump).appendingPathComponent("views.json"))
}
func line(_ name: String, _ r: [MapTrainer.EvalResult]) -> String {
    String(format: "%@ (%d views): PSNR %.2f dB  covered %.2f dB  SSIM %.4f  coverage %.3f  depth err %.1f mm", name,
           r.count, mean(r, \.psnr), mean(r, \.psnrCovered), mean(r, \.ssim), mean(r, \.coverage), 1000 * mean(r, \.depthCovered))
}
print("EVAL " + line("held-out", heldR))
print("EVAL " + line("train", trainR))
if opt.evalAlign > 0 {
    let ha = evalSet(held, tag: "held", align: opt.evalAlign)
    print("EVAL-ALIGNED " + line("held-out", ha) + String(format: "  moved %.1f mm", mean(ha, \.alignMoveMm)))
    for (a, b) in zip(heldR, ha) { print(String(format: "  held kf%3d  %.2f -> %.2f dB  moved %.1f mm", a.id, a.psnr, b.psnr, b.alignMoveMm)) }
}
if opt.profileTBM {
    for f in [1, 2, 4] {
        let rows = trainer.profileAlignmentPass(scale: f)
        print("PROFILE pass 1/\(f): " + rows.map { String(format: "%@ %.2f", $0.0, $0.1) }.joined(separator: "  "))
    }
}
if !opt.posesOut.isEmpty {
    // frames.json rewritten with the training poses (keyframes in memory; others keep ARKit's), media symlinked
    let src = URL(fileURLWithPath: opt.dataset), dst = URL(fileURLWithPath: opt.posesOut)
    let fm = FileManager.default
    try? fm.createDirectory(at: dst, withIntermediateDirectories: true)
    for sub in ["images", "depth", "conf"] where !fm.fileExists(atPath: dst.appendingPathComponent(sub).path) {
        try? fm.createSymbolicLink(at: dst.appendingPathComponent(sub), withDestinationURL: src.appendingPathComponent(sub))
    }
    let poses = trainer.keyframeTransforms()
    if let data = try? Data(contentsOf: src.appendingPathComponent("frames.json")),
       var meta = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
       var fr = meta["frames"] as? [[String: Any]] {
        var moved = 0
        for i in fr.indices {
            guard let id = fr[i]["id"] as? Int, let T = poses[id] else { continue }
            fr[i]["transform"] = (0..<4).flatMap { r in (0..<4).map { c in Double(T[c][r]) } }
            moved += 1
        }
        meta["frames"] = fr
        if let out = try? JSONSerialization.data(withJSONObject: meta) { try? out.write(to: dst.appendingPathComponent("frames.json")) }
        print("POSES wrote \(moved) keyframe poses to \(dst.path)")
    }
}
let tbmLog = trainer.alignLog
if !tbmLog.isEmpty {
    let tried = tbmLog.filter { $0.tried }, acc = tbmLog.filter { $0.accepted }
    let ms = tbmLog.map { $0.gpuMs }.reduce(0, +) / Double(max(1, tried.count))
    print(String(format: "TBM keyframes %d  tried %d  accepted %d  mean move %.1f mm  turn %.2f deg  GPU %.1f ms per tried kf",
                 tbmLog.count, tried.count, acc.count,
                 acc.isEmpty ? 0 : acc.map { $0.moveMm }.reduce(0, +) / Float(acc.count),
                 acc.isEmpty ? 0 : acc.map { $0.turnDeg }.reduce(0, +) / Float(acc.count), ms))
    for r in tbmLog { print(String(format: "  tbm kf%3d r%d %@ cov %.2f mature %6.0f loss %.4f -> %.4f  move %5.1f mm %.2f deg  %.1f ms",
                                r.id, r.round, r.accepted ? "ACC" : (r.tried ? "rej" : "---"), r.coverage, r.mature, r.loss0, r.loss1,
                                r.moveMm, r.turnDeg, r.gpuMs)) }
}
// v9.2 metrics for what the owner sees on a return: (1) PSNR of the return views (trained keyframes >= 15 kf after
// an older one within 0.6 m / 35 deg, plus those older ones), (2) double layers: share of opaque surfels with another
// surfel of similar orientation 1.5-7.5 cm along their normal (a ghost copy), everywhere and inside the return views
func near(_ a: simd_float4x4, _ b: simd_float4x4) -> Bool {
    let fa = SIMD3<Float>(a.columns.2.x, a.columns.2.y, a.columns.2.z), fb = SIMD3<Float>(b.columns.2.x, b.columns.2.y, b.columns.2.z)
    return simd_length(a.columns.3 - b.columns.3) < 0.6 && acos(min(max(simd_dot(fa, fb), -1), 1)) < 35 * .pi / 180
}
var returnIds = Set<Int>(), returnNew = Set<Int>()
for (j, fj) in trained.enumerated() {
    for fi in trained.prefix(max(0, j - 14)) where near(fi.T, fj.T) { returnIds.insert(fi.id); returnIds.insert(fj.id); returnNew.insert(fj.id) }
}
let returnR = evalSet(trained.filter { returnIds.contains($0.id) }, tag: "return")
let returnNewR = returnR.filter { returnNew.contains($0.id) }
print("EVAL " + line("return", returnR) + String(format: "  (new views only %.2f dB, %d)", mean(returnNewR, \.psnr), returnNewR.count))
do {
    let gs = trainer.gaussianSnapshot()
    struct Cell: Hashable { let x: Int32, y: Int32, z: Int32 }
    let cs: Float = 0.01
    func cell(_ p: SIMD3<Float>) -> Cell { Cell(x: Int32((p.x / cs).rounded(.down)), y: Int32((p.y / cs).rounded(.down)), z: Int32((p.z / cs).rounded(.down))) }
    var pts: [(p: SIMD3<Float>, n: SIMD3<Float>, owner: Int)] = []
    let acc0 = trainer.loopLog.first { $0.accepted }
    let driftLo = (acc0?.matchId ?? 1_000_000) + 6, driftHi = (acc0?.id ?? -1_000_000) - 1
    for g in gs where g.scaleOwner.w >= 0 && 1 / (1 + exp(-g.posOpacity.w)) > 0.5 {
        let q = simd_normalize(simd_quatf(ix: g.rotation.y, iy: g.rotation.z, iz: g.rotation.w, r: g.rotation.x))
        pts.append((SIMD3(g.posOpacity.x, g.posOpacity.y, g.posOpacity.z), q.act(SIMD3<Float>(0, 0, 1)),
                    Int(g.scaleOwner.w + 0.5) >> Int(SP_LEVEL_BITS)))
    }
    var grid: [Cell: SIMD3<Float>] = [:]
    grid.reserveCapacity(pts.count)
    for p in pts { grid[cell(p.p)] = p.n }
    // return-view frusta (dataset poses, training-resolution intrinsics are not needed: normalised image coords)
    let views: [(w2c: simd_float4x4, K: [Float])] = trained.filter { returnIds.contains($0.id) }
        .map { ((($0.T) * kFlipYZ).inverse, $0.K) }
    var dbl = 0, dblIn = 0, nIn = 0, driftIn = 0, driftDblIn = 0
    for p in pts {
        var hit = false
        outer: for s in [Float(-1), 1] {
            for k in 0..<7 {
                let d = 0.015 + Float(k) * 0.01
                if let n2 = grid[cell(p.p + s * d * p.n)], abs(simd_dot(n2, p.n)) > 0.7 { hit = true; break outer }
            }
        }
        if hit { dbl += 1 }
        var inside = false
        for v in views {
            let c = v.w2c * SIMD4<Float>(p.p, 1)
            guard c.z > 0.1 && c.z < 3 else { continue }
            let u = v.K[0] * c.x / c.z + v.K[2], vv = v.K[1] * c.y / c.z + v.K[3]
            if u >= 0 && vv >= 0 && u < Float(imgW) && vv < Float(imgH) { inside = true; break }
        }
        if inside {
            nIn += 1
            if hit { dblIn += 1 }
            if p.owner >= driftLo && p.owner <= driftHi { driftIn += 1; if hit { driftDblIn += 1 } }
        }
    }
    print(String(format: "DOUBLE-LAYER opaque surfels %d: %.2f %% have a parallel surfel 1.5-7.5 cm along the normal; in the return views %.2f %% (of %d)",
                 pts.count, 100 * Float(dbl) / Float(max(1, pts.count)), 100 * Float(dblIn) / Float(max(1, nIn)), nIn))
    if acc0 != nil {
        print(String(format: "DOUBLE-LAYER drifted keyframes kf %d-%d own %d of the return-view surfels, %d of them doubled",
                     driftLo, driftHi, driftIn, driftDblIn))
    }
}
let lcLog = trainer.loopLog
if !lcLog.isEmpty {
    let acc = lcLog.filter { $0.accepted }
    print(String(format: "LOOP attempts %d  accepted %d  CPU mean %.1f ms max %.1f ms  odometry ICP %.1f ms per kf", lcLog.count, acc.count,
                 lcLog.map { $0.cpuMs }.reduce(0, +) / Double(lcLog.count), lcLog.map { $0.cpuMs }.max() ?? 0,
                 trainer.loopOdometryMs / Double(max(1, trained.count))))
}
print(String(format: "FROZEN %.1f %%", 100 * trainer.frozenFraction()))
print("SEED filled \(final.seedFilledTotal) fused \(final.seedFusedTotal)")
print("CARVE floaters removed \(final.carved) (incl. loop cleanup passes \(trainer.loopCleanupPasses))")
print(String(format: "WORK gaussians %d  iterations %d  wall %.1f s  %.1f it/s  GPU %.2f ms/it", final.gaussians, iters, wall,
             Double(iters) / max(wall, 1e-3), final.gpuMsPerIter))
if !opt.out.isEmpty {
    let res: [String: Any] = [
        "dataset": opt.dataset, "keyframes": trained.count, "heldOut": held.count, "ipk": opt.ipk, "realtime": opt.realtime,
        "gaussians": final.gaussians, "iterations": iters, "wallSeconds": wall, "gpuMsPerIter": final.gpuMsPerIter,
        "heldOutPSNR": mean(heldR, \.psnr), "heldOutPSNRCovered": mean(heldR, \.psnrCovered), "heldOutSSIM": mean(heldR, \.ssim),
        "heldOutCoverage": mean(heldR, \.coverage), "heldOutDepthErrM": mean(heldR, \.depthCovered),
        "trainPSNR": mean(trainR, \.psnr), "trainSSIM": mean(trainR, \.ssim),
        "settings": opt.set.map { "\($0.0)=\($0.1)" },
    ]
    if let data = try? JSONSerialization.data(withJSONObject: res, options: [.prettyPrinted, .sortedKeys]) {
        try? data.write(to: URL(fileURLWithPath: opt.out))
    }
    let ply = URL(fileURLWithPath: opt.out).deletingPathExtension().appendingPathExtension("ply")
    _ = trainer.exportPLY(to: ply)
}
