import Foundation
import Metal
import MetalKit
import ARKit
import UIKit
import QuartzCore
import simd

enum DisplayMode: Int, CaseIterable, Identifiable {
    case camera = 0, splat = 1, blend = 2, depth = 3, free = 4, freeDepth = 5, train = 6, scan = 7

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .camera: return "相机"
        case .splat: return "渲染"
        case .blend: return "叠加"
        case .depth: return "深度"
        case .free: return "自由"
        case .freeDepth: return "自由深度"
        case .train: return "训练"
        case .scan: return "扫描"
        }
    }

    var isFree: Bool { self == .free || self == .freeDepth }
    var needsSplats: Bool { self != .camera && self != .train && self != .scan }
    var renderDepth: Bool { self == .depth || self == .freeDepth }
}

/// UI <-> renderer shared view state (main thread only).
final class ViewState {
    var mode: DisplayMode = .camera
    var orbit = OrbitCamera()
    var needsOrbitReset = true
    var followsPhone = false
    var phoneTracking = WalkPhoneTracking()
    var showParticles = false
    var reduceMotion = false
    let spatialFX = SpatialFXState()
    var editor: SpatialEditSession?
    var playground: LivePlayground?
    var editorShowsSelection = true
    var surfaceEcho: SurfaceEcho?
    var flight: OrbitFlight?
    var playingOrbit = false
    var orbitStart: (time: CFTimeInterval, yaw: Float)?
    /// v8.5 reality <-> Gaussian portal (RevealEffects.swift)
    var portal: PortalReveal?
    /// v8.6 finger-drawn rift into a procedural jungle (RiftPortal.swift)
    var rift: RiftPortal?

}

/// MTKView delegate: draws the live camera image and the Gaussian map rendered from the current
/// phone pose (AR modes) or from a free orbit camera.
///
/// v2: visible splats are compacted on the GPU, only those are sorted (16-bit depth key, 2 radix
/// passes) and drawn with an indirect draw, so nothing scales with the full map size except one
/// cheap culling pass. The main thread never blocks: if the GPU is still busy with earlier frames
/// (e.g. because training is saturating it), the frame is skipped instead of stalling the UI.
final class DisplayRenderer: NSObject, MTKViewDelegate {
    private static let ring = 3

    private let ctx: MetalContext
    private let map: GaussianMap
    private let session: ARSession
    private let settings: Locked<SLAMSettings>
    private let previewSource: () -> (MTLTexture, Float)?
    private let loadSink: Locked<Double>
    /// v9 track-before-map: world-side ARKit -> map correction (MapTrainer.driftForDisplay); nil / identity when off
    var driftCorrection: Locked<simd_float4x4>?
    private func mapFrame(_ arkit: simd_float4x4) -> simd_float4x4 {
        (driftCorrection?.get() ?? matrix_identity_float4x4) * arkit
    }
    private let lateSink: Locked<Double>?
    /// presentedTime of the last live frame, for the late-presentation fraction fed to the trainer
    private let lastPresented = Locked<CFTimeInterval>(0)
    let viewState: ViewState
    let renderQuality: LiveRenderQuality?

    private var textureCache: CVMetalTextureCache?
    private let compositePSO: MTLRenderPipelineState
    private let scanPSO: MTLRenderPipelineState
    private let splatPSO: MTLRenderPipelineState
    private let editReviewPSO: MTLRenderPipelineState
    private let liveEWAPSO: MTLRenderPipelineState
    private let liveEWAPreprocess: MTLComputePipelineState
    private let spatialLivePreprocess: MTLComputePipelineState
    private let spatialReviewPreprocess: MTLComputePipelineState
    private let editLivePreprocess: MTLComputePipelineState
    private let editReviewPreprocess: MTLComputePipelineState
    private lazy var playgroundGPU = try? PlaygroundGPU(device: ctx.device, library: ctx.library)
    private let preprocessPSO: MTLComputePipelineState
    private let drawArgsPSO: MTLComputePipelineState
    // v8.1 sort reuse + chunk frustum culling
    private let dispatchArgsPSO: MTLComputePipelineState
    private let copyCountPSO: MTLComputePipelineState
    private let chunkBoundsPSO: MTLComputePipelineState
    private let chunkCullPSO: MTLComputePipelineState
    private let chunkBounds: MTLBuffer       // 2 float4 (min, max) per 256-Gaussian chunk
    private let chunkList: MTLBuffer         // indices of chunks that survived the frustum test
    private let chunkCount: MTLBuffer        // one uint per ring slot (shared: read back for the HUD)
    private let dispatchArgs: MTLBuffer      // [0..<12): chunked preprocess, [16..<28): reordered preprocess
    private let unusedIndexBuffer: MTLBuffer // bound to the index-mode inputs a mode does not read
    private let chunkCapable: Bool
    private var sortReuse = DisplaySortReuse()
    private var chunkPlan = DisplayChunkBounds()
    private var lastSortedValues: MTLBuffer?
    /// v8.5 birth animation: recently appended index ranges (RevealEffects.swift)
    private var birthTracker = GaussianBirthTracker()
    /// v8.1 HUD / metrics: frames that reused the last order, frames sorted, visible / total chunks of the last culled frame
    let sortStats = Locked(DisplaySortStats())
    private let sorter: GPURadixSort
    private let splats: MTLBuffer
    private let keys: MTLBuffer
    private let values: MTLBuffer
    private let keysTmp: MTLBuffer
    private let valuesTmp: MTLBuffer
    private let visibleCount: MTLBuffer      // one uint per ring slot (shared: read back for the HUD)
    private let drawArgs: MTLBuffer          // MTLDrawPrimitivesIndirectArguments per ring slot
    private var splatTarget: MTLTexture?
    private let dummyY: MTLTexture
    private let dummyCbCr: MTLTexture
    private let dummySplat: MTLTexture
    private let inflight = DispatchSemaphore(value: 2)
    private var frameIndex = 0
    let fps = Locked<Double>(0)
    let gpuMs = Locked<Double>(0)
    let internalScale = Locked<Float>(1)
    let liveEWA = Locked<Bool>(false)
    private let liveRenderBudget = Locked(LiveRenderBudget())
    let presentedFrames = Locked<Int>(0)
    let presentationCadence = PresentationCadence()
    private let collectCadence = ProcessInfo.processInfo.arguments.contains("-capture-metrics")
        || ProcessInfo.processInfo.environment["AFTERFIELD_CAPTURE_METRICS"] == "1"
    let visible = Locked<Int>(0)
    let skippedFrames = Locked<Int>(0)
    private var lastFrameTime: CFTimeInterval = 0

    private struct ReviewFrame: Equatable {
        var mode: DisplayMode
        var size: CGSize
        var target: SIMD3<Float>
        var angles: SIMD4<Float>
        var lens: SIMD3<Float>
        var rendering: SIMD4<Float>
        var particleHighlights: Bool
        var count: Int
    }
    private var lastReview: ReviewFrame?
    private var reviewChangedAt: Double = 0
    private var reviewSubmittedAt: Double = 0

    init?(ctx: MetalContext, map: GaussianMap, session: ARSession, settings: Locked<SLAMSettings>,
          viewState: ViewState, colorFormat: MTLPixelFormat,
          preview: @escaping () -> (MTLTexture, Float)?, loadSink: Locked<Double>,
          lateSink: Locked<Double>? = nil) {
        self.ctx = ctx
        self.map = map
        self.session = session
        self.settings = settings
        self.viewState = viewState
        self.renderQuality = LiveRenderQuality.enabled(device: ctx.device, library: ctx.library)
        self.previewSource = preview
        self.loadSink = loadSink
        self.lateSink = lateSink
        let lib = ctx.library
        do {
            let comp = MTLRenderPipelineDescriptor()
            comp.label = "composite"
            comp.vertexFunction = lib.makeFunction(name: "composite_vertex")
            comp.fragmentFunction = lib.makeFunction(name: "composite_fragment")
            comp.colorAttachments[0].pixelFormat = colorFormat
            compositePSO = try ctx.device.makeRenderPipelineState(descriptor: comp)

            let scan = MTLRenderPipelineDescriptor()
            scan.label = "measured map points"
            scan.vertexFunction = lib.makeFunction(name: "scan_point_vertex")
            scan.fragmentFunction = lib.makeFunction(name: "scan_point_fragment")
            scan.inputPrimitiveTopology = .point
            let color = scan.colorAttachments[0]!
            color.pixelFormat = colorFormat
            color.isBlendingEnabled = true
            color.sourceRGBBlendFactor = .one
            color.destinationRGBBlendFactor = .oneMinusSourceAlpha
            color.sourceAlphaBlendFactor = .one
            color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            scanPSO = try ctx.device.makeRenderPipelineState(descriptor: scan)

            let sp = MTLRenderPipelineDescriptor()
            sp.label = "splats"
            sp.vertexFunction = lib.makeFunction(name: "splat_vertex")
            sp.fragmentFunction = lib.makeFunction(name: "splat_fragment")
            sp.colorAttachments[0].pixelFormat = .rgba16Float
            sp.colorAttachments[0].isBlendingEnabled = true
            sp.colorAttachments[0].rgbBlendOperation = .add
            sp.colorAttachments[0].alphaBlendOperation = .add
            sp.colorAttachments[0].sourceRGBBlendFactor = .one
            sp.colorAttachments[0].sourceAlphaBlendFactor = .one
            sp.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            sp.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
            splatPSO = try ctx.device.makeRenderPipelineState(descriptor: sp)
            sp.label = "editable textured splats"
            sp.vertexFunction = lib.makeFunction(name: "splat_edit_vertex")
            sp.fragmentFunction = lib.makeFunction(name: "splat_edit_fragment")
            editReviewPSO = try ctx.device.makeRenderPipelineState(descriptor: sp)
            sp.label = "live EWA splats"
            sp.vertexFunction = lib.makeFunction(name: "live_ewa_vertex")
            sp.fragmentFunction = lib.makeFunction(name: "live_ewa_fragment")
            liveEWAPSO = try ctx.device.makeRenderPipelineState(descriptor: sp)
        } catch {
            print("Render pipeline error: \(error)")
            return nil
        }
        preprocessPSO = ctx.pipeline("display_preprocess")
        liveEWAPreprocess = ctx.pipeline("live_ewa_preprocess")
        spatialLivePreprocess = ctx.pipeline("live_ewa_preprocess_fx")
        spatialReviewPreprocess = ctx.pipeline("display_preprocess_fx")
        editLivePreprocess = ctx.pipeline("live_ewa_preprocess_edit")
        editReviewPreprocess = ctx.pipeline("display_preprocess_edit")
        drawArgsPSO = ctx.pipeline("make_draw_args")
        dispatchArgsPSO = ctx.pipeline("make_dispatch_args")
        copyCountPSO = ctx.pipeline("copy_uint")
        chunkBoundsPSO = ctx.pipeline("display_chunk_bounds")
        chunkCullPSO = ctx.pipeline("display_chunk_cull")
        // Chunked preprocessing launches exactly one 256-wide threadgroup per surviving chunk.
        chunkCapable = [preprocessPSO, liveEWAPreprocess, chunkBoundsPSO].allSatisfy {
            $0.maxTotalThreadsPerThreadgroup >= Int(SP_DISPLAY_CHUNK)
        }
        sorter = GPURadixSort(ctx: ctx)
        let cap = map.capacity
        splats = ctx.makeBuffer(length: cap * MemoryLayout<DisplaySplat>.stride, label: "display.splats")
        keys = ctx.makeBuffer(length: cap * 4, label: "display.keys")
        values = ctx.makeBuffer(length: cap * 4, label: "display.values")
        keysTmp = ctx.makeBuffer(length: cap * 4, label: "display.keysTmp")
        valuesTmp = ctx.makeBuffer(length: cap * 4, label: "display.valuesTmp")
        visibleCount = ctx.makeBuffer(length: DisplayRenderer.ring * 4, label: "display.visible", shared: true)
        memset(visibleCount.contents(), 0, visibleCount.length)
        drawArgs = ctx.makeBuffer(length: DisplayRenderer.ring * 16, label: "display.drawArgs")
        let chunks = (cap + Int(SP_DISPLAY_CHUNK) - 1) / Int(SP_DISPLAY_CHUNK)
        chunkBounds = ctx.makeBuffer(length: chunks * 32, label: "display.chunkBounds")
        chunkList = ctx.makeBuffer(length: chunks * 4, label: "display.chunkList")
        chunkCount = ctx.makeBuffer(length: DisplayRenderer.ring * 4, label: "display.chunkCount", shared: true)
        memset(chunkCount.contents(), 0, chunkCount.length)
        dispatchArgs = ctx.makeBuffer(length: 32, label: "display.dispatchArgs")
        unusedIndexBuffer = ctx.makeBuffer(length: 16, label: "display.unusedIndex")
        dummyY = ctx.makeTexture(.r8Unorm, width: 1, height: 1, usage: [.shaderRead], label: "dummyY")
        dummyCbCr = ctx.makeTexture(.rg8Unorm, width: 1, height: 1, usage: [.shaderRead], label: "dummyCbCr")
        dummySplat = ctx.makeTexture(.rgba16Float, width: 1, height: 1, usage: [.shaderRead], label: "dummySplat")
        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, ctx.device, nil, &cache)
        textureCache = cache
        super.init()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    private func cameraTexture(_ pb: CVPixelBuffer, _ format: MTLPixelFormat, plane: Int) -> CVMetalTexture? {
        guard let cache = textureCache else { return nil }
        let planar = CVPixelBufferIsPlanar(pb)
        let w = planar ? CVPixelBufferGetWidthOfPlane(pb, plane) : CVPixelBufferGetWidth(pb)
        let h = planar ? CVPixelBufferGetHeightOfPlane(pb, plane) : CVPixelBufferGetHeight(pb)
        var tex: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil, format, w, h, plane, &tex)
        return status == kCVReturnSuccess ? tex : nil
    }

    private func ensureTarget(width: Int, height: Int) -> MTLTexture {
        if let t = splatTarget, t.width == width, t.height == height { return t }
        let t = ctx.makeTexture(.rgba16Float, width: width, height: height,
                                usage: [.renderTarget, .shaderRead], label: "display.splatTarget")
        splatTarget = t
        return t
    }

    /// Normalised image rectangle that is visible on screen after ARKit's aspect-fill transform.
    private func visibleCrop(_ viewToImage: CGAffineTransform) -> SIMD4<Float> {
        let corners = [CGPoint(x: 0, y: 0), CGPoint(x: 1, y: 0), CGPoint(x: 0, y: 1), CGPoint(x: 1, y: 1)]
        let pts = corners.map { $0.applying(viewToImage) }
        let xs = pts.map { Float($0.x) }
        let ys = pts.map { Float($0.y) }
        let x0 = max(0, xs.min() ?? 0), x1 = min(1, xs.max() ?? 1)
        let y0 = max(0, ys.min() ?? 0), y1 = min(1, ys.max() ?? 1)
        return SIMD4<Float>(x0, y0, max(x1 - x0, 1e-3), max(y1 - y0, 1e-3))
    }

    /// Use the subject's measured distance as the pivot for the reveal shot.
    private static func focusDistance(_ frame: ARFrame) -> Float {
        guard let depth = frame.sceneDepth ?? frame.smoothedSceneDepth else { return 1.2 }
        let buffer = depth.depthMap
        guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return 1.2 }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        guard let address = CVPixelBufferGetBaseAddress(buffer), w >= 5, h >= 5 else { return 1.2 }
        let stride = CVPixelBufferGetBytesPerRow(buffer) / MemoryLayout<Float>.stride
        let samples = address.assumingMemoryBound(to: Float.self)
        var depths = [Float]()
        for y in -2...2 {
            for x in -2...2 {
                let z = samples[(h / 2 + y) * stride + w / 2 + x]
                if z.isFinite && z > 0.2 && z < 6 { depths.append(z) }
            }
        }
        guard depths.count >= 5 else { return 1.2 }
        depths.sort()
        return depths[depths.count / 2]
    }

    func beginLiveScan() {
        liveRenderBudget.update { $0.beginScan() }
    }

    func draw(in view: MTKView) {
        // Match the reference display queue. Never wait for a third frame on the UI thread.
        guard inflight.wait(timeout: .now()) == .success else {
            skippedFrames.update { $0 += 1 }
            return
        }
        let now = CACurrentMediaTime()
        let cfg = settings.get()
        let mode = viewState.mode
        let frame = session.currentFrame
        let playground = (mode == .splat || mode == .free) ? viewState.playground : nil
        let driverPose = playground?.driverCamera
        if driverPose == nil, viewState.followsPhone, mode.isFree, !viewState.needsOrbitReset, viewState.flight == nil,
           !viewState.playingOrbit, let frame, case .normal = frame.camera.trackingState {
            let pose = CameraPose(arkitTransform: frame.camera.viewMatrix(for: .portrait).inverse)
            viewState.phoneTracking.apply(orientation: simd_quatf(pose.camToWorld.rotation3x3),
                                          timestamp: frame.timestamp, to: &viewState.orbit)
        } else {
            viewState.phoneTracking.reset()
        }
        let editor = mode == .free ? viewState.editor : nil
        let spatial = editor == nil && playground == nil && (mode == .splat || mode == .free) && viewState.spatialFX.mode != .normal
            ? viewState.spatialFX.uniforms(at: now) : nil
        // Keep checking gestures every display refresh. A resting inspection only needs a periodic
        // GPU redraw for any final writes to the same map buffers by the background trainer.
        if editor == nil && playground == nil && spatial == nil && viewState.mode.isFree && !viewState.needsOrbitReset && viewState.flight == nil &&
            !viewState.playingOrbit && !(viewState.showParticles && !viewState.reduceMotion) &&
            !cfg.refineWhenPaused {
            let orbit = viewState.orbit
            let review = ReviewFrame(mode: viewState.mode, size: view.drawableSize, target: orbit.target,
                                     angles: SIMD4(orbit.yaw, orbit.pitch, orbit.roll, orbit.distance),
                                     lens: SIMD3(orbit.principal.x, orbit.principal.y, orbit.fovY),
                                     rendering: SIMD4(cfg.displayScale, cfg.depthRangeMin, cfg.depthRangeMax,
                                                      cfg.useSurfelTex ? 1 : 0),
                                     particleHighlights: viewState.showParticles, count: map.count)
            if review != lastReview { reviewChangedAt = now }
            lastReview = review
            if now - reviewChangedAt >= 0.30 && now - reviewSubmittedAt < 0.25 {
                inflight.signal()
                return
            }
            reviewSubmittedAt = now
        } else {
            lastReview = nil
        }
        if lastFrameTime > 0 {
            let dt = max(now - lastFrameTime, 1e-4)
            let f = fps.get()
            fps.set(f == 0 ? 1 / dt : 0.9 * f + 0.1 / dt)
        }
        lastFrameTime = now

        guard let cb = ctx.displayQueue.makeCommandBuffer() else {
            inflight.signal()
            return
        }
        cb.label = "display"
        let sem = inflight
        let slot = frameIndex % DisplayRenderer.ring
        frameIndex += 1

        let size = view.drawableSize
        let vw = max(1, Int(size.width)), vh = max(1, Int(size.height))
        if let echo = viewState.surfaceEcho, mode != .splat || now - echo.startedAt >= 1.1 {
            viewState.surfaceEcho = nil
        }
        // v8.5 portal: only in the AR views, and only while it is open; it adds one live splat render.
        var portalUniform: SIMD4<Float>?
        if let portal = viewState.portal {
            if frame != nil, mode == .camera || mode == .scan || mode == .blend || mode == .splat, playground == nil,
               let p = portal.uniform(at: now, viewport: SIMD2(Float(vw), Float(vh))) {
                portalUniform = p
            } else if portal.progress(at: now) == nil || frame == nil || !(mode == .camera || mode == .scan || mode == .blend || mode == .splat) {
                viewState.portal = nil
            }
        }
        // v8.6 jungle rift: replaces the scanned map in the splat pass and takes over the portal mask.
        var riftScene: JungleScene?
        if let rift = viewState.rift {
            if let frame, mode == .camera || mode == .scan || mode == .blend, playground == nil {
                let r = rift.update(frame: frame, viewport: size, now: now, device: ctx.device)
                if r.finished {
                    viewState.rift = nil
                } else if let u = r.uniform, let jungle = rift.jungle {
                    portalUniform = u
                    riftScene = jungle
                }
            } else {
                viewState.rift = nil
            }
        }
        let renderScale = cfg.displayScale
        let renderBudget = liveRenderBudget.get()
        let useEWA = renderBudget.usesEllipses(isLive: mode == .splat || portalUniform != nil, texturesEnabled: cfg.useSurfelTex,
                                               playgroundOpen: playground != nil,
                                               allowAutoFallback: cfg.liveAutoLightRender)
        liveEWA.set(useEWA)
        internalScale.set(mode.needsSplats ? renderScale : 1)
        var u = CompositeUniforms()
        u.viewport = SIMD4<Float>(Float(vw), Float(vh), 1 / Float(vw), 1 / Float(vh))
        u.mode = UInt32(mode == .scan ? DisplayMode.camera.rawValue : mode.rawValue)
        u.params = SIMD4<Float>(cfg.blend, cfg.depthRangeMin, cfg.depthRangeMax, 4.0 / 3.0)
        u.cropRect = SIMD4<Float>(0, 0, 1, 1)

        var cvRefs: [CVMetalTexture] = []
        var yTex = dummyY
        var cTex = dummyCbCr
        var viewToImage = CGAffineTransform.identity
        if let frame = frame {
            if (mode == .camera || mode == .blend || mode == .scan || portalUniform != nil), let y = cameraTexture(frame.capturedImage, .r8Unorm, plane: 0),
               let c = cameraTexture(frame.capturedImage, .rg8Unorm, plane: 1),
               let yt = CVMetalTextureGetTexture(y), let ct = CVMetalTextureGetTexture(c) {
                cvRefs.append(y)
                cvRefs.append(c)
                yTex = yt
                cTex = ct
            }
            viewToImage = frame.displayTransform(for: .portrait, viewportSize: size).inverted()
            u.viewToImage0 = SIMD4<Float>(Float(viewToImage.a), Float(viewToImage.c), Float(viewToImage.tx), 0)
            u.viewToImage1 = SIMD4<Float>(Float(viewToImage.b), Float(viewToImage.d), Float(viewToImage.ty), 0)
        }

        // ---- training preview ----
        var previewTex = dummySplat
        if mode == .train, let preview = previewSource() {
            previewTex = preview.0
            u.params.w = preview.1
        }

        // ---- splat pass ----
        let snapshot = map.versionedSnapshot()
        let params = riftScene?.buffer ?? editor?.params ?? snapshot.params
        let texParams = editor?.tex ?? snapshot.tex
        let n = riftScene?.count ?? editor?.count ?? snapshot.count
        var hasSplats = false
        if editor == nil {
            birthTracker.observe(count: snapshot.count, version: snapshot.version, now: now)
        }
        if (mode.needsSplats || portalUniform != nil) && n > 0 {
            var pose: CameraPose?
            var K: Intrinsics?
            if let driverPose {
                // The driver's view is already portrait-oriented. The live compositor uses an
                // identity map here instead of rotating/cropping the AR sensor image.
                let width = max(16, Int(Float(vw) * renderScale))
                let height = max(16, Int(Float(vh) * renderScale))
                let focal = 0.5 * Float(height) / tan(35 * .pi / 180)
                K = Intrinsics(fx: focal, fy: focal, cx: 0.5 * Float(width - 1), cy: 0.5 * Float(height - 1),
                               width: width, height: height)
                pose = driverPose
                u.viewToImage0 = SIMD4(1, 0, 0, 0)
                u.viewToImage1 = SIMD4(0, 1, 0, 0)
            } else if mode.isFree {
                if viewState.needsOrbitReset, let frame = frame {
                    let raw = frame.camera.viewMatrix(for: .portrait).inverse
                    let pose = riftScene == nil ? mapFrame(raw) : raw      // v9: the map's frame
                    let projection = frame.camera.projectionMatrix(for: .portrait, viewportSize: size,
                                                                   zNear: 0.01, zFar: 100)
                    viewState.orbit.reset(fromARKit: pose, distance: Self.focusDistance(frame))
                    viewState.orbit.fovY = 2 * atan(1 / projection.columns.1.y)
                    viewState.orbit.principal = SIMD2((1 - projection.columns.2.x) * 0.5,
                                                      (1 + projection.columns.2.y) * 0.5)
                    viewState.orbitStart = nil
                    viewState.needsOrbitReset = false
                }
                if let flight = viewState.flight {
                    viewState.orbit = flight.camera(at: now)
                    if now >= flight.end { viewState.flight = nil }
                }
                if viewState.playingOrbit {
                    if viewState.orbitStart == nil { viewState.orbitStart = (now, viewState.orbit.yaw) }
                    if let start = viewState.orbitStart {
                        // Keep the synthetic viewpoints close to captured surfaces. Ease into the first arc.
                        let t = Float(now - start.time)
                        let ramp = min(1, t / 1.2)
                        let angle = min(0.14, 0.085 / max(0.2, viewState.orbit.distance))
                        viewState.orbit.yaw = start.yaw + angle * sin(t * 2 * .pi / 9) * ramp * ramp * (3 - 2 * ramp)
                    }
                }
                let tw = max(16, Int(Float(vw) * cfg.displayScale))
                let th = max(16, Int(Float(vh) * cfg.displayScale))
                K = viewState.orbit.intrinsics(width: tw, height: th)
                pose = viewState.orbit.pose
            } else if let frame = frame {
                let crop = visibleCrop(viewToImage)
                let full = Intrinsics(arIntrinsics: frame.camera.intrinsics, resolution: frame.camera.imageResolution)
                let cw = crop.z * Float(full.width)
                let ch = crop.w * Float(full.height)
                let s = renderScale * Float(max(vw, vh)) / max(cw, ch)
                let tw = max(16, Int(cw * s))
                let th = max(16, Int(ch * s))
                let sx = Float(tw) / cw, sy = Float(th) / ch
                K = Intrinsics(fx: full.fx * sx, fy: full.fy * sy,
                               cx: (full.cx + 0.5 - crop.x * Float(full.width)) * sx - 0.5,
                               cy: (full.cy + 0.5 - crop.y * Float(full.height)) * sy - 0.5,
                               width: tw, height: th)
                // v9: the scanned map lives in the drift-corrected frame; the jungle portal scene in raw ARKit world
                let raw = frame.camera.transform
                pose = CameraPose(arkitTransform: riftScene == nil ? mapFrame(raw) : raw)
                u.cropRect = crop
            }
            if let pose = pose, let K = K {
                hasSplats = encodeSplats(cb, params: params, texParams: texParams, count: n,
                                         geometryVersion: editor == nil && riftScene == nil ? snapshot.version : -1, pose: pose,
                                         intrinsics: K, depth: mode.renderDepth, useTex: cfg.useSurfelTex, useEWA: useEWA, slot: slot,
                                         spatial: spatial, editor: editor, playground: playground, time: now,
                                         screenToSensor: mode.isFree || driverPose != nil ? .identity : viewToImage,
                                         sensorCrop: u.cropRect, driverView: driverPose != nil,
                                         sortReuseEnabled: cfg.displaySortReuse, chunkCullEnabled: cfg.displayChunkCull,
                                         grazingCos: useEWA ? cfg.liveGrazingCos : cfg.displayGrazingCos,
                                         birth: useEWA && cfg.birthAnimation && editor == nil && !mode.isFree && riftScene == nil)
            }
        }
        u.hasSplats = hasSplats ? 1 : 0
        if let portalUniform, hasSplats, !cvRefs.isEmpty { u.portal = portalUniform }

        // Optional metrics compare the actual displayed material
        // against this AR frame. These local camera textures are never bound to the pure compositor.
        if let renderQuality, playground == nil, mode == .splat, hasSplats, let target = splatTarget,
           let frame, case .normal = frame.camera.trackingState,
           renderQuality.shouldSample(timestamp: frame.timestamp, pose: frame.camera.transform),
           let qualityY = cameraTexture(frame.capturedImage, .r8Unorm, plane: 0),
           let qualityChroma = cameraTexture(frame.capturedImage, .rg8Unorm, plane: 1),
           let luma = CVMetalTextureGetTexture(qualityY),
           let chroma = CVMetalTextureGetTexture(qualityChroma) {
            cvRefs.append(qualityY)
            cvRefs.append(qualityChroma)
            renderQuality.encode(cb, splat: target, cameraY: luma, cameraCbCr: chroma,
                                 crop: u.cropRect, timestamp: frame.timestamp)
        }

        // ---- composite pass ----
        if let rpd = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
           let enc = cb.makeRenderCommandEncoder(descriptor: rpd) {
            enc.label = "composite"
            enc.setRenderPipelineState(compositePSO)
            enc.setFragmentTexture(yTex, index: 0)
            enc.setFragmentTexture(cTex, index: 1)
            enc.setFragmentTexture(hasSplats ? (splatTarget ?? dummySplat) : dummySplat, index: 2)
            enc.setFragmentTexture(previewTex, index: 3)
            enc.setFragmentBytes(&u, length: MemoryLayout<CompositeUniforms>.stride, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            if mode == .scan, riftScene == nil, n > 0, !cvRefs.isEmpty, let frame,
               let depth = (frame.sceneDepth ?? frame.smoothedSceneDepth)?.depthMap,
               CVPixelBufferGetPixelFormatType(depth) == kCVPixelFormatType_DepthFloat32,
               let ref = cameraTexture(depth, .r32Float, plane: 0),
               let texture = CVMetalTextureGetTexture(ref) {
                cvRefs.append(ref)
                drawScan(enc, frame: frame, depth: texture, params: params, count: n,
                         imageToView: viewToImage.inverted(),
                         pixelScale: Float(size.width / max(1, view.bounds.width)))
            }
            enc.endEncoding()
            if mode == .splat {
                let counter = presentedFrames
                let cadence = collectCadence ? presentationCadence : nil
                let sourceTimestamp = frame?.timestamp
                let fxMode = hasSplats ? (spatial?.mode ?? 0) : 0
                let late = lateSink
                let lastTime = lastPresented
                let frameInterval = 1.0 / Double(max(1, view.preferredFramesPerSecond))
                drawable.addPresentedHandler { presented in
                    if presented.presentedTime > 0 {
                        counter.update { $0 += 1 }
                        // A frame is late when it lands more than 1.5 intervals after the previous one.
                        // The EMA spans ~30 frames (~0.5 s at 60 Hz); gaps over 1 s (pauses) are ignored.
                        let previous = lastTime.update { t -> CFTimeInterval in
                            let before = t
                            t = presented.presentedTime
                            return before
                        }
                        let gap = presented.presentedTime - previous
                        if let late, previous > 0, gap < 1 {
                            let missed = gap > 1.5 * frameInterval ? 1.0 : 0.0
                            late.update { $0 = 0.967 * $0 + 0.033 * missed }
                        }
                        cadence?.record(time: presented.presentedTime, sourceFrameTimestamp: sourceTimestamp, fxMode: fxMode)
                    }
                }
            }
            cb.present(drawable)
        }

        let gpuBox = gpuMs
        let targetFPS = Double(view.preferredFramesPerSecond)
        let visBox = visible
        let sink = loadSink
        let counts = visibleCount
        let chunkCounts = chunkCount
        let sortStatsBox = sortStats
        let drewSplats = hasSplats
        let retainedCameraTextures = cvRefs
        let observesDetailedBudget = mode == .splat && !useEWA && hasSplats
        let budget = liveRenderBudget
        let scan = renderBudget.scan
        let lateBox = lateSink
        cb.addCompletedHandler { buffer in
            withExtendedLifetime(retainedCameraTextures) {}
            let ms = (buffer.gpuEndTime - buffer.gpuStartTime) * 1000
            gpuBox.set(ms)
            if observesDetailedBudget, buffer.status == .completed {
                let late = lateBox?.get() ?? 1
                budget.update { $0.recordDetailedFrame(gpuMs: ms, requestedFPS: targetFPS, scan: scan, lateFraction: late) }
            }
            // GPU milliseconds per second used by the display; the trainer leaves this much room
            let demand = min(1000.0, max(0, ms * targetFPS))
            sink.update { $0 = $0 == 0 ? demand : 0.85 * $0 + 0.15 * demand }
            if drewSplats {
                visBox.set(Int(counts.contents().load(fromByteOffset: slot * 4, as: UInt32.self)))
                let visibleChunks = Int(chunkCounts.contents().load(fromByteOffset: slot * 4, as: UInt32.self))
                sortStatsBox.update { $0.completed(slot: slot, visibleChunks: visibleChunks) }
            }
            sem.signal()
        }
        cb.commit()
    }

    /// Power-of-two strides retain the same sample lattice as the map grows.
    private static func sampleStride(count: Int, budget: Int) -> Int {
        var step = 1
        while (count + step - 1) / step > budget { step *= 2 }
        return step
    }

    /// Matches ScanProjection in Display.metal.
    private struct ScanProjection {
        var row0, row1, row2: SIMD4<Float>
        var normalizedIntrinsics: SIMD4<Float>
        var viewXAndPixelScale, viewY: SIMD4<Float>
    }

    /// Draw on the camera attachment directly. Only vertices with a corresponding live LiDAR
    /// surface reach the fragment stage. The scan pass never sorts or copies the scene.
    private func drawScan(_ enc: MTLRenderCommandEncoder, frame: ARFrame, depth: MTLTexture,
                          params: MTLBuffer, count: Int, imageToView t: CGAffineTransform,
                          pixelScale: Float) {
        // v9: map points are in the drift-corrected frame (drawScan only runs without the portal scene)
        let (r0, r1, r2) = CameraPose(arkitTransform: mapFrame(frame.camera.transform)).worldToCam.rowsWithTranslation
        let k = Intrinsics(arIntrinsics: frame.camera.intrinsics, resolution: frame.camera.imageResolution)
        let w = Float(k.width), h = Float(k.height)
        let normalized = SIMD4(k.fx / w, k.fy / h, (k.cx + 0.5) / w, (k.cy + 0.5) / h)
        var camera = ScanProjection(row0: r0, row1: r1, row2: r2, normalizedIntrinsics: normalized,
                                    viewXAndPixelScale: SIMD4(Float(t.a), Float(t.c), Float(t.tx), pixelScale),
                                    viewY: SIMD4(Float(t.b), Float(t.d), Float(t.ty), 0))
        enc.setRenderPipelineState(scanPSO)
        enc.setVertexBuffer(params, offset: 0, index: 0)
        enc.setVertexBytes(&camera, length: MemoryLayout.size(ofValue: camera), index: 1)
        enc.setVertexTexture(depth, index: 0)
        let stride = Self.sampleStride(count: count, budget: 4096)
        var sample = SIMD4<UInt32>(0, UInt32(stride), 0, 0)
        enc.setVertexBytes(&sample, length: MemoryLayout.size(ofValue: sample), index: 2)
        enc.drawPrimitives(type: .point, vertexStart: 0, vertexCount: (count + stride - 1) / stride)
    }

    /// Cull + compact visible 2DGS surfels, sort them back-to-front, draw them with 4x4 local textures.
    private func encodeSplats(_ cb: MTLCommandBuffer, params: MTLBuffer, texParams: MTLBuffer, count n: Int,
                              geometryVersion: Int, pose: CameraPose, intrinsics K: Intrinsics, depth: Bool, useTex: Bool, useEWA: Bool, slot: Int,
                              spatial: SpatialFXUniforms?, editor: SpatialEditSession?,
                              playground: LivePlayground?, time: Double,
                              screenToSensor: CGAffineTransform, sensorCrop: SIMD4<Float>, driverView: Bool,
                              sortReuseEnabled: Bool, chunkCullEnabled: Bool, grazingCos: Float, birth: Bool = false) -> Bool {
        let target = ensureTarget(width: K.width, height: K.height)
        let (r0, r1, r2) = pose.worldToCam.rowsWithTranslation
        var dc = DisplayCamera()
        dc.row0 = r0
        dc.row1 = r1
        dc.row2 = r2
        dc.intrinsics = K.packed
        dc.targetSize = SIMD2<UInt32>(UInt32(K.width), UInt32(K.height))
        dc.numGaussians = UInt32(n)
        dc.outputDepth = depth ? 1 : 0
        dc.nearZ = driverView ? 0.015 : 0.05
        dc.farZ = 100
        dc.limX = K.limX
        dc.limY = K.limY
        dc.useTex = useTex ? 1 : 0
        dc.grazingCos = grazingCos

        guard let enc = cb.makeComputeCommandEncoder() else { return false }
        enc.label = "display cull+sort"
        let countOffset = slot * 4
        // Only the optional free-view effect tints a sparse set of the actual textured surfels.
        let highlight = editor == nil && playground == nil && viewState.mode == .free && viewState.showParticles
        var echo = SIMD4<Float>(0, 0, 0, -1)
        if viewState.mode == .splat && !viewState.reduceMotion, let event = viewState.surfaceEcho {
            let t = Float((CACurrentMediaTime() - event.startedAt) / 1.1)
            if t >= 0 && t < 1 { echo = SIMD4(event.center, t) }
        }

        // v8.1: reuse the last back-to-front order while the projection is a pure function of
        // (pose, params) and the view has barely moved; see DisplaySortReuse for the error bounds.
        let reuseKey = DisplaySortReuse.Key(params: ObjectIdentifier(params), geometryVersion: geometryVersion,
                                            width: K.width, height: K.height, intrinsics: K.packed,
                                            nearZ: dc.nearZ, ewa: useEWA, depth: depth)
        // A frame can serve as (or reuse) a sorted base only if its slots map 1:1 to Gaussians and
        // its colours carry no time-dependent tint.
        let baseEligible = sortReuseEnabled && geometryVersion >= 0 && editor == nil && spatial == nil &&
            playground == nil && !driverView && !highlight && echo.w < 0
        let reuseEligible = baseEligible && lastSortedValues != nil
        let decision = sortReuse.decide(key: reuseKey, camToWorld: pose.camToWorld, count: n, eligible: reuseEligible,
                                        typicalDepth: viewState.mode.isFree ? viewState.orbit.distance : 1)
        // Spatial effects and edits move Gaussians inside the preprocess, so their boxes would be wrong.
        let chunked = decision == .full && chunkCullEnabled && chunkCapable && geometryVersion >= 0 &&
            editor == nil && spatial == nil
        let preprocessPSOForFrame: MTLComputePipelineState
        if editor != nil {
            preprocessPSOForFrame = useEWA ? editLivePreprocess : editReviewPreprocess
        } else if spatial != nil {
            preprocessPSOForFrame = useEWA ? spatialLivePreprocess : spatialReviewPreprocess
        } else {
            preprocessPSOForFrame = useEWA ? liveEWAPreprocess : preprocessPSO
        }

        ctx.encodeFill(enc, buffer: visibleCount, offset: countOffset, value: 0, count: 1)
        ctx.encodeFill(enc, buffer: chunkCount, offset: countOffset, value: 0, count: 1)
        var reuseSource = countOffset
        if case .reuse(let fromSlot) = decision {
            reuseSource = fromSlot * 4
            // the reused frame draws exactly the sorted frame's visible count
            enc.setBuffer(visibleCount, offset: reuseSource, index: 0)
            enc.setBuffer(visibleCount, offset: countOffset, index: 1)
            enc.dispatch1D(copyCountPSO, count: 1)
            enc.setBuffer(visibleCount, offset: countOffset, index: 0)
            enc.setBuffer(dispatchArgs, offset: 16, index: 1)
            enc.setValue(UInt32(SP_DISPLAY_CHUNK), index: 2)
            enc.dispatch1D(dispatchArgsPSO, count: 1)
            dc.indexMode = SP_DISPLAY_INDEX_REORDER
        } else if chunked {
            let chunks = (n + Int(SP_DISPLAY_CHUNK) - 1) / Int(SP_DISPLAY_CHUNK)
            if let range = chunkPlan.plan(params: ObjectIdentifier(params), version: geometryVersion, count: n) {
                var bp = DisplayChunkBoundsParams(numGaussians: UInt32(n), firstChunk: UInt32(range.lowerBound),
                                                  padding: chunkPlan.padding, pad0: 0)
                enc.setBuffer(params, offset: 0, index: 0)
                enc.setBuffer(chunkBounds, offset: 0, index: 1)
                enc.setBytes(&bp, length: MemoryLayout<DisplayChunkBoundsParams>.stride, index: 2)
                enc.dispatchGroups(chunkBoundsPSO, groups: range.count, threads: Int(SP_DISPLAY_CHUNK))
            }
            let pl = DisplayChunkBounds.planes(rows: (r0, r1, r2), intrinsics: K.packed, width: K.width, height: K.height,
                                               nearZ: dc.nearZ, farZ: dc.farZ)
            var cull = DisplayChunkCull(plane0: pl[0], plane1: pl[1], plane2: pl[2], plane3: pl[3],
                                        plane4: pl[4], plane5: pl[5], numChunks: UInt32(chunks),
                                        pad0: 0, pad1: 0, pad2: 0)
            enc.setBuffer(chunkBounds, offset: 0, index: 0)
            enc.setBytes(&cull, length: MemoryLayout<DisplayChunkCull>.stride, index: 1)
            enc.setBuffer(chunkList, offset: 0, index: 2)
            enc.setBuffer(chunkCount, offset: countOffset, index: 3)
            enc.dispatch1D(chunkCullPSO, count: chunks)
            enc.setBuffer(chunkCount, offset: countOffset, index: 0)
            enc.setBuffer(dispatchArgs, offset: 0, index: 1)
            enc.setValue(UInt32(1), index: 2)
            enc.dispatch1D(dispatchArgsPSO, count: 1)
            dc.indexMode = SP_DISPLAY_INDEX_CHUNKED
        } else {
            dc.indexMode = SP_DISPLAY_INDEX_DIRECT
            if !(chunkCullEnabled && chunkCapable) { chunkPlan.invalidate() }
        }

        enc.setBuffer(params, offset: 0, index: 0)
        enc.setBytes(&dc, length: MemoryLayout<DisplayCamera>.stride, index: 1)
        enc.setBuffer(splats, offset: 0, index: 2)
        enc.setBuffer(keys, offset: 0, index: 3)
        enc.setBuffer(values, offset: 0, index: 4)
        enc.setBuffer(visibleCount, offset: countOffset, index: 5)
        let timePhase = viewState.reduceMotion ? 0 : Float((CACurrentMediaTime() / 4).truncatingRemainder(dividingBy: 1))
        let phase = highlight ? timePhase : -1
        var effect = SIMD2<Float>(phase, Float(max(16, Self.sampleStride(count: n, budget: 4096)) - 1))
        enc.setBytes(&effect, length: MemoryLayout.size(ofValue: effect), index: 6)
        // v8.5 birth animation (LegacyLive.metal): batch start indices and ages [s] of recently appended
        // surfels. Off (batchCount 0) outside the live EWA path, so review and edit draw the learned colour.
        var starts = SIMD8<UInt32>(repeating: 0)
        var gains = SIMD8<Float>(repeating: 0)
        var batchCount: UInt32 = 0
        if birth && useEWA && geometryVersion >= 0 {
            (starts, gains, batchCount) = birthTracker.uniforms(now: CACurrentMediaTime())
        }
        enc.setBytes(&starts, length: MemoryLayout.size(ofValue: starts), index: 7)
        enc.setBytes(&gains, length: MemoryLayout.size(ofValue: gains), index: 8)
        enc.setBytes(&batchCount, length: MemoryLayout.size(ofValue: batchCount), index: 9)
        enc.setBytes(&echo, length: MemoryLayout.size(ofValue: echo), index: 10)
        enc.setBuffer(dc.indexMode == SP_DISPLAY_INDEX_CHUNKED ? chunkList : unusedIndexBuffer, offset: 0, index: 15)
        enc.setBuffer(dc.indexMode == SP_DISPLAY_INDEX_REORDER ? visibleCount : unusedIndexBuffer,
                      offset: dc.indexMode == SP_DISPLAY_INDEX_REORDER ? reuseSource : 0, index: 16)
        let indexThreads = MTLSize(width: Int(SP_DISPLAY_CHUNK), height: 1, depth: 1)
        if let editor {
            var edit = editor.uniforms(pose: pose, time: time, showSelection: viewState.editorShowsSelection)
            enc.setBytes(&edit, length: MemoryLayout<EditAndLightUniforms>.stride, index: 12)
            enc.setBuffer(editor.meta, offset: 0, index: 13)
            enc.setBuffer(editor.textureSource, offset: 0, index: 14)
        } else if var spatial {
            enc.setBytes(&spatial, length: MemoryLayout<SpatialFXUniforms>.stride, index: 11)
        }
        switch dc.indexMode {
        case SP_DISPLAY_INDEX_CHUNKED:
            enc.setComputePipelineState(preprocessPSOForFrame)
            enc.dispatchThreadgroups(indirectBuffer: dispatchArgs, indirectBufferOffset: 0, threadsPerThreadgroup: indexThreads)
        case SP_DISPLAY_INDEX_REORDER:
            enc.setComputePipelineState(preprocessPSOForFrame)
            enc.dispatchThreadgroups(indirectBuffer: dispatchArgs, indirectBufferOffset: 16, threadsPerThreadgroup: indexThreads)
        default:
            enc.dispatch1D(preprocessPSOForFrame, count: n)
        }
        let sortedValues: MTLBuffer
        if case .reuse = decision, let previous = lastSortedValues {
            sortedValues = previous
            sortReuse.recordReuse(slot: slot)
        } else {
            sortedValues = sorter.encode(enc, keys: keys, values: values, tmpKeys: keysTmp, tmpValues: valuesTmp,
                                         count: .gpu(visibleCount, countOffset), passes: 2).values
            if baseEligible {
                sortReuse.recordFull(key: reuseKey, camToWorld: pose.camToWorld, count: n, slot: slot)
                lastSortedValues = sortedValues
            } else {
                sortReuse.invalidate()
                lastSortedValues = nil
            }
        }
        let frameKind: DisplaySortStats.Kind = decision == .full ? (chunked ? .culled : .sorted) : .reused
        sortStats.update { $0.encoded(slot: slot, kind: frameKind, chunks: (n + Int(SP_DISPLAY_CHUNK) - 1) / Int(SP_DISPLAY_CHUNK)) }
        enc.setBuffer(visibleCount, offset: countOffset, index: 0)
        enc.setBuffer(drawArgs, offset: slot * 16, index: 1)
        enc.dispatch1D(drawArgsPSO, count: 1)
        enc.endEncoding()

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = target
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        rpd.colorAttachments[0].storeAction = .store
        guard let re = cb.makeRenderCommandEncoder(descriptor: rpd) else { return false }
        re.label = "splats"
        re.setRenderPipelineState(useEWA ? liveEWAPSO : (editor == nil ? splatPSO : editReviewPSO))
        re.setVertexBuffer(splats, offset: 0, index: 0)
        re.setVertexBuffer(sortedValues, offset: 0, index: 1)
        var targetSize = SIMD2<Float>(Float(target.width), Float(target.height))   // v8.3: fitted-quad vertex shader
        re.setVertexBytes(&targetSize, length: MemoryLayout<SIMD2<Float>>.stride, index: 2)
        var fp = DisplayFragParams()
        fp.outputDepth = depth ? 1 : 0
        fp.useTex = useTex ? 1 : 0
        fp.nearZ = dc.nearZ
        re.setFragmentBytes(&fp, length: MemoryLayout<DisplayFragParams>.stride, index: 0)
        if !useEWA { re.setFragmentBuffer(texParams, offset: 0, index: 1) }
        re.drawPrimitives(type: .triangleStrip, indirectBuffer: drawArgs, indirectBufferOffset: slot * 16)
        re.endEncoding()
        if driverView, let playground, let gpu = playgroundGPU {
            playground.encode(cb, gpu: gpu, params: params, count: n, target: target, depth: nil,
                              pose: pose, intrinsics: K, camera: dc, now: time,
                              screenToSensor: screenToSensor, crop: sensorCrop)
        } else if editor?.needsPick == true || playground?.needsFrame == true {
            if let gpu = playgroundGPU,
               let sceneDepth = gpu.encodeDepth(commandBuffer: cb, splats: splats, order: sortedValues,
                                                visibleCount: visibleCount, countOffset: countOffset,
                                                drawArgs: drawArgs, argsOffset: slot * 16, camera: dc, ewa: useEWA) {
                editor?.capturePick(cb, color: target, depth: sceneDepth, pose: pose, intrinsics: K)
                playground?.encode(cb, gpu: gpu, params: params, count: n, target: target, depth: sceneDepth,
                                   pose: pose, intrinsics: K, camera: dc, now: time,
                                   screenToSensor: screenToSensor, crop: sensorCrop)
            } else {
                editor?.failCapture()
                playground?.failCapture()
            }
        }
        return true
    }
}
