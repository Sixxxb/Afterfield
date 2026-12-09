import Foundation
import SwiftUI
import MetalKit
import ARKit

struct EngineStats {
    var tracking = "—"
    var gaussians = 0
    var capacity = 0
    var keyframes = 0
    var iterations = 0
    var itersPerSecond = 0.0
    var gpuMsPerIter = 0.0
    var wallMsPerIter = 0.0
    var activeTiles: Float = 1
    var psnr: Float = 0
    var psnrCovered: Float = 0
    var depthL1: Float = 0
    var depthCovered: Float = 0
    var coverage: Float = 0
    var lidarValid: Float = 0
    var selfTest = "自检中…"
    var selfTestPassed = false
    var benchmark = ""
    var lastProfile = ""          // last stage-by-stage timing (startup benchmark or last pause)
    var refining = false
    var visible = 0
    var fps = 0.0
    var displayGpuMs = 0.0
    var liveEWA = false
    var displayReuseFraction = 0.0   // v8.1: share of display frames that reused the last sort
    var displayVisibleChunks = 0
    var displayChunks = 0
    var fxMode: UInt32 = 0
    var playing = false
    var carPlaced = false
    var carGrounded = false
    var carProbeSamples = 0
    var micWaves = 0
    var manualWaves = 0
    var instances = 0
    var instanceCapacity = 0
    var lastAdded = 0
    var corrections = 0
    var carved = 0
    var verifyRejected = 0          // v4.0
    var verifyFlushes = 0
    var tsdfCarved = 0
    var tsdfBlocks = 0
    var tsdfMaxBlocks = 0
    var tsdfOverflow = 0
    var keyframeGpuMs = 0.0
    var tbmTried = 0                // v9 track-before-map (TrainerStats)
    var tbmAccepted = 0
    var tbmLastMs = 0.0
    var tbmMeanMs = 0.0
    var tbmMoveMm = 0.0
    var loopTried = 0, loopAccepted = 0
    var loopLastMs = 0.0, loopLastMm = 0.0, loopLastDeg = 0.0
    var tsdfCarveMs = 0.0
    var memoryMB = 0
    var thermal = ""
    // v5
    var psnrHR: Float = 0
    var detailSeeds = 0
    var detailRejected = 0
    var detailDeferred = 0
    var hrCrops = 0
    var hrKeyframes = 0
    var poseRefined = 0
    var poseCorrMm: Float = 0
    var poseCorrDeg: Float = 0
    var blurSkipped = 0
}

struct ExportItem: Identifiable {
    let id = UUID()
    let url: URL
}

enum SceneWorkspace: Equatable {
    case scene, effects, edit, lighting, play
}

/// Main-thread façade used by SwiftUI: owns the AR session, the trainer thread and the renderer.
final class SLAMEngine: ObservableObject {
    @Published var stats = EngineStats()
    @Published var isMapping = false
    @Published private(set) var isShowcasePlaying = false
    @Published var mode: DisplayMode = .camera {
        didSet {
            if mode != .free { stopShowcase() }
            viewState.mode = mode
            if oldValue != mode {
                if mode != .free && mode != .splat { selectWorkspace(.scene) }
                clearSpatialFX()
                updateHandControl()
                if oldValue == .splat { ar?.cancelEcho() }
                if oldValue == .splat || mode == .splat {
                    renderer?.presentationCadence.interrupt()
                    clearEcho()
                }
            }
            if mode.isFree && !oldValue.isFree { viewState.needsOrbitReset = true }
            if oldValue != mode {
                // v8.5 portal: switching from the camera to the Gaussian view opens it once from the centre
                let cfg = settings.get()
                if mode == .splat && (oldValue == .camera || oldValue == .scan || oldValue == .blend) &&
                    cfg.portalReveal && !viewState.reduceMotion && stats.gaussians > 0 {
                    viewState.portal = PortalReveal(kind: .auto, style: PortalStyle(rawValue: cfg.portalStyle) ?? .circle,
                                                    center: SIMD2(0.5, 0.5), startedAt: CACurrentMediaTime())
                } else {
                    viewState.portal = nil
                }
                viewState.rift = nil
            }
        }
    }

    // MARK: v8.5 reality <-> Gaussian portal (held finger in the camera / scan view)
    var portalGestureAvailable: Bool { mode == .camera || mode == .scan || mode == .blend }

    func beginPortal(at point: CGPoint, in size: CGSize) -> Bool {
        let cfg = settings.get()
        guard cfg.portalReveal, portalGestureAvailable, stats.gaussians > 0, size.width > 0, size.height > 0 else { return false }
        viewState.portal = PortalReveal(kind: .held, style: PortalStyle(rawValue: cfg.portalStyle) ?? .circle,
                                        center: SIMD2(Float(point.x / size.width), Float(point.y / size.height)),
                                        startedAt: CACurrentMediaTime())
        return true
    }

    func movePortal(to point: CGPoint, in size: CGSize) {
        guard var portal = viewState.portal, portal.kind == .held, portal.releasedAt == nil,
              size.width > 0, size.height > 0 else { return }
        portal.center = SIMD2(Float(min(max(point.x / size.width, 0), 1)), Float(min(max(point.y / size.height, 0), 1)))
        viewState.portal = portal
    }

    func endPortal() {
        viewState.portal?.release(at: CACurrentMediaTime())
    }

    // MARK: v8.6 jungle rift (finger-drawn circle, pinch + release to step through)
    var riftDrawAvailable: Bool { settings.get().jungleRift && portalGestureAvailable }
    var riftActive: Bool { viewState.rift != nil }
    var riftHint: String? { viewState.rift?.hint }

    func openRift(center: CGPoint, radius: CGFloat, in size: CGSize) {
        guard riftDrawAvailable, size.width > 0, size.height > 0 else { return }
        viewState.portal = nil
        viewState.rift = RiftPortal(center: SIMD2(Float(center.x / size.width), Float(center.y / size.height)),
                                    radius: Float(radius / size.height), now: CACurrentMediaTime())
    }

    /// state: 0 began, 1 changed (cumulative scale), 2 ended, 3 cancelled
    func riftPinch(_ state: Int, scale: CGFloat) {
        viewState.rift?.pinch(state, scale: Float(scale), now: CACurrentMediaTime())
    }
    @Published private(set) var workspace: SceneWorkspace = .scene
    @Published private(set) var preparingEditor = false
    @Published private(set) var editor: SpatialEditSession?
    @Published private(set) var playground: LivePlayground?
    private var editGeneration = UUID()
    @Published private(set) var spatialFXMode = SpatialFXMode.normal
    @Published private(set) var foldCurvature: Float = 0.45
    @Published private(set) var spatialAudioStatus: String?
    private let shockAudio = AudioShockwaveController()
    private var vortexRequest: UUID?
    private var micWaves = 0, manualWaves = 0
    private let fxProbe = SpatialFXScanProbe.requested()
    @Published private(set) var walking = false {
        didSet {
            viewState.followsPhone = walking
            viewState.phoneTracking.reset()
        }
    }
    @Published var particles = false { didSet { viewState.showParticles = particles } }
    @Published var handControl = false { didSet { updateHandControl() } }
    @Published private(set) var places: [SceneWaypoint] = []
    @Published private(set) var selectedPlace: UUID?
    @Published private(set) var echoMessage: String?
    private var echoToken: UUID?
    private var measuredEcho = false
    private let probeEcho = ProcessInfo.processInfo.arguments.contains("-probe-live-echo")
    private weak var metalView: MTKView?
    private var activeScene = true
    private var previousIdleTimer: Bool?
    private lazy var hands = HandGestureController { [weak self] in
        guard let self, self.canUseHands else { return }
        if self.isShowcasePlaying { self.stopShowcase() } else { self.startShowcase() }
    }
    @Published var errorMessage: String?
    @Published var exportItem: ExportItem?
    @Published var isExporting = false
    @Published var isProfiling = false
    @Published var profileText = ""
    @Published var isExportingDataset = false
    @Published var datasetItem: ExportItem?        // presented by the settings sheet
    @Published var datasetError: String?
    @Published private(set) var currentSettings: SLAMSettings

    let settings: Locked<SLAMSettings>
    let viewState = ViewState()
    private var ctx: MetalContext?
    private var trainer: MapTrainer?
    private var ar: ARSessionController?
    private var renderer: DisplayRenderer?
    private var timer: Timer?
    private let liveMetrics = LiveScanMetrics.enabled()

    init() {
        let s = SLAMSettings.deviceDefaults()
        settings = Locked(s)
        currentSettings = s
        viewState.mode = mode
        guard ARSessionController.isSupported else {
            errorMessage = "需要带 LiDAR 的设备（iPhone 12 Pro 及以后的 Pro 机型 / iPad Pro）。"
            return
        }
        guard let ctx = MetalContext() else {
            errorMessage = "需要支持 Metal 3 的 GPU（A14 及以上）。"
            return
        }
        self.ctx = ctx
        let trainer = MapTrainer(ctx: ctx, settings: settings)
        let ar = ARSessionController(settings: settings)
        ar.trainer = trainer
        self.trainer = trainer
        self.ar = ar
        trainer.start()
        ar.run()
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            self?.refreshStats()
        }
    }

    deinit {
        timer?.invalidate()
        trainer?.stop()
    }

    /// Called once by the SwiftUI wrapper when the MTKView is created.
    func attach(view: MTKView) {
        guard let ctx = ctx, let trainer = trainer, let ar = ar else { return }
        metalView = view
        view.device = ctx.device
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = true
        view.preferredFramesPerSecond = 60
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = true
        if let r = DisplayRenderer(ctx: ctx, map: trainer.map, session: ar.session, settings: settings,
                                   viewState: viewState, colorFormat: view.colorPixelFormat,
                                   preview: { [weak trainer] in trainer?.preview },
                                   loadSink: trainer.displayLoad, lateSink: trainer.displayLate) {
            renderer = r
            r.driftCorrection = trainer.driftForDisplay    // v9: render the map in its track-before-map frame
            view.delegate = r
        } else {
            errorMessage = "渲染管线创建失败"
        }
    }

    // MARK: actions

    func toggleMapping() {
        setMapping(!isMapping)
    }

    private func setMapping(_ on: Bool) {
        if on {
            selectWorkspace(.scene)
            stopShowcase()
            measuredEcho = false
            micWaves = 0
            manualWaves = 0
            fxProbe?.reset()
            renderer?.beginLiveScan()
            renderer?.presentationCadence.reset()
            renderer?.renderQuality?.reset()
            liveMetrics?.begin(presented: renderer?.presentedFrames.get() ?? 0)
        } else if isMapping, liveMetrics != nil, let ar, let trainer {
            var finalStats = stats
            finalStats.fxMode = spatialFXMode.rawValue
            finalStats.micWaves = micWaves
            finalStats.manualWaves = manualWaves
            liveMetrics?.sample(finalStats, trainer: trainer.stats(), capture: ar.captureCounts.get(), pure: mode == .splat,
                                presented: renderer?.presentedFrames.get() ?? 0,
                                scale: renderer?.internalScale.get() ?? 0, targetFPS: metalView?.preferredFramesPerSecond ?? 0,
                                cadence: renderer?.presentationCadence.snapshot, quality: renderer?.renderQuality?.snapshot, final: true)
        }
        isMapping = on
        if !on {
            clearSpatialFX()
            if workspace == .play { selectWorkspace(.scene) }
        }
        if on && previousIdleTimer == nil {
            previousIdleTimer = UIApplication.shared.isIdleTimerDisabled
            UIApplication.shared.isIdleTimerDisabled = true
        } else if !on, let prior = previousIdleTimer {
            UIApplication.shared.isIdleTimerDisabled = prior
            previousIdleTimer = nil
        }
        updateHandControl()
        if !on {
            clearEcho()
        }
        if on { profileText = "" }
        trainer?.mappingEnabled.set(on)
        ar?.setMapping(on)
        if on && settings.get().lockExposure {
            ar?.setExposureLocked(true, maxExposureMs: settings.get().maxExposureMs)
        } else if !on {
            ar?.setExposureLocked(false)
        }

    }

    func reset() {
        selectWorkspace(.scene)
        stopShowcase()
        mode = .camera
        setMapping(false)
        profileText = ""
        for place in places { ar?.session.remove(anchor: place.anchor) }
        places.removeAll()
        selectedPlace = nil
        walking = false
        ar?.clearKeyframeAnchors()
        trainer?.requestReset()
        viewState.needsOrbitReset = true
    }

    func exportPLY() {
        guard let trainer = trainer, !isExporting else { return }
        isExporting = true
        trainer.requestExport { [weak self] url in
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.isExporting = false
                if let url = url {
                    self.exportItem = ExportItem(url: url)
                } else {
                    self.errorMessage = "导出失败"
                }
            }
        }
    }

    /// COLMAP text dataset (keyframe JPEGs + ARKit poses + Gaussian centres) for offline training
    /// in msplat-ios / msplat / gsplat / nerfstudio.
    func exportDataset() {
        guard let trainer = trainer, !isExportingDataset else { return }
        isExportingDataset = true
        datasetError = nil
        trainer.requestDatasetExport { [weak self] url in
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.isExportingDataset = false
                if let url = url {
                    self.datasetItem = ExportItem(url: url)
                } else {
                    self.datasetError = "数据集导出失败：需要在设置里打开“记录数据集”后重新扫描。"
                }
            }
        }
    }

    /// Times every stage of one training iteration (see MapTrainer.performProfile).
    func profile() {
        guard let trainer = trainer, !isProfiling else { return }
        isProfiling = true
        trainer.requestProfile { [weak self] text in
            DispatchQueue.main.async {
                self?.isProfiling = false
                self?.profileText = text
            }
        }
    }

    func apply(settings newValue: SLAMSettings) {
        let changedDepth = currentSettings.useSmoothedDepth != newValue.useSmoothedDepth
        settings.set(newValue)
        currentSettings = newValue
        if changedDepth && activeScene {
            ar?.depthPreferenceChanged()
            // v8.4: re-running the session hands the capture device back to auto exposure; re-lock it while mapping
            if isMapping && newValue.lockExposure {
                let maxMs = newValue.maxExposureMs
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                    guard let self, self.isMapping else { return }
                    self.ar?.setExposureLocked(true, maxExposureMs: maxMs)
                }
            }
        }
    }

    func handleScenePhase(_ phase: ScenePhase) {
        activeScene = phase == .active
        if !activeScene { viewState.phoneTracking.reset() }
        updateHandControl()
        switch phase {
        case .background:
            if workspace == .play { selectWorkspace(.scene) }
            clearSpatialFX()
            stopShowcase()
            if isMapping { setMapping(false) }
            ar?.pause()
        case .active:
            ar?.resume()
        default:
            break
        }
    }

    // MARK: free-view camera

    func startShowcase() {
        guard !isMapping, !isShowcasePlaying, let trainer, trainer.map.count > 0 else { return }
        mode = .free
        viewState.flight = nil
        walking = false
        viewState.orbitStart = nil
        viewState.playingOrbit = true
        isShowcasePlaying = true
    }

    func stopShowcase() {
        viewState.flight = nil
        viewState.playingOrbit = false
        viewState.orbitStart = nil
        if isShowcasePlaying { isShowcasePlaying = false }
    }

    func orbit(dx: CGFloat, dy: CGFloat) {
        stopShowcase()
        viewState.orbit.turn(dx: Float(dx), dy: Float(dy), walking: walking)
    }

    func zoom(_ factor: CGFloat) {
        stopShowcase()
        viewState.orbit.dolly(scale: Float(factor), walking: walking)
    }

    func pan(dx: CGFloat, dy: CGFloat, height: CGFloat) {
        stopShowcase()
        viewState.orbit.slide(dx: Float(dx), dy: Float(dy), viewportHeight: Float(height))
    }

    func twistView(by radians: CGFloat) {
        stopShowcase()
        viewState.orbit.twist(radians: Float(radians))
    }

    func levelView() {
        stopShowcase()
        viewState.orbit.roll = 0
    }

    func toggleWalk() {
        stopShowcase()
        walking.toggle()
    }


    func selectWorkspace(_ choice: SceneWorkspace) {
        guard choice != workspace else { return }
        let editing = choice == .edit || choice == .lighting
        if editing {
            guard !isMapping, mode == .free, let trainer, let ctx, trainer.map.count > 0 else { return }
            if editor == nil && !preparingEditor {
                preparingEditor = true
                let token = UUID()
                editGeneration = token
                trainer.pauseForEditing { [weak self, weak trainer] in
                    DispatchQueue.main.async {
                        guard let self, let trainer, self.editGeneration == token else { return }
                        self.preparingEditor = false
                        guard let session = SpatialEditSession(ctx: ctx, map: trainer.map) else {
                            self.selectWorkspace(.scene)
                            self.errorMessage = "Couldn’t open this scene for editing."
                            return
                        }
                        self.editor = session
                        self.viewState.editor = session
                        self.updateEditorSelection()
                    }
                }
            }
        } else if editor != nil || preparingEditor {
            editGeneration = UUID()
            preparingEditor = false
            editor = nil
            viewState.editor = nil
            trainer?.resumeAfterEditing()
        }
        if choice == .play {
            guard mode == .free || mode == .splat else { return }
            let session = LivePlayground()
            playground = session
            viewState.playground = session
        } else if playground != nil {
            trainer?.playgroundPaused.set(false)
            if playground?.scanPaused == true, isMapping {
                ar?.setMapping(true, resetCaptureCounts: false)
                trainer?.mappingEnabled.set(true)
            }
            playground = nil
            viewState.playground = nil
        }
        clearSpatialFX()
        if choice == .edit || choice == .lighting || choice == .play { stopShowcase() }
        workspace = choice
        updateEditorSelection()
        updateHandControl()
    }

    private func updateEditorSelection() {
        viewState.editorShowsSelection = workspace == .edit
    }

    func togglePlayScan() {
        guard let playground, isMapping else { return }
        let pause = !playground.scanPaused
        playground.setScanPaused(pause)
        trainer?.playgroundPaused.set(pause)
        ar?.setMapping(!pause, resetCaptureCounts: false)
        trainer?.mappingEnabled.set(!pause)
    }

    func sceneToolTap(at point: CGPoint, size: CGSize) -> Bool {
        switch workspace {
        case .edit:
            if editor?.moveEnabled != true { editor?.requestPick(at: point, in: size) }
            return true
        case .lighting:
            if editor?.placeLight == true { editor?.requestPick(at: point, in: size); return true }
            return false
        case .play:
            if playground?.placed != true { playground?.requestDrop(at: point, in: size); return true }
            return false
        default:
            return false
        }
    }

    func moveSelected(dx: CGFloat, dy: CGFloat, size: CGSize) {
        guard let editor, mode == .free, size.width >= 1, size.height >= 1 else { return }
        let orbit = viewState.orbit
        editor.move(x: dx, y: dy, pose: orbit.pose, k: orbit.intrinsics(width: Int(size.width), height: Int(size.height)))
    }

    func lightMarker(size: CGSize) -> CGPoint? {
        guard workspace == .lighting, let point = editor?.lightPoint, editor?.lighting == .torch,
              size.width >= 1, size.height >= 1 else { return nil }
        let orbit = viewState.orbit
        let k = orbit.intrinsics(width: Int(size.width), height: Int(size.height))
        let p = orbit.cameraPoint(point)
        guard p.z > 0.05 else { return nil }
        return CGPoint(x: CGFloat(k.fx * p.x / p.z + k.cx + 0.5),
                       y: CGFloat(k.fy * p.y / p.z + k.cy + 0.5))
    }

    func handleReduceMotion(_ value: Bool) {
        viewState.reduceMotion = value
        if value {
            stopShowcase()
            clearSpatialFX()
        }
    }

    private var spatialCamera: CameraPose? {
        if mode == .free, !viewState.needsOrbitReset { return viewState.orbit.pose }
        guard let frame = ar?.session.currentFrame else { return nil }
        // v9: spatial effects act on the map, which lives in the drift-corrected (track-before-map) frame
        let drift = trainer?.driftForDisplay.get() ?? matrix_identity_float4x4
        return CameraPose(arkitTransform: drift * frame.camera.viewMatrix(for: .portrait).inverse)
    }

    private func clearSpatialFX() {
        vortexRequest = nil
        shockAudio.stop()
        viewState.spatialFX.reset()
        if spatialFXMode != .normal { spatialFXMode = .normal }
        if spatialAudioStatus != nil { spatialAudioStatus = nil }
    }

    func selectSpatialFX(_ choice: SpatialFXMode) {
        fxProbe?.cancel()
        applySpatialFX(choice, listen: true)
    }

    private func applySpatialFX(_ choice: SpatialFXMode, listen: Bool) {
        if choice == spatialFXMode && (choice != .shockwave || !listen || spatialAudioStatus == nil) { return }
        clearSpatialFX()
        guard choice != .normal, activeScene, mode == .splat || mode == .free, let camera = spatialCamera else { return }
        let axes = camera.camToWorld.rotation3x3.columns
        var forward = axes.2
        // Looking straight down still has a well-defined screen-up direction on the floor.
        if choice == .fold, hypot(forward.x, forward.z) < 0.05 {
            forward = forward.y < 0 ? -axes.1 : axes.1
        }
        viewState.spatialFX.select(choice, origin: camera.position, forward: forward, at: CACurrentMediaTime())
        spatialFXMode = choice
        if choice == .fold { foldCurvature = 0.45 }
        if choice == .shockwave, !listen { spatialAudioStatus = "Tap to send a wave." }
        if choice == .shockwave, listen {
            shockAudio.start(onPulse: { [weak self] amplitude in
                self?.emitSpatialWave(amplitude: amplitude, microphone: true)
            }, onStatus: { [weak self] status in
                guard let self, self.spatialFXMode == .shockwave else { return }
                self.spatialAudioStatus = status
            })
        }
    }

    func triggerSpatialWave() {
        emitSpatialWave(amplitude: 0.14, microphone: false)
    }

    private func emitSpatialWave(amplitude: Float, microphone: Bool) {
        guard spatialFXMode == .shockwave, activeScene, let camera = spatialCamera else { return }
        let origin = camera.position + 0.3 * camera.camToWorld.rotation3x3.columns.2
        viewState.spatialFX.emitWave(origin: origin, amplitude: amplitude, at: CACurrentMediaTime())
        if microphone { micWaves += 1 } else { manualWaves += 1 }
    }

    func beginSpatialVortex(at point: CGPoint, in size: CGSize) {
        guard spatialFXMode == .vortex, activeScene, size.width > 0, size.height > 0 else { return }
        let now = CACurrentMediaTime()
        if mode == .splat, let frame = ar?.session.currentFrame {
            let normalized = CGPoint(x: point.x / size.width, y: point.y / size.height)
            let uv = normalized.applying(frame.displayTransform(for: .portrait, viewportSize: size).inverted())
            let k = Intrinsics(arIntrinsics: frame.camera.intrinsics, resolution: frame.camera.imageResolution)
            let pixel = SIMD2(Float(uv.x) * Float(k.width) - 0.5, Float(uv.y) * Float(k.height) - 0.5)
            let drift = trainer?.driftForDisplay.get() ?? matrix_identity_float4x4    // v9: map frame
            let ray = SurfacePickRay(camera: CameraPose(arkitTransform: drift * frame.camera.transform),
                                     intrinsics: k, pixel: pixel, radiusPixels: 0)
            let hit = SurfaceMeasurement.hit(frame: frame, point: point, size: size)
                .map { h -> SIMD3<Float> in let w = drift * SIMD4(h.position, 1); return SIMD3(w.x, w.y, w.z) }
            viewState.spatialFX.beginVortex(center: hit ?? ray.origin + 1.2 * ray.direction,
                                            axis: ray.direction, at: now)
        } else if mode == .free, let ar {
            let k = viewState.orbit.intrinsics(width: max(1, Int(size.width.rounded())),
                                               height: max(1, Int(size.height.rounded())))
            let ray = SurfacePickRay(camera: viewState.orbit.pose, intrinsics: k,
                                     pixel: SIMD2(Float(point.x) - 0.5, Float(point.y) - 0.5), radiusPixels: 7)
            let token = UUID()
            vortexRequest = token
            ar.pickReviewSurface(ray) { [weak self] hit in
                guard let self, self.vortexRequest == token, self.spatialFXMode == .vortex else { return }
                self.viewState.spatialFX.beginVortex(center: hit ?? ray.origin + 1.2 * ray.direction,
                                                     axis: ray.direction, at: CACurrentMediaTime())
            }
        }
    }

    func endSpatialVortex() {
        vortexRequest = nil
        if spatialFXMode == .vortex { viewState.spatialFX.endVortex(at: CACurrentMediaTime()) }
    }

    func setFoldCurvature(_ value: Float) {
        guard spatialFXMode == .fold, value.isFinite else { return }
        foldCurvature = min(0.65, max(0, value))
        viewState.spatialFX.setCurvature(foldCurvature, at: CACurrentMediaTime())
    }

    func sendEcho(at point: CGPoint, in size: CGSize) {
        guard isMapping, mode == .splat, stats.gaussians > 0, let ar else { return }
        let token = UUID()
        echoToken = token
        ar.checkSurface(point: point, size: size) { [weak self] position, angles, confirmed in
            DispatchQueue.main.async {
                guard let self, self.echoToken == token, self.isMapping, self.mode == .splat else { return }
                if let position {
                    self.viewState.surfaceEcho = SurfaceEcho(center: position, startedAt: CACurrentMediaTime())
                    if confirmed { self.echoMessage = "Second angle captured." }
                    else if angles >= 2 { self.echoMessage = angles >= 3 ? "Seen from 3+ angles." : "Seen from 2 angles." }
                    else if angles == 1 { self.echoMessage = "One angle · Step sideways." }
                    else { self.echoMessage = "Aim here and move sideways." }
                } else {
                    self.viewState.surfaceEcho = nil
                    self.echoMessage = "No reliable depth here."
                }
                let message = self.echoMessage
                let hold = position != nil && angles < 2 ? 8.0 : 3.0
                DispatchQueue.main.asyncAfter(deadline: .now() + hold) { [weak self] in
                    guard let self, self.echoToken == token, self.echoMessage == message else { return }
                    self.clearEcho()
                }
            }
        }
    }

    private func clearEcho() {
        echoToken = nil
        viewState.surfaceEcho = nil
        if echoMessage != nil { echoMessage = nil }
    }

    /// Place a marker under the centre of the live view and remember that physical viewpoint.
    func markPlace() -> String? {
        guard isMapping, places.count < 8 else { return "This scan already has eight places." }
        guard let ar, let frame = ar.session.currentFrame, let size = metalView?.bounds.size,
              let place = SceneWaypoint.measure(frame: frame, size: size, number: places.count + 1) else {
            return "Aim the centre at a nearby solid surface and try again."
        }
        ar.session.add(anchor: place.anchor)
        places.append(place)
        selectedPlace = place.id
        return nil
    }

    func select(_ place: SceneWaypoint) {
        selectedPlace = place.id
        guard !isMapping, stats.gaussians > 0 else { return }
        stopShowcase()
        let animate = mode.isFree && !viewState.needsOrbitReset && !viewState.reduceMotion
        mode = .free
        viewState.needsOrbitReset = false
        viewState.phoneTracking.reset()
        if animate {
            viewState.flight = OrbitFlight(from: viewState.orbit, to: place.viewpoint, start: CACurrentMediaTime(), duration: 0.75)
        } else {
            viewState.orbit = place.viewpoint
        }
    }

    func hidePlaceGuide() { selectedPlace = nil }

    /// Return the selected landmark in the same calibrated portrait view as the Metal output.
    func guidanceProjection(size: CGSize) -> (name: String, uv: CGPoint, behind: Bool, distance: Float)? {
        guard let place = places.first(where: { $0.id == selectedPlace }), size.height > 0, size.width > 0 else { return nil }
        let camera: CameraPose
        let k: Intrinsics
        if mode.isFree {
            camera = viewState.orbit.pose
            k = viewState.orbit.intrinsics(width: Int(size.width.rounded()), height: Int(size.height.rounded()))
        } else {
            guard let frame = ar?.session.currentFrame else { return nil }
            camera = CameraPose(arkitTransform: frame.camera.viewMatrix(for: .portrait).inverse)
            let projection = frame.camera.projectionMatrix(for: .portrait, viewportSize: size, zNear: 0.01, zFar: 100)
            let w = Int(size.width.rounded()), h = Int(size.height.rounded())
            k = Intrinsics(fx: projection.columns.0.x * Float(w) / 2, fy: projection.columns.1.y * Float(h) / 2,
                           cx: (1 - projection.columns.2.x) * Float(w) / 2 - 0.5,
                           cy: (1 + projection.columns.2.y) * Float(h) / 2 - 0.5, width: w, height: h)
        }
        let p = camera.worldToCam * SIMD4(place.position, 1)
        let denom = max(abs(p.z), 0.001)
        let x = (k.fx * p.x / denom + k.cx + 0.5) / Float(k.width)
        let y = (k.fy * p.y / denom + k.cy + 0.5) / Float(k.height)
        return (place.name, CGPoint(x: CGFloat(x), y: CGFloat(y)), p.z <= 0.01, simd_distance(place.position, camera.position))
    }

    private var canUseHands: Bool {
        handControl && activeScene && !isMapping && mode == .free && (workspace == .scene || workspace == .effects)
    }

    private func updateHandControl() { hands.setEnabled(canUseHands) }

    func resetOrbit() {
        stopShowcase()
        viewState.phoneTracking.reset()
        viewState.needsOrbitReset = true
    }

    // MARK: stats

    private func refreshStats() {
        guard let trainer = trainer else { return }
        if canUseHands, let frame = ar?.session.currentFrame {
            hands.submit(frame.capturedImage, timestamp: frame.timestamp)
        }
        if !places.isEmpty, let anchors = ar?.session.currentFrame?.anchors {
            for anchor in anchors {
                if let i = places.firstIndex(where: { $0.id == anchor.identifier }),
                   !simd_equal(places[i].transform, anchor.transform) {
                    places[i].transform = anchor.transform
                }
            }
        }
        let t = trainer.stats()
        var s = EngineStats()
        s.tracking = ar?.trackingText.get() ?? "—"
        s.gaussians = t.gaussians
        s.capacity = trainer.map.capacity
        s.keyframes = t.keyframes
        s.iterations = t.iterations
        s.itersPerSecond = (isMapping || t.refining) ? t.itersPerSecond : 0
        s.gpuMsPerIter = t.gpuMsPerIter
        s.wallMsPerIter = t.wallMsPerIter
        s.activeTiles = t.activeTiles
        s.psnr = t.psnr
        s.psnrCovered = t.psnrCovered
        s.depthL1 = t.depthL1
        s.depthCovered = t.depthCovered
        s.coverage = t.coverage
        s.selfTest = t.selfTest
        s.selfTestPassed = t.selfTestPassed
        s.benchmark = t.benchmark
        s.lastProfile = t.profile
        s.refining = t.refining
        s.visible = renderer?.visible.get() ?? 0
        s.instances = t.instances
        s.instanceCapacity = t.instanceCapacity
        s.lastAdded = t.lastDensifyAdded
        s.lidarValid = t.lidarValid
        s.corrections = t.corrections
        s.carved = t.carved
        s.verifyRejected = t.verifyRejected
        s.verifyFlushes = t.verifyFlushes
        s.tsdfCarved = t.tsdfCarved
        s.tsdfBlocks = t.tsdfBlocks
        s.tsdfMaxBlocks = t.tsdfMaxBlocks
        s.tsdfOverflow = t.tsdfOverflow
        s.keyframeGpuMs = t.keyframeGpuMs
        s.tbmTried = t.tbmTried
        s.tbmAccepted = t.tbmAccepted
        s.tbmLastMs = t.tbmLastMs
        s.tbmMeanMs = t.tbmMeanMs
        s.tbmMoveMm = t.tbmMoveMm
        s.loopTried = t.loopTried
        s.loopAccepted = t.loopAccepted
        s.loopLastMs = t.loopLastMs
        s.loopLastMm = t.loopLastMm
        s.loopLastDeg = t.loopLastDeg
        s.tsdfCarveMs = t.tsdfCarveMs
        s.psnrHR = t.psnrHR
        s.detailSeeds = t.detailSeeds
        s.detailRejected = t.detailRejected
        s.detailDeferred = t.detailDeferred
        s.hrCrops = t.hrCrops
        s.hrKeyframes = t.hrKeyframes
        s.poseRefined = t.poseRefined
        s.poseCorrMm = t.poseCorrMm
        s.poseCorrDeg = t.poseCorrDeg
        s.blurSkipped = ar?.blurSkipped.get() ?? 0
        s.thermal = t.thermal
        s.fps = renderer?.fps.get() ?? 0
        s.displayGpuMs = renderer?.gpuMs.get() ?? 0
        s.liveEWA = renderer?.liveEWA.get() ?? false
        if let sort = renderer?.sortStats.get() {
            s.displayReuseFraction = sort.reuseFraction
            s.displayVisibleChunks = sort.visibleChunks
            s.displayChunks = sort.chunks
        }
        s.playing = playground != nil
        s.carPlaced = playground?.placed ?? false
        s.carGrounded = playground?.isGrounded ?? false
        s.carProbeSamples = playground?.probeSamples ?? 0
        s.memoryMB = (ctx?.device.currentAllocatedSize ?? 0) / 1_048_576
        if isMapping, let liveMetrics, let ar {
            s.fxMode = spatialFXMode.rawValue
            s.micWaves = micWaves
            s.manualWaves = manualWaves
            liveMetrics.sample(s, trainer: t, capture: ar.captureCounts.get(), pure: mode == .splat,
                               presented: renderer?.presentedFrames.get() ?? 0,
                               scale: renderer?.internalScale.get() ?? 0, targetFPS: metalView?.preferredFramesPerSecond ?? 0,
                                cadence: renderer?.presentationCadence.snapshot, quality: renderer?.renderQuality?.snapshot)
        }
        stats = s
        if isMapping, mode == .splat, s.gaussians > 0, let probe = fxProbe, let view = metalView {
            switch probe.next(at: CACurrentMediaTime()) {
            case .select(let choice): applySpatialFX(choice, listen: false)
            case .pulse: triggerSpatialWave()
            case .hold:
                let size = view.bounds.size
                beginSpatialVortex(at: CGPoint(x: size.width * 0.5, y: size.height * 0.48), in: size)
            case .release: endSpatialVortex()
            case nil: break
            }
        }
        if probeEcho, !measuredEcho, isMapping, mode == .splat, t.keyframes >= 2,
           let size = metalView?.bounds.size, size.width > 0 {
            measuredEcho = true
            sendEcho(at: CGPoint(x: size.width / 2, y: size.height / 2), in: size)
        }
    }
}
