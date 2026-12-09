import AVFoundation
import MetalKit
import SwiftUI
import UIKit

private let fieldLime = Color(red: 193 / 255, green: 1, blue: 98 / 255)
private let fieldInk = Color(red: 0.055, green: 0.061, blue: 0.057)

struct ContentView: View {
    @StateObject private var engine = SLAMEngine()
    @StateObject private var recorder = DemoRecorder()
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.openURL) private var openURL

    @State private var hasStartedMeasurement = false
    @State private var showSettings = false
    @State private var confirmReset = false
    @State private var controlsVisible = true
    @State private var accessibleVortexHeld = false
    @State private var reviewing = false
    @State private var pendingReview = false
    @State private var resetting = false
    @State private var scanStart = Date()
    @State private var notice: String?
    @State private var cameraFault: String?
    @State private var cameraPermission = AVCaptureDevice.authorizationStatus(for: .video)

    private var permissionBlocked: Bool {
        cameraPermission == .denied || cameraPermission == .restricted
    }

    private var unavailable: String? {
        if !ARSessionController.isSupported { return "A LiDAR-equipped iPhone or iPad is required." }
        if permissionBlocked { return "Allow camera access to scan a scene." }
        return cameraFault
    }

    private var hasMap: Bool { engine.stats.gaussians > 0 }
    private var canReview: Bool { reviewing && hasMap }
    private var drivingView: Bool { engine.playground?.driverViewEnabled == true }
    private var cameraVisible: Bool { engine.mode == .camera }
    private var canUseSpatialFX: Bool {
        hasMap && ((engine.isMapping && engine.mode == .splat) || (canReview && engine.mode == .free))
    }
    private var interactiveSpatialMode: SpatialFXMode? {
        guard (engine.workspace == .scene || engine.workspace == .effects) && canUseSpatialFX && scenePhase == .active && !showSettings && !confirmReset && notice == nil else { return nil }
        if controlsVisible || engine.spatialFXMode == .shockwave || engine.spatialFXMode == .vortex {
            return engine.spatialFXMode
        }
        return nil
    }
    private var canEcho: Bool { interactiveSpatialMode == .normal && engine.isMapping && engine.mode == .splat }
    private var echoPromptVisible: Bool {
        canEcho && engine.stats.tracking == "正常" && unavailable == nil
    }
    private var scanEnabled: Bool {
        !pendingReview && !resetting && (engine.isMapping || (unavailable == nil && engine.stats.tracking == "正常"))
    }

    var body: some View {
        ZStack {
            fieldInk.ignoresSafeArea()
            MetalARView(engine: engine).ignoresSafeArea()
            if controlsVisible {
                if !canReview && unavailable == nil && engine.mode != .splat {
                    ViewfinderMarks().allowsHitTesting(false).accessibilityHidden(true)
                        .padding(.horizontal, 24).padding(.top, 100).padding(.bottom, 190)
                }
            }

            GeometryReader { viewport in
                SceneTouchSurface(engine: engine, spatialMode: interactiveSpatialMode, controlsVisible: controlsVisible) {
                    setControls(!controlsVisible)
                }
                    .accessibilityElement(children: .ignore)
                    .accessibilityAddTraits(.isButton)
                    .accessibilityLabel(viewfinderLabel)
                    .accessibilityHint(viewfinderHint)
                    .accessibilityAction { activateViewfinder(in: viewport.size) }
                    .accessibilityAction(named: Text(controlsVisible ? "Hide controls" : "Show controls")) {
                        setControls(!controlsVisible)
                    }
            }
            .ignoresSafeArea()
            if engine.selectedPlace != nil && controlsVisible && engine.playground?.driverViewEnabled != true && !(canEcho && engine.echoMessage != nil) {
                PlaceGuide(engine: engine, tint: fieldLime)
            }

            // v8.6 jungle rift hint
            TimelineView(.periodic(from: .now, by: 0.25)) { _ in
                if let hint = engine.riftHint {
                    VStack {
                        Text(hint)
                            .font(.footnote.weight(.medium))
                            .foregroundStyle(.white.opacity(0.92))
                            .padding(.horizontal, 14).padding(.vertical, 8)
                            .background(.ultraThinMaterial, in: Capsule())
                            .padding(.top, 64)
                        Spacer()
                    }
                }
            }
            .allowsHitTesting(false)

            if engine.workspace == .lighting {
                GeometryReader { geometry in
                    TimelineView(.animation(minimumInterval: 1.0 / 24)) { _ in
                        if let p = engine.lightMarker(size: geometry.size) {
                            Circle().fill(.white).frame(width: 9, height: 9)
                                .shadow(color: .yellow, radius: 9).position(p)
                        }
                    }
                }
                .ignoresSafeArea().allowsHitTesting(false)
            }

            if controlsVisible {
                VStack(spacing: 0) {
                    header
                    Spacer(minLength: 8)
                    controlPanel
                }
                .padding(.horizontal, 22)
                .padding(.top, 8)
                .padding(.bottom, 14)
                .shadow(color: .black.opacity(0.72), radius: 4)
                .transition(.opacity)
            }
        }
        .foregroundStyle(.white)
        .preferredColorScheme(.dark)
        .tint(fieldLime)
        .statusBarHidden(true)
        .persistentSystemOverlays(controlsVisible ? .automatic : .hidden)
        .sheet(isPresented: $showSettings) {
            SettingsView(engine: engine).preferredColorScheme(.dark).tint(fieldLime)
        }
        .sheet(item: $engine.exportItem) { ActivityView(items: [$0.url]) }
        .confirmationDialog("Clear this scene?", isPresented: $confirmReset, titleVisibility: .visible) {
            Button("Clear scene", role: .destructive) {
                pendingReview = false
                reviewing = false
                resetting = hasMap
                engine.reset()
            }
            Button("Keep scene", role: .cancel) {}
        } message: {
            Text("This will discard the current 3D scan. Export the model first to keep it.")
        }
        .alert("Afterfield", isPresented: Binding(get: { notice != nil }, set: { if !$0 { notice = nil } })) {
            Button("OK") { notice = nil }
        } message: {
            Text(notice ?? "")
        }
        .onChange(of: reduceMotion, initial: true) { _, value in
            releaseAccessibleVortex()
            engine.handleReduceMotion(value)
        }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active { releaseAccessibleVortex() }
            let interrupted = phase == .background && engine.isMapping
            engine.handleScenePhase(phase)
            if interrupted {
                reviewing = hasMap
                if hasMap { engine.mode = .free }
            }
            if phase == .active { cameraPermission = AVCaptureDevice.authorizationStatus(for: .video) }
        }
        .onChange(of: scanEnabled, initial: true) { _, ready in
            if ready, !engine.isMapping, !hasMap, !hasStartedMeasurement,
               ProcessInfo.processInfo.arguments.contains("-measure-live-scan") {
                hasStartedMeasurement = true
                captureAction()
            }
        }
        .onChange(of: engine.stats.tracking) { _, _ in
            cameraPermission = AVCaptureDevice.authorizationStatus(for: .video)
        }
        .onChange(of: engine.echoMessage) { _, message in
            if canEcho, let message, UIAccessibility.isVoiceOverRunning {
                UIAccessibility.post(notification: .announcement, argument: message)
            }
        }
        .onChange(of: interactiveSpatialMode) { _, mode in
            if mode != .vortex { releaseAccessibleVortex() }
        }
        .onDisappear { releaseAccessibleVortex() }
        .onChange(of: hasMap) { _, available in
            if !available { resetting = false }
            if available && pendingReview { revealScene() }
        }
        .task(id: pendingReview) {
            guard pendingReview else { return }
            try? await Task.sleep(for: .seconds(2))
            guard !Task.isCancelled, pendingReview else { return }
            if hasMap {
                revealScene()
            } else {
                pendingReview = false
                notice = "No scene was captured. Move slowly around a textured subject and scan again."
            }
        }
        .onChange(of: engine.errorMessage, initial: true) { _, error in
            guard let error else { return }
            if !ARSessionController.isSupported || error.contains("LiDAR") || error.contains("Metal") || error.contains("渲染管线") {
                cameraFault = "The 3D renderer is unavailable on this device."
            } else {
                notice = error == "导出失败" ? "The 3D model could not be exported." : error
            }
            engine.errorMessage = nil
        }
        .onChange(of: recorder.errorMessage) { _, message in
            guard let message else { return }
            controlsVisible = true
            notice = message
            recorder.errorMessage = nil
        }
    }

    private var header: some View {
        HStack(spacing: 8) {
            HStack(spacing: 9) {
                FieldMark().fill(fieldLime).frame(width: 31, height: 20)
                Text("AFTERFIELD")
                    .font(.system(size: 16, weight: .heavy)).tracking(1.6)
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Afterfield")
            Spacer()
            Button {
                switch recorder.phase {
                case .idle: recorder.start()
                case .recording: recorder.stop()
                case .starting, .finishing: break
                }
            } label: {
                Group {
                    switch recorder.phase {
                    case .idle: Image(systemName: "record.circle")
                    case .recording: Image(systemName: "stop.circle.fill").foregroundStyle(fieldLime)
                    case .starting, .finishing: ProgressView().tint(fieldLime)
                    }
                }
                .frame(width: 44, height: 44)
                .background(.black.opacity(0.38), in: Circle())
            }
            .accessibilityLabel(recorder.phase == .recording ? "Stop screen recording" : "Record screen")
            .disabled(recorder.phase == .starting || recorder.phase == .finishing)
            Menu {
                if engine.isMapping {
                    Button {
                        if let message = engine.markPlace() { notice = message }
                    } label: { Label("Mark center as place", systemImage: "mappin.and.ellipse") }
                        .disabled(engine.places.count >= 8)
                }
                if !engine.places.isEmpty {
                    Menu {
                        ForEach(engine.places) { place in
                            Button { engine.select(place) } label: {
                                Label(place.name, systemImage: engine.selectedPlace == place.id ? "mappin.circle.fill" : "mappin.circle")
                            }
                        }
                        if engine.selectedPlace != nil { Button("Hide guide") { engine.hidePlaceGuide() } }
                    } label: { Label("Places", systemImage: "point.topleft.down.to.point.bottomright.curvepath") }
                }
                if canReview {
                    Button { engine.mode = engine.mode.isFree ? .camera : .free } label: {
                        Label(engine.mode.isFree ? "Compare live camera" : "Show 3D scene", systemImage: "camera")
                    }
                    Toggle(isOn: $engine.particles) { Label("Surface lights", systemImage: "sparkles") }
                    Toggle(isOn: $engine.handControl) { Label("Palm controls orbit", systemImage: "hand.raised") }
                }
                Button { showSettings = true } label: { Label("Scan settings", systemImage: "slider.horizontal.3") }
                if let movie = recorder.lastMovieURL {
                    ShareLink(item: movie) { Label("Share recording", systemImage: "film") }
                }
                if hasMap {
                    Button { engine.exportPLY() } label: { Label(engine.editor == nil ? "Export 3D model" : "Export original 3D model", systemImage: "square.and.arrow.up") }
                        .disabled(engine.isExporting || engine.isMapping)
                    if engine.mode.isFree {
                        Button { engine.resetOrbit() } label: { Label("Recenter view", systemImage: "scope") }
                        Button { engine.levelView() } label: { Label("Level horizon", systemImage: "level") }
                    }
                    Button(role: .destructive) { confirmReset = true } label: { Label("Clear scene", systemImage: "trash") }
                }
            } label: {
                Image(systemName: "ellipsis").font(.system(size: 19, weight: .bold))
                    .frame(width: 44, height: 44)
                    .background(.black.opacity(0.38), in: Circle())
            }
            .accessibilityLabel("More options")
        }
        .buttonStyle(.plain)
    }

    private var controlPanel: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 7) {
                Circle().fill(unavailable == nil || canReview ? fieldLime : .white.opacity(0.5))
                    .frame(width: 6, height: 6)
                Text(drivingView ? "COCKPIT" : (engine.mode.isFree ? (engine.walking ? "WALK" : "GAUSSIAN VIEW") : (engine.isMapping ? (engine.mode == .splat ? "LIVE GAUSSIANS" : "CAMERA REFERENCE") : "CAMERA")))
                Spacer()
                if engine.isMapping {
                    TimelineView(.periodic(from: scanStart, by: 1)) { timeline in
                        let seconds = max(0, Int(timeline.date.timeIntervalSince(scanStart)))
                        Text(String(format: "%02d:%02d", seconds / 60, seconds % 60))
                    }
                    .accessibilityLabel("Elapsed scan time")
                } else if canReview {
                    Text("\(engine.stats.gaussians.formatted()) SPLATS")
                }
            }
            .font(.system(size: 10, weight: .semibold, design: .monospaced))
            .tracking(1.35).monospacedDigit()

            if !engine.isMapping && !drivingView {
                Text(headline)
                    .font(.system(size: 38, weight: .semibold, design: .default))
                    .tracking(-1.6)
                    .lineLimit(2).minimumScaleFactor(0.72)
                    .accessibilityAddTraits(.isHeader)
            }
            if echoPromptVisible {
                HStack(spacing: 9) {
                    Image(systemName: "dot.radiowaves.left.and.right").foregroundStyle(fieldLime)
                        .accessibilityHidden(true)
                    Text(engine.echoMessage ?? "Tap a surface to check its coverage.")
                        .fixedSize(horizontal: false, vertical: true)
                }
                .font(.subheadline.weight(.medium))
            } else if engine.workspace != .play {
                Text(spatialGuidance ?? guidance)
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.82))
                    .fixedSize(horizontal: false, vertical: true)
            }

            if canUseSpatialFX {
                workspaceControls
                if engine.workspace == .effects {
                    SpatialFXControls(mode: engine.spatialFXMode, select: engine.selectSpatialFX,
                                      curvature: engine.foldCurvature, setCurvature: engine.setFoldCurvature,
                                      tint: fieldLime, ink: fieldInk)
                } else if let editor = engine.editor {
                    SpatialEditorControls(editor: editor, lighting: engine.workspace == .lighting)
                } else if let playground = engine.playground {
                    PlaygroundControls(session: playground, mapping: engine.isMapping, toggleMapping: engine.togglePlayScan)
                } else if engine.preparingEditor {
                    ProgressView("Freezing map for editing…").font(.footnote)
                }
            }

            HStack(spacing: 9) {
                if canReview && drivingView {
                    Spacer(minLength: 0)
                } else if canReview {
                    Button {
                        if engine.isShowcasePlaying { engine.stopShowcase() } else { engine.startShowcase() }
                    } label: {
                        majorLabel(engine.isShowcasePlaying ? "Pause orbit" : "Play orbit",
                                   icon: engine.isShowcasePlaying ? "pause.fill" : "play.fill")
                    }
                    Button {
                        if engine.mode.isFree { engine.toggleWalk() } else { engine.mode = .free }
                    } label: {
                        minorLabel(engine.mode.isFree ? (engine.walking ? "Orbit" : "Walk") : "3D view",
                                   icon: engine.mode.isFree ? (engine.walking ? "rotate.3d" : "figure.walk") : "cube")
                    }
                } else if permissionBlocked {
                    Button {
                        if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                    } label: { majorLabel("Camera settings", icon: "camera") }
                } else {
                    Button(action: captureAction) {
                        majorLabel(engine.isMapping ? "Finish scan" : (pendingReview ? "Finishing…" : "Start scan"),
                                   icon: engine.isMapping ? "stop.fill" : "circle.fill")
                    }
                    .disabled(!scanEnabled)
                    .opacity(scanEnabled ? 1 : 0.55)
                    if engine.isMapping {
                        Button { engine.mode = engine.mode == .scan ? .splat : .scan } label: {
                            minorLabel(engine.mode == .scan ? "Map" : "Camera", icon: engine.mode == .scan ? "cube" : "camera")
                        }
                        .accessibilityLabel(engine.mode == .scan ? "Show live Gaussian map" : "Show camera reference")
                    }
                }
                Spacer(minLength: 0)
                Button { setControls(false) } label: {
                    Image(systemName: "viewfinder")
                        .font(.system(size: 18, weight: .semibold))
                        .frame(width: 46, height: 46)
                        .background(.black.opacity(0.36), in: Circle())
                        .overlay(Circle().strokeBorder(.white.opacity(0.24)))
                }
                .accessibilityLabel("Hide controls")
                .accessibilityHint(engine.spatialFXMode == .shockwave ? "Double-tap the scene to show controls again." :
                                    "Tap the viewfinder to show controls again.")
            }
            .padding(.top, 4)
        }
        .buttonStyle(.plain)
    }

    private var workspaceControls: some View {
        HStack(spacing: 12) {
            workspaceButton(.effects, "Effects", "sparkles")
            if canReview {
                workspaceButton(.edit, "Edit", "scope")
                workspaceButton(.lighting, "Light", "lightbulb")
            }
            workspaceButton(.play, "Play", "gamecontroller")
        }
        .font(.caption.weight(.semibold))
        .padding(4)
        .background(.black.opacity(0.56), in: Capsule())
    }

    private func workspaceButton(_ panel: SceneWorkspace, _ title: String, _ icon: String) -> some View {
        let selected = engine.workspace == panel
        return Button {
            engine.selectWorkspace(selected ? .scene : panel)
        } label: {
            Label(title, systemImage: icon)
                .padding(.horizontal, 9)
                .frame(minHeight: 36)
                .foregroundStyle(selected ? fieldInk : .white)
                .background(selected ? fieldLime : .clear, in: Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private var spatialGuidance: String? {
        guard !engine.isMapping || (engine.stats.tracking == "正常" && unavailable == nil) else { return nil }
        switch interactiveSpatialMode {
        case .shockwave:
            return engine.spatialAudioStatus ?? "Tap the scene or clap to send a wave."
        case .vortex:
            return "Press and hold a surface. Lift your finger to release it."
        default:
            return nil
        }
    }

    private var viewfinderLabel: String {
        if canEcho { return "Check surface coverage" }
        switch interactiveSpatialMode {
        case .shockwave: return "Send a shockwave"
        case .vortex: return accessibleVortexHeld ? "Release vortex" : "Hold a vortex"
        default: return engine.mode.isFree || engine.mode == .splat ? "3D viewfinder" : "Camera viewfinder"
        }
    }

    private var viewfinderHint: String {
        if canEcho { return "Aim at a surface, then double-tap to check the center." }
        switch interactiveSpatialMode {
        case .shockwave: return "Double-tap to send a wave through the scene."
        case .vortex: return accessibleVortexHeld ? "Double-tap to release the scene." :
                "Double-tap to hold a vortex at the center. Double-tap again to release."
        default: return controlsVisible ? "Double-tap to hide controls." : "Double-tap to show controls."
        }
    }

    private func activateViewfinder(in size: CGSize) {
        let center = CGPoint(x: size.width / 2, y: size.height / 2)
        if canEcho { engine.sendEcho(at: center, in: size); return }
        if engine.sceneToolTap(at: center, size: size) { return }
        switch interactiveSpatialMode {
        case .shockwave: engine.triggerSpatialWave()
        case .vortex:
            if accessibleVortexHeld { releaseAccessibleVortex() } else {
                engine.beginSpatialVortex(at: center, in: size)
                accessibleVortexHeld = true
            }
        default: setControls(!controlsVisible)
        }
    }

    private func releaseAccessibleVortex() {
        if accessibleVortexHeld {
            accessibleVortexHeld = false
            engine.endSpatialVortex()
        }
    }

    private var headline: String {
        if canReview { return engine.walking && engine.mode.isFree ? "Walk the scene." : "Scene captured." }
        if unavailable != nil { return "Camera unavailable." }
        if pendingReview { return "Finishing scan." }
        return "Frame your scene."
    }

    private var guidance: String {
        if canReview {
            if cameraVisible { return "Compare the live camera with your 3D scene." }
            if engine.handControl { return "Show an open palm to play or pause. Lower it before repeating." }
            return engine.walking ? "Turn your phone to look. Pinch to move. Twist two fingers to level." :
                "Drag to orbit. Use two fingers to move, zoom or twist."
        }
        if let unavailable { return unavailable }
        if pendingReview { return "Preparing the Gaussian view." }
        switch engine.stats.tracking {
        case "正常":
            if !engine.isMapping { return "Choose a still subject and move around it slowly." }
            if engine.mode == .scan { return "Move around the subject to see it from another angle." }
            if !hasMap { return "Aim at a textured surface within a few steps and hold still briefly." }
            return "Move slowly around gaps to capture their surfaces."
        case "移动过快": return "Slow down to recover tracking."
        case "特征不足": return "Aim at a well-lit surface with visible detail."
        case "重定位", "恢复中": return "Return to an area you have already scanned."
        case "会话中断": return "The camera session was interrupted."
        case "不可用": return "Waiting for camera tracking."
        case let value where value.hasPrefix("AR 错误"): return String(value.dropFirst("AR 错误: ".count))
        default: return "Starting camera tracking…"
        }
    }

    private func majorLabel(_ title: String, icon: String) -> some View {
        HStack(spacing: 9) {
            Image(systemName: icon).font(.system(size: 12, weight: .bold))
            Text(title).font(.system(.subheadline, design: .default, weight: .semibold))
        }
        .lineLimit(1).minimumScaleFactor(0.8)
        .padding(.horizontal, engine.isMapping ? 13 : 21).frame(minHeight: 46)
        .foregroundStyle(fieldInk).background(fieldLime, in: Capsule())
    }

    private func minorLabel(_ title: String, icon: String) -> some View {
        Label(title, systemImage: icon)
            .font(.system(.subheadline, design: .default, weight: .semibold))
            .lineLimit(1).minimumScaleFactor(0.8).padding(.horizontal, engine.isMapping ? 10 : 13).frame(minHeight: 46)
            .background(.black.opacity(0.4), in: Capsule())
            .overlay(Capsule().strokeBorder(.white.opacity(0.25)))
    }

    private func captureAction() {
        if engine.isMapping {
            engine.toggleMapping()
            if hasMap { revealScene() } else { pendingReview = true }
        } else {
            guard scanEnabled else { return }
            reviewing = false
            engine.mode = .splat
            scanStart = .now
            engine.toggleMapping()
        }
    }

    private func revealScene() {
        pendingReview = false
        reviewing = true
        engine.mode = .free
    }

    private func setControls(_ visible: Bool) {
        withAnimation(reduceMotion ? nil : .easeOut(duration: 0.18)) { controlsVisible = visible }
    }


}

private struct FieldMark: Shape {
    func path(in rect: CGRect) -> Path {
        var mark = Path()
        for i in 0..<3 {
            let x = CGFloat(i) * rect.width * 0.27
            mark.move(to: CGPoint(x: x, y: rect.maxY))
            mark.addLine(to: CGPoint(x: x + rect.width * 0.24, y: rect.minY))
            mark.addLine(to: CGPoint(x: x + rect.width * 0.46, y: rect.minY))
            mark.addLine(to: CGPoint(x: x + rect.width * 0.22, y: rect.maxY))
            mark.closeSubpath()
        }
        return mark
    }
}

private struct ViewfinderMarks: View {
    var body: some View {
        GeometryReader { geometry in
            let w = geometry.size.width, h = geometry.size.height
            let length: CGFloat = 13
            Path { path in
                for x in [CGFloat(0), w] {
                    for y in [CGFloat(0), h] {
                        path.move(to: CGPoint(x: x, y: y + (y == 0 ? length : -length)))
                        path.addLine(to: CGPoint(x: x, y: y))
                        path.addLine(to: CGPoint(x: x + (x == 0 ? length : -length), y: y))
                    }
                }
            }
            .stroke(.white.opacity(0.55), style: StrokeStyle(lineWidth: 1.1))
        }
    }
}

struct MetalARView: UIViewRepresentable {
    let engine: SLAMEngine

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: nil)
        view.clearColor = MTLClearColorMake(0.055, 0.061, 0.057, 1)
        view.isAccessibilityElement = false
        engine.attach(view: view)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {}
}

struct ActivityView: UIViewControllerRepresentable {
    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
