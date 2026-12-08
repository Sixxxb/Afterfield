import SwiftUI

struct SpatialEditorControls: View {
    @ObservedObject var editor: SpatialEditSession
    let lighting: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if lighting {
                Picker("Lighting", selection: $editor.lighting) {
                    ForEach(SceneLighting.allCases) { preset in
                        Text(preset.title).tag(preset)
                    }
                }
                .pickerStyle(.segmented)
                if editor.lighting != .original {
                    HStack {
                        Label("Ambient", systemImage: "sun.min")
                        Slider(value: $editor.ambient, in: 0.05...1)
                            .accessibilityLabel("Ambient light")
                    }
                }
                if editor.lighting == .torch {
                    HStack {
                        Button(editor.placeLight ? "Tap a surface…" : "Place light", systemImage: "lightbulb.max") {
                            editor.placeLight.toggle()
                        }
                        .disabled(editor.isBusy)
                        if editor.lightPoint != nil {
                            Spacer()
                            Button("On camera", systemImage: "flashlight.on.fill") { editor.useCameraLight() }
                        }
                    }
                }
            } else {
                HStack(spacing: 0) {
                    tool("Pick", icon: "scope", active: !editor.moveEnabled) { editor.moveEnabled = false }
                    tool("Move", icon: "move.3d", active: editor.moveEnabled) { editor.moveEnabled = true }
                        .disabled(editor.selected == 0)
                    tool("Copy", icon: "plus.square.on.square") { editor.clone() }
                        .disabled(editor.selected == 0)
                    tool("Erase", icon: "eraser") { editor.erase() }
                        .disabled(editor.selected == 0)
                    tool("Undo", icon: "arrow.uturn.backward") { editor.undo() }
                        .disabled(!editor.canUndo)
                }
                .disabled(editor.isBusy)
                HStack {
                    Menu {
                        Button("Small · 10 cm") { editor.brushRadius = 0.10 }
                        Button("Medium · 18 cm") { editor.brushRadius = 0.18 }
                        Button("Large · 28 cm") { editor.brushRadius = 0.28 }
                    } label: {
                        Label("Brush \(Int((editor.brushRadius * 100).rounded())) cm", systemImage: "circle.dashed")
                    }
                    Spacer()
                    if editor.selected != 0 {
                        Button("Deselect", systemImage: "xmark.circle") { editor.clearSelection() }
                            .disabled(editor.isBusy)
                    }
                }
            }
            if let status = editor.status, !lighting || editor.lighting == .torch {
                Text(status).foregroundStyle(.secondary)
            } else if !lighting {
                Text(editor.moveEnabled ? "Drag to move. Twist two fingers to rotate." : "Tap an object to select it.")
                    .foregroundStyle(.secondary)
            }
        }
        .font(.footnote.weight(.medium))
        .padding(10)
        .background(.black.opacity(0.58), in: RoundedRectangle(cornerRadius: 16))
    }

    private func tool(_ name: String, icon: String, active: Bool = false, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Image(systemName: icon).font(.system(size: 16, weight: .semibold))
                Text(name).font(.caption2)
            }
            .frame(maxWidth: .infinity, minHeight: 44)
            .background(active ? .white.opacity(0.16) : .clear, in: RoundedRectangle(cornerRadius: 8))
        }
        .buttonStyle(.borderless)
        .accessibilityAddTraits(active ? .isSelected : [])
    }
}

struct PlaygroundControls: View {
    @ObservedObject var session: LivePlayground
    let mapping: Bool
    let toggleMapping: () -> Void
    @Environment(\.scenePhase) private var scenePhase
    @GestureState private var touchingStick = false
    @State private var driveDirection = SIMD2<Float>.zero
    @State private var nudgeTask: Task<Void, Never>?
    @State private var showsSize = false

    private let stickSize: CGFloat = 88
    private let stickTravel: CGFloat = 29

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if session.placed {
                ViewThatFits(in: .horizontal) {
                    toolbar(compact: false)
                    toolbar(compact: true)
                }
                if showsSize {
                    HStack(spacing: 12) {
                        Text("Car size").font(.footnote)
                        Slider(value: Binding(get: { session.vehicleScale }, set: { session.setVehicleScale($0) }),
                               in: 0.6...2, step: 0.1)
                            .accessibilityLabel("Car size")
                            .accessibilityValue(scaleLabel)
                    }
                    .frame(minHeight: 44)
                }
                HStack(spacing: 12) {
                    driveStick
                    VStack(alignment: .leading, spacing: 3) {
                        Text(session.driverViewEnabled ? "Up to drive" : "Drag to drive")
                            .font(.subheadline.weight(.semibold))
                        Text(session.driverViewEnabled ? "Pull back to reverse." : "Release to brake.")
                            .font(.caption).foregroundStyle(.white.opacity(0.76))
                    }
                    .accessibilityHidden(true)
                    Spacer(minLength: 0)
                    Button { session.boost() } label: {
                        Label("Boost", systemImage: "bolt.fill")
                            .font(.footnote.weight(.bold))
                            .padding(.horizontal, 13)
                            .frame(minHeight: 44)
                            .foregroundStyle(.black)
                            .background(.tint, in: Capsule())
                    }
                    .accessibilityLabel("Jump and boost")
                }
            } else {
                if mapping { scanButton.font(.footnote.weight(.semibold)).foregroundStyle(.tint) }
                Text(session.message ?? "Tap a scanned surface to drop the car.")
                    .font(.subheadline)
            }
        }
        .buttonStyle(.plain)
        .onChange(of: touchingStick) { _, pressed in if !pressed { stopDriving() } }
        .onChange(of: session.placed) { _, placed in
            if !placed { stopDriving(); showsSize = false }
        }
        .onChange(of: scenePhase) { _, phase in if phase != .active { stopDriving() } }
        .onDisappear { stopDriving() }
    }

    private var scaleLabel: String {
        session.vehicleScale.formatted(.number.precision(.fractionLength(0...1))) + "×"
    }

    private var scanButton: some View {
        Button(action: toggleMapping) {
            Label(session.scanPaused ? "Resume scan" : "Pause scan",
                  systemImage: session.scanPaused ? "camera.fill" : "pause.circle")
                .frame(minWidth: 44, minHeight: 44).contentShape(Rectangle())
        }
    }

    private func toolbar(compact: Bool) -> some View {
        HStack(spacing: 5) {
            Button {
                stopDriving()
                session.setDriverView(!session.driverViewEnabled)
            } label: {
                Label(session.driverViewEnabled ? "Exit cockpit" : "Cockpit", systemImage: "steeringwheel")
                    .fixedSize(horizontal: true, vertical: false)
                    .frame(minHeight: 44).contentShape(Rectangle())
            }
            .accessibilityLabel(session.driverViewEnabled ? "Exit cockpit" : "Enter cockpit")
            .accessibilityAddTraits(session.driverViewEnabled ? .isSelected : [])
            Button { showsSize.toggle() } label: {
                Label(scaleLabel, systemImage: "arrow.up.left.and.arrow.down.right")
                    .monospacedDigit().fixedSize()
                    .frame(minWidth: 44, minHeight: 44).contentShape(Rectangle())
            }
            .accessibilityLabel("Adjust car size").accessibilityValue(scaleLabel)
            .accessibilityAddTraits(showsSize ? .isSelected : [])
            Spacer(minLength: 0)
            if mapping {
                if compact { scanButton.labelStyle(.iconOnly) } else { scanButton.fixedSize() }
            }
            let reset = Button {
                stopDriving()
                session.resetVehicle()
            } label: {
                Label("Drop again", systemImage: "location.circle")
                    .frame(minWidth: 44, minHeight: 44).contentShape(Rectangle())
            }
            .accessibilityHint("Choose another surface for the car.")
            if compact { reset.labelStyle(.iconOnly) } else { reset.fixedSize() }
        }
        .font(.footnote.weight(.semibold))
        .foregroundStyle(.tint)
    }

    private var driveStick: some View {
        ZStack {
            Circle().fill(.black.opacity(0.62))
            Circle().strokeBorder(.white.opacity(0.32))
            ForEach(0..<4) { side in
                Image(systemName: "chevron.up")
                    .font(.system(size: 8, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.55))
                    .offset(y: -34)
                    .rotationEffect(.degrees(90 * Double(side)))
            }
            Circle()
                .fill(.tint)
                .frame(width: 28, height: 28)
                .offset(x: CGFloat(driveDirection.x) * stickTravel, y: -CGFloat(driveDirection.y) * stickTravel)
        }
        .frame(width: stickSize, height: stickSize)
        .contentShape(Circle())
        .gesture(DragGesture(minimumDistance: 0, coordinateSpace: .local)
            .updating($touchingStick) { _, state, _ in state = true }
            .onChanged { value in
                nudgeTask?.cancel()
                nudgeTask = nil
                let x = value.location.x - stickSize / 2
                let y = stickSize / 2 - value.location.y
                let length = max(stickTravel, hypot(x, y))
                drive(SIMD2(Float(x / length), Float(y / length)))
            }
            .onEnded { _ in stopDriving() })
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Drive joystick")
        .accessibilityAddTraits(.isButton)
        .accessibilityHint("Double tap to move forward briefly. Use the Actions rotor for other directions.")
        .accessibilityAction { nudge(SIMD2(0, 1)) }
        .accessibilityAction(named: "Move forward") { nudge(SIMD2(0, 1)) }
        .accessibilityAction(named: Text(session.driverViewEnabled ? "Turn left" : "Move left")) {
            nudge(session.driverViewEnabled ? SIMD2(-0.7, 0.7) : SIMD2(-1, 0))
        }
        .accessibilityAction(named: Text(session.driverViewEnabled ? "Turn right" : "Move right")) {
            nudge(session.driverViewEnabled ? SIMD2(0.7, 0.7) : SIMD2(1, 0))
        }
        .accessibilityAction(named: "Move back") { nudge(SIMD2(0, -1)) }
        .accessibilityAction(named: "Brake") { stopDriving() }
    }

    private func drive(_ direction: SIMD2<Float>) {
        driveDirection = direction
        session.setDriveStick(direction)
    }

    private func stopDriving() {
        nudgeTask?.cancel()
        nudgeTask = nil
        drive(.zero)
    }

    private func nudge(_ direction: SIMD2<Float>) {
        guard session.placed else { return }
        nudgeTask?.cancel()
        drive(direction)
        nudgeTask = Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(420))
            guard !Task.isCancelled else { return }
            drive(.zero)
            nudgeTask = nil
        }
    }
}
