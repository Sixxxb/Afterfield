import SwiftUI

struct SpatialFXControls: View {
    let mode: SpatialFXMode
    let select: (SpatialFXMode) -> Void
    let curvature: Float
    let setCurvature: (Float) -> Void
    let tint: Color
    let ink: Color
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        VStack(spacing: 4) {
            HStack(spacing: 2) {
                modeButton(.normal, "Normal", icon: "circle")
                modeButton(.shockwave, "Wave", icon: "waveform")
                modeButton(.vortex, "Vortex", icon: "hurricane")
                modeButton(.fold, "Fold", icon: "angle")
            }
            .padding(3)
            .background(.black.opacity(0.48), in: Capsule())
            .overlay(Capsule().strokeBorder(.white.opacity(0.25)))
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Spatial effects")
            if mode == .fold {
                HStack(spacing: 10) {
                    Text("Curvature").accessibilityHidden(true)
                    Slider(value: Binding(get: { Double(curvature) }, set: { setCurvature(Float($0)) }),
                           in: 0...0.65) { Text("Fold curvature") }
                        .labelsHidden()
                        .accessibilityLabel("Fold curvature")
                        .accessibilityAdjustableAction { direction in
                            switch direction {
                            case .increment: setCurvature(min(0.65, curvature + 0.05))
                            case .decrement: setCurvature(max(0, curvature - 0.05))
                            @unknown default: break
                            }
                        }
                        .accessibilityValue(curvature.formatted(.number.precision(.fractionLength(2))))
                    Text(curvature, format: .number.precision(.fractionLength(2)))
                        .monospacedDigit().accessibilityHidden(true)
                }
                .font(.footnote.weight(.medium))
                .padding(.horizontal, 10)
            }
        }
    }

    private func modeButton(_ item: SpatialFXMode, _ title: String, icon: String) -> some View {
        let selected = item == mode
        return Button { select(item) } label: {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 4) {
                    Image(systemName: icon)
                    Text(title).lineLimit(1)
                }
                .fixedSize()
                Text(title).lineLimit(1).fixedSize()
                Image(systemName: icon)
            }
            .font(.system(typeSize.isAccessibilitySize ? .body : .caption, weight: .semibold))
            .padding(.horizontal, 3)
            .frame(maxWidth: .infinity, minHeight: 44)
            .foregroundStyle(selected ? ink : .white)
            .background {
                if selected { Capsule().fill(tint) }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(item == .shockwave ? "Shockwave" : title)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}
