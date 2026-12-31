import SwiftUI

/// Compact, high-contrast hardware card showcasing Apple Neural Engine and
/// Tri-Silicon execution directly inside the everyday macOS menu bar popover.
struct PopoverNeuralEngineCard: View {
  @Environment(\.accessibilityReduceMotion) private var accessibilityReduceMotion
  let presentation: NeuralEngineCardPresentation
  var onToggleThermalOffload: ((Bool) -> Void)? = nil

  var body: some View {
    VStack(alignment: .leading, spacing: 7) {
      headerRow
      triSiliconStrip
      if !presentation.bucketIndicators.isEmpty {
        bucketStrip
      }
      Text(presentation.detailFootnote)
        .font(.system(size: 10.5, design: .monospaced))
        .foregroundStyle(.secondary)
        .lineLimit(1)
        .minimumScaleFactor(0.82)
      if let thermalControl = presentation.thermalOffloadControl {
        thermalOffloadToggleRow(thermalControl)
      }
    }
    .padding(.horizontal, 10)
    .padding(.vertical, 8)
    .background(
      RoundedRectangle(cornerRadius: 10, style: .continuous)
        .fill(AstronomicalBrandPalette.neuralEngineColor.opacity(0.09))
    )
    .overlay(
      RoundedRectangle(cornerRadius: 10, style: .continuous)
        .strokeBorder(
          AstronomicalBrandPalette.neuralEngineColor.opacity(
            presentation.isLiveActive ? 0.55 : 0.28),
          lineWidth: presentation.isLiveActive ? 1.25 : 1)
    )
    .accessibilityElement(children: presentation.thermalOffloadControl == nil ? .combine : .contain)
    .accessibilityLabel(
      "Apple Neural Engine: \(presentation.statusBadge). \(presentation.detailFootnote)")
  }

  private func thermalOffloadToggleRow(
    _ control: NeuralEngineThermalOffloadControlPresentation
  ) -> some View {
    VStack(alignment: .leading, spacing: 6) {
      Divider()
        .overlay(AstronomicalBrandPalette.neuralEngineColor.opacity(0.22))
      HStack(spacing: 8) {
        VStack(alignment: .leading, spacing: 1) {
          Text(control.title)
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(.primary)
            .lineLimit(1)
          Text(control.subtitle)
            .font(.system(size: 9.5))
            .foregroundStyle(.secondary)
            .lineLimit(1)
        }
        Spacer(minLength: 4)
        Toggle(
          control.title,
          isOn: Binding(
            get: { control.isEnabled },
            set: { onToggleThermalOffload?($0) }
          )
        )
        .labelsHidden()
        .toggleStyle(.switch)
        .controlSize(.mini)
        .tint(AstronomicalBrandPalette.neuralEngineColor)
        .disabled(onToggleThermalOffload == nil)
      }
    }
  }

  private var headerRow: some View {
    HStack(spacing: 6) {
      Image(systemName: "cpu.fill")
        .font(.system(size: 11, weight: .semibold))
        .foregroundStyle(AstronomicalBrandPalette.neuralEngineColor)
        .symbolEffect(
          .pulse, options: .repeating,
          isActive: presentation.isLiveActive && !accessibilityReduceMotion)
      Text("Apple Neural Engine")
        .font(PopoverTypography.semiboldCaption)
        .foregroundStyle(.primary)
        .lineLimit(1)
      Spacer(minLength: 4)
      HStack(spacing: 4) {
        if presentation.isLiveActive {
          Circle()
            .fill(AstronomicalBrandPalette.neuralEngineColor)
            .frame(width: 5, height: 5)
        }
        Text(presentation.statusBadge)
          .font(.system(size: 10, weight: .bold, design: .monospaced))
          .lineLimit(1)
          .minimumScaleFactor(0.8)
      }
      .foregroundStyle(AstronomicalBrandPalette.neuralEngineColor)
      .padding(.horizontal, 6)
      .padding(.vertical, 2)
      .background(
        AstronomicalBrandPalette.neuralEngineColor.opacity(
          presentation.isLiveActive ? 0.22 : 0.14),
        in: Capsule())
    }
  }

  private var triSiliconStrip: some View {
    HStack(spacing: 6) {
      ForEach(Array(presentation.siliconChips.enumerated()), id: \.offset) { _, chip in
        siliconChipView(chip)
      }
    }
  }

  private func siliconChipView(_ chip: SiliconEngineChip) -> some View {
    let tint = chipTint(chip.kind)
    return VStack(alignment: .leading, spacing: 1.5) {
      HStack(spacing: 3.5) {
        Image(systemName: chip.symbolName)
          .font(.system(size: 9, weight: .semibold))
          .foregroundStyle(tint)
        Text(chip.engineLabel)
          .font(.system(size: 9.5, weight: .semibold))
          .foregroundStyle(.secondary)
          .lineLimit(1)
      }
      Text(chip.primaryValue)
        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
        .foregroundStyle(.primary)
        .lineLimit(1)
        .minimumScaleFactor(0.8)
      Text(chip.secondaryDetail)
        .font(.system(size: 9.5))
        .foregroundStyle(.secondary)
        .lineLimit(1)
        .minimumScaleFactor(0.8)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(.horizontal, 7)
    .padding(.vertical, 5)
    .background(
      RoundedRectangle(cornerRadius: 7, style: .continuous)
        .fill(tint.opacity(chip.kind == .neuralEngine ? 0.11 : 0.08))
    )
    .overlay(
      RoundedRectangle(cornerRadius: 7, style: .continuous)
        .strokeBorder(tint.opacity(0.24), lineWidth: 0.75)
    )
  }

  private var bucketStrip: some View {
    HStack(spacing: 4) {
      Text("Buckets")
        .font(.system(size: 9.5, weight: .medium))
        .foregroundStyle(.secondary)
      ForEach(presentation.bucketIndicators, id: \.patchCount) { bucket in
        Text(bucket.shortLabel)
          .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
          .frame(maxWidth: .infinity)
          .padding(.vertical, 2)
          .foregroundStyle(bucketForeground(bucket.visualState))
          .background(
            RoundedRectangle(cornerRadius: 4, style: .continuous)
              .fill(bucketBackground(bucket.visualState))
          )
          .overlay(
            RoundedRectangle(cornerRadius: 4, style: .continuous)
              .strokeBorder(bucketBorder(bucket.visualState), lineWidth: 0.75)
          )
      }
    }
  }

  private func chipTint(_ kind: SiliconEngineKind) -> Color {
    switch kind {
    case .neuralEngine: return AstronomicalBrandPalette.neuralEngineColor
    case .gpu: return AstronomicalBrandPalette.accentColor
    case .storage: return AstronomicalBrandPalette.storageColor
    }
  }

  private func bucketForeground(_ state: NeuralEngineBucketVisualState) -> Color {
    switch state {
    case .active: return AstronomicalBrandPalette.neuralEngineOnFillColor
    case .lastUsed: return AstronomicalBrandPalette.neuralEngineColor
    case .standby: return .secondary
    }
  }

  private func bucketBackground(_ state: NeuralEngineBucketVisualState) -> Color {
    switch state {
    case .active: return AstronomicalBrandPalette.neuralEngineColor
    case .lastUsed: return AstronomicalBrandPalette.neuralEngineColor.opacity(0.2)
    case .standby: return Color.secondary.opacity(0.08)
    }
  }

  private func bucketBorder(_ state: NeuralEngineBucketVisualState) -> Color {
    switch state {
    case .active: return AstronomicalBrandPalette.neuralEngineColor
    case .lastUsed: return AstronomicalBrandPalette.neuralEngineColor.opacity(0.55)
    case .standby: return Color.secondary.opacity(0.18)
    }
  }
}
