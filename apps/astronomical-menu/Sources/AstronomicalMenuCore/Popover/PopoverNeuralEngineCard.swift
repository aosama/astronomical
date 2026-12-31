import SwiftUI

/// Readable, full-width stacked Tri-Silicon hardware card for the macOS menu
/// bar popover, matching `PopoverTypography` (`12–14 pt`) instead of shrinking
/// text into cramped multi-column boxes (#3677).
struct PopoverNeuralEngineCard: View {
  @Environment(\.accessibilityReduceMotion) private var accessibilityReduceMotion
  let presentation: NeuralEngineCardPresentation
  var onToggleThermalOffload: ((Bool) -> Void)? = nil
  var onSelectPrefillMode: ((String) -> Void)? = nil

  /// Guarantees every caption inside the card stays at least 12 pt even on
  /// standard macOS caption scales.
  private static var readableCaptionSize: CGFloat {
    max(PopoverTypography.captionPointSize, 12)
  }

  private static var rowValueSize: CGFloat {
    max(PopoverTypography.bodyPointSize - 1, 13)
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 11) {
      headerRow
      if presentation.showsCompileProgressBar {
        IndeterminateProgressBar(
          fillColor: AstronomicalBrandPalette.neuralEngineColor,
          barHeight: 4
        )
        .accessibilityHidden(true)
      }
      triSiliconRows
      if let thermalControl = presentation.thermalOffloadControl {
        thermalOffloadToggleRow(thermalControl)
      }
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 11)
    .background(
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .fill(AstronomicalBrandPalette.neuralEngineColor.opacity(0.09))
    )
    .overlay(
      RoundedRectangle(cornerRadius: 12, style: .continuous)
        .strokeBorder(
          AstronomicalBrandPalette.neuralEngineColor.opacity(
            presentation.isLiveActive ? 0.6 : 0.32),
          lineWidth: presentation.isLiveActive ? 1.25 : 1)
    )
    .accessibilityElement(children: presentation.thermalOffloadControl == nil ? .combine : .contain)
    .accessibilityLabel(
      "Apple Neural Engine: \(presentation.statusBadge). \(presentation.accessibilitySummary)")
  }

  private var headerRow: some View {
    HStack(spacing: 8) {
      Image(systemName: "cpu.fill")
        .font(.system(size: PopoverTypography.bodyPointSize, weight: .semibold))
        .foregroundStyle(AstronomicalBrandPalette.neuralEngineColor)
        .symbolEffect(
          .pulse, options: .repeating,
          isActive: presentation.isLiveActive && !accessibilityReduceMotion)
      Text("Apple Neural Engine")
        .font(PopoverTypography.headline)
        .foregroundStyle(.primary)
        .lineLimit(1)
      Spacer(minLength: 6)
      HStack(spacing: 5) {
        if presentation.isLiveActive {
          Circle()
            .fill(AstronomicalBrandPalette.neuralEngineColor)
            .frame(width: 6, height: 6)
        }
        Text(presentation.statusBadge)
          .font(.system(size: Self.readableCaptionSize, weight: .semibold, design: .monospaced))
          .lineLimit(1)
          .minimumScaleFactor(0.9)
      }
      .foregroundStyle(AstronomicalBrandPalette.neuralEngineColor)
      .padding(.horizontal, 9)
      .padding(.vertical, 3)
      .background(
        AstronomicalBrandPalette.neuralEngineColor.opacity(
          presentation.isLiveActive ? 0.22 : 0.15),
        in: Capsule())
    }
  }

  private var triSiliconRows: some View {
    VStack(alignment: .leading, spacing: 8) {
      ForEach(Array(presentation.siliconRows.enumerated()), id: \.offset) { _, row in
        siliconRowView(row)
      }
    }
  }

  private func siliconRowView(_ row: SiliconEngineRow) -> some View {
    let tint = rowTint(row.kind)
    let isPrimaryRow = row.secondaryDetail != nil
    return HStack(alignment: isPrimaryRow ? .top : .center, spacing: 8) {
      HStack(spacing: 7) {
        Image(systemName: row.symbolName)
          .font(.system(size: PopoverTypography.bodyPointSize, weight: .medium))
          .foregroundStyle(tint)
          .frame(width: 16, alignment: .center)
        Text(row.engineLabel)
          .font(.system(size: Self.readableCaptionSize, weight: .medium))
          .foregroundStyle(.secondary)
          .lineLimit(1)
          .fixedSize()
      }
      .padding(.top, isPrimaryRow ? 1.5 : 0)

      Spacer(minLength: 8)

      VStack(alignment: .trailing, spacing: 2) {
        Text(row.primaryValue)
          .font(
            .system(
              size: isPrimaryRow ? PopoverTypography.bodyPointSize : Self.rowValueSize,
              weight: .semibold,
              design: .monospaced)
          )
          .foregroundStyle(.primary)
          .lineLimit(1)
          .minimumScaleFactor(0.88)
        if let secondaryDetail = row.secondaryDetail {
          Text(secondaryDetail)
            .font(.system(size: Self.readableCaptionSize))
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .minimumScaleFactor(0.88)
        }
      }
    }
  }

  private func thermalOffloadToggleRow(
    _ control: NeuralEngineThermalOffloadControlPresentation
  ) -> some View {
    VStack(alignment: .leading, spacing: 9) {
      Divider()
        .overlay(AstronomicalBrandPalette.neuralEngineColor.opacity(0.24))
      if control.supportsConcurrentOverlap {
        VStack(alignment: .leading, spacing: 7) {
          HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(control.title)
              .font(PopoverTypography.headline)
              .foregroundStyle(.primary)
              .lineLimit(1)
            Spacer(minLength: 4)
          }
          Picker(
            control.title,
            selection: Binding(
              get: { control.selectedMode },
              set: { nextMode in
                if let onSelectPrefillMode {
                  onSelectPrefillMode(nextMode)
                } else {
                  onToggleThermalOffload?(nextMode != "off")
                }
              }
            )
          ) {
            Text("Off").tag("off")
            Text("Thermal").tag("thermal_offload")
            Text("Overlap").tag("concurrent_overlap")
          }
          .labelsHidden()
          .pickerStyle(.segmented)
          .controlSize(.regular)
          .disabled(onSelectPrefillMode == nil && onToggleThermalOffload == nil)
          Text(control.subtitle)
            .font(.system(size: Self.readableCaptionSize))
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .minimumScaleFactor(0.9)
        }
      } else {
        HStack(alignment: .center, spacing: 10) {
          VStack(alignment: .leading, spacing: 2) {
            Text(control.title)
              .font(PopoverTypography.headline)
              .foregroundStyle(.primary)
              .lineLimit(1)
            Text(control.subtitle)
              .font(.system(size: Self.readableCaptionSize))
              .foregroundStyle(.secondary)
              .lineLimit(1)
              .minimumScaleFactor(0.9)
          }
          Spacer(minLength: 6)
          Toggle(
            control.title,
            isOn: Binding(
              get: { control.isEnabled },
              set: { onToggleThermalOffload?($0) }
            )
          )
          .labelsHidden()
          .toggleStyle(.switch)
          .controlSize(.regular)
          .tint(AstronomicalBrandPalette.neuralEngineColor)
          .disabled(onToggleThermalOffload == nil)
        }
      }
    }
  }

  private func rowTint(_ kind: SiliconEngineKind) -> Color {
    switch kind {
    case .neuralEngine: return AstronomicalBrandPalette.neuralEngineColor
    case .gpu: return AstronomicalBrandPalette.accentColor
    case .storage: return AstronomicalBrandPalette.storageColor
    }
  }
}
