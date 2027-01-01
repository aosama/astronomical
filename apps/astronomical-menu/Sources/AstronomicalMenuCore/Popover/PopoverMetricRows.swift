import SwiftUI

/// One label-and-value line of the popover's telemetry section.
struct PopoverMetricRow: View {
  let metricLabel: String
  let metricText: String

  var body: some View {
    HStack(spacing: 8) {
      Text(metricLabel)
        .foregroundStyle(.secondary)
        .lineLimit(1)
        .fixedSize()
      Spacer(minLength: 4)
      Text(metricText)
        .font(PopoverTypography.monospacedBody)
        .lineLimit(1)
        .minimumScaleFactor(0.85)
    }
  }
}

/// Smooth, compositor-friendly indeterminate progress bar used when Apple's
/// Core ML / `aned` compiler runs an opaque single-bucket compilation without
/// intra-op percentage callbacks (#3682). Respects Reduce Motion by holding a
/// calm static capsule instead of sweeping.
struct IndeterminateProgressBar: View {
  @Environment(\.accessibilityReduceMotion) private var accessibilityReduceMotion
  let fillColor: Color
  var barHeight: CGFloat = 7
  private let cycleSeconds: Double = 1.6

  var body: some View {
    if accessibilityReduceMotion {
      GeometryReader { geometry in
        ZStack(alignment: .leading) {
          Capsule().fill(.secondary.opacity(0.18))
          Capsule()
            .fill(fillColor.opacity(0.72))
            .frame(width: geometry.size.width * 0.42)
            .offset(x: geometry.size.width * 0.29)
        }
      }
      .frame(height: barHeight)
      .clipShape(Capsule())
    } else {
      TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { context in
        let phase =
          context.date.timeIntervalSinceReferenceDate
          .truncatingRemainder(dividingBy: cycleSeconds) / cycleSeconds
        let normalizedPhase = phase < 0 ? phase + 1 : phase
        GeometryReader { geometry in
          let pillWidth = max(24, geometry.size.width * 0.34)
          let travelSpan = geometry.size.width + pillWidth
          let offsetX = (normalizedPhase * travelSpan) - pillWidth
          ZStack(alignment: .leading) {
            Capsule().fill(.secondary.opacity(0.18))
            Capsule()
              .fill(fillColor)
              .frame(width: pillWidth)
              .offset(x: offsetX)
          }
        }
      }
      .frame(height: barHeight)
      .clipShape(Capsule())
    }
  }
}

/// The Progress line, with the progress bar between the label and the value.
///
/// The bar shares the line rather than taking one of its own, so it can appear
/// and disappear between phases without moving the rows below it or leaving an
/// empty band where it would be. There is no spinner: the Flight and Progress
/// rows already say what is happening.
struct PopoverProgressRow: View {
  let statusDocument: DaemonStatusDocument

  private var progressFillColor: Color {
    statusDocument.usesNeuralEngineProgressTint
      ? AstronomicalBrandPalette.neuralEngineColor
      : AstronomicalBrandPalette.accentColor
  }

  private var accessibilityValueText: String {
    if statusDocument.showsProgressBar {
      return statusDocument.progressBarAccessibilityValue
    }
    if statusDocument.showsIndeterminateProgressBar {
      return "Compiling for Neural Engine"
    }
    return ""
  }

  var body: some View {
    HStack(spacing: 10) {
      // The label never wraps or shrinks; only the bar gives up width.
      Text("Progress").foregroundStyle(.secondary).lineLimit(1).fixedSize()
      if statusDocument.showsProgressBar {
        // The popover's capsule rather than a `ProgressView`: the system
        // linear bar is taller than a line of body text, so it would grow
        // the row whenever it appeared.
        HorizontalUsageBar(
          usageFraction: statusDocument.progressBarFillFraction,
          fillColor: progressFillColor
        )
        .frame(minWidth: 40)
      } else if statusDocument.showsIndeterminateProgressBar {
        IndeterminateProgressBar(fillColor: progressFillColor)
          .frame(minWidth: 56)
      } else {
        Spacer()
      }
      // The value outranks the bar for width, so a long title such as
      // "45% · 1234 / 10000 tokens" narrows the bar rather than wrapping.
      Text(statusDocument.progressTitle)
        .font(PopoverTypography.monospacedBody)
        .lineLimit(1)
        .minimumScaleFactor(0.85)
        .layoutPriority(1)
    }
    .accessibilityElement(children: .combine)
    .accessibilityValue(accessibilityValueText)
  }
}
