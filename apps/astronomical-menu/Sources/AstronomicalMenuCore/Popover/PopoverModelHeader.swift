import SwiftUI

/// The popover's top header: brand, channel badge, and status pill on one bar,
/// with the loaded or loading model identifier on its own full-width row below.
///
/// Putting the model identifier below the brand/status bar prevents the status
/// pill (such as "Prompt processing") from stealing ~130 pt of width from the
/// model name, and `lineLimit(2)` lets long quantization/capability identifiers
/// wrap cleanly instead of truncating with an ellipsis.
struct PopoverModelHeader: View {
  let applicationIdentity: ApplicationIdentity
  let statusDocument: DaemonStatusDocument

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      HStack(alignment: .center, spacing: 6) {
        Text("ASTRONOMICAL")
          .font(PopoverTypography.boldCaption)
          .tracking(2)
          .lineLimit(1)
          .fixedSize()
          .foregroundStyle(channelTint)
        Text(applicationIdentity.channel.displayName.uppercased())
          .font(PopoverTypography.semiboldCaption)
          .lineLimit(1)
          .fixedSize()
          .padding(.horizontal, 6)
          .padding(.vertical, 2)
          .background(channelTint.opacity(0.2), in: Capsule())
        Spacer(minLength: 8)
        Text(statusDocument.phaseTitle)
          .font(PopoverTypography.semiboldCaption)
          .lineLimit(1)
          .padding(.horizontal, 8)
          .padding(.vertical, 4)
          .background(
            statusDocument.isActive || statusDocument.isLoadingModel
              ? AstronomicalBrandPalette.accentColor.opacity(0.2) : Color.secondary.opacity(0.15),
            in: Capsule())
      }
      Text(modelHeadline)
        .font(PopoverTypography.headline)
        .lineLimit(2)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
  }

  /// Development is tinted orange so it is never mistaken for the Stable app
  /// when both run side by side.
  private var channelTint: Color {
    applicationIdentity.channel == .development ? .orange : AstronomicalBrandPalette.accentColor
  }

  /// A load in flight names the model being loaded, which is not yet the ready one.
  var modelHeadline: String {
    if let modelLoadInFlight = statusDocument.modelLoadInFlight {
      return modelLoadInFlight.headlineTitle
    }
    if statusDocument.status == "unloading" {
      if let unloadingModelIdentifier = statusDocument.unloadingModelIdentifier {
        return "Unloading \(unloadingModelIdentifier)"
      }
      return "Unloading the model"
    }
    if statusDocument.activity == "ngram_database",
      let activeNgramModel = statusDocument.progress?.modelIdentifier,
      !activeNgramModel.isEmpty
    {
      return activeNgramModel
    }
    if let readyModelIdentifier = statusDocument.readyModelIdentifier {
      return readyModelIdentifier
    }
    return "No model resident"
  }
}
