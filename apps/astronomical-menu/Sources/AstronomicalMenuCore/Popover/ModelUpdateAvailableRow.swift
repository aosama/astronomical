import SwiftUI

/// Popover notice shown when one or more installed catalog models have a
/// verified newer version on Hugging Face.
///
/// The button opens the main app's permission prompt so the person can review
/// the update and approve re-downloading; this row never starts a download on
/// its own.
struct ModelUpdateAvailableRow: View {
  let availableModelUpdates: [DaemonStatusDocument.AvailableModelUpdateSummary]
  let openModelUpdates: () -> Void

  var body: some View {
    HStack(spacing: 8) {
      Image(systemName: "arrow.down.circle")
        .accessibilityHidden(true)
      Text(Self.title(for: availableModelUpdates))
        .lineLimit(1)
        .truncationMode(.middle)
      Spacer()
      Button("Update…", action: openModelUpdates)
        .controlSize(.small)
    }
    .padding(.horizontal, 10)
    .padding(.vertical, 6)
    .background(.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
    .accessibilityElement(children: .contain)
    .accessibilityLabel(Self.title(for: availableModelUpdates))
  }

  /// Plain summary text callable outside the main actor for contract tests.
  nonisolated static func title(
    for availableModelUpdates: [DaemonStatusDocument.AvailableModelUpdateSummary]
  ) -> String {
    guard let firstUpdate = availableModelUpdates.first else {
      return "Models are up to date"
    }
    if availableModelUpdates.count == 1 {
      return "Update for \(firstUpdate.modelIdentifier)"
    }
    return "\(availableModelUpdates.count) model updates available"
  }
}
