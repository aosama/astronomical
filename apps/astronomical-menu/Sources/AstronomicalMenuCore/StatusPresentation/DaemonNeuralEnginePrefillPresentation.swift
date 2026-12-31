// Owns the words the menu uses for Neural Engine programs. The model already serves on the GPU while
// they are prepared, so these say how far along the speedup is and never suggest the model is busy.

import Foundation

extension DaemonStatusDocument.NeuralEnginePrefill {
  var isPreparing: Bool { state == "preparing" }
  var isEngaged: Bool { state == "active" }
  var isThermalOffload: Bool { state == "thermal_offload" }
  var isUnavailable: Bool { state == "unavailable" }

  private var programCountTitle: String? {
    guard let completedProgramCount, let totalProgramCount else { return nil }
    return "\(completedProgramCount)/\(totalProgramCount)"
  }

  /// Why the speedup is off, for the line under the popover's row, which the banner points to.
  var unavailableReasonTitle: String? { isUnavailable ? reason : nil }

  /// Short enough to sit beside the menu bar icon.
  var menuBarTitle: String? {
    guard isPreparing, let programCountTitle else { return nil }
    if isWaitingToMeasure == true { return "Neural Engine measuring" }
    return "Neural Engine \(programCountTitle)"
  }

  /// The popover's row; `nil` hides it for a user who never enabled the setting. No status arrives
  /// during a request, so an estimate would sit frozen on screen for as long as a reply takes.
  func metricTitle(showsEstimate: Bool) -> String? {
    if isEngaged {
      guard let measuredSpeedPercent else { return "Engaged" }
      let measuredSpeed = String(format: "%.2f", Double(measuredSpeedPercent) / 100)
      return "Engaged · \(measuredSpeed)×"
    }
    if isThermalOffload {
      let layers = layerCount.map { "\($0)L" } ?? "Thermal offload"
      if let offloadedTokensCount, offloadedTokensCount > 0 {
        return "Thermal offload · \(layers) · \(groupedTokenCountText(offloadedTokensCount)) tok"
      }
      if let prefillFlopsSharePercent, prefillFlopsSharePercent > 0 {
        return "Thermal offload · \(layers) (\(prefillFlopsSharePercent)% math)"
      }
      return "Thermal offload · \(layers)"
    }
    if isUnavailable { return "On the GPU" }
    guard isPreparing, let programCountTitle else { return nil }
    if isWaitingToMeasure == true { return "Measuring at the next pause" }
    guard showsEstimate, let estimatedRemainingMilliseconds, estimatedRemainingMilliseconds > 0
    else {
      return "Preparing \(programCountTitle)"
    }
    // Rounded up, so the last moments never claim nothing is left.
    let remainingSeconds = (estimatedRemainingMilliseconds + 999) / 1_000
    return "Preparing \(programCountTitle) · about \(remainingSeconds) s"
  }
}
