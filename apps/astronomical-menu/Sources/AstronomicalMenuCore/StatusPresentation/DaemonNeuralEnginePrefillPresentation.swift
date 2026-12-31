// Owns the words the menu uses for Neural Engine programs. The model already serves on the GPU while
// they are prepared, so these say how far along the speedup is and never suggest the model is busy.

import Foundation

extension DaemonStatusDocument.NeuralEnginePrefill {
  var isPreparing: Bool { state == "preparing" }
  var isEngaged: Bool { state == "active" }
  var isThermalOffload: Bool { state == "thermal_offload" }
  var isConcurrentOverlap: Bool { state == "concurrent_overlap" }
  var isHybridAnePrefill: Bool { isThermalOffload || isConcurrentOverlap }
  var isUnavailable: Bool { state == "unavailable" }

  var hybridSliceDisplayTitle: String {
    switch sliceName {
    case "attn_in+shared_expert": return "Attn-IN + Shared"
    case "attn_in": return "Attention-IN"
    case "shared_expert+in_proj_z": return "Shared + Gate"
    case "shared_expert": return "Shared Expert"
    default: return "Mixer OUT"
    }
  }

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
    if isHybridAnePrefill {
      let modeTitle = isConcurrentOverlap ? "Concurrent overlap" : "Thermal offload"
      let layers = layerCount.map { "\($0)L" } ?? modeTitle
      if let offloadedTokensCount, offloadedTokensCount > 0 {
        return "\(modeTitle) · \(layers) · \(groupedTokenCountText(offloadedTokensCount)) tok"
      }
      if let prefillFlopsSharePercent, prefillFlopsSharePercent > 0 {
        return "\(modeTitle) · \(layers) (\(prefillFlopsSharePercent)% math)"
      }
      return "\(modeTitle) · \(layers)"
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
