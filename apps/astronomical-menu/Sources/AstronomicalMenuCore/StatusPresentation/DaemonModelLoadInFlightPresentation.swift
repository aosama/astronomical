// Owns the words the menu uses for a model load, which stand between the user and a menu bar
// that looks idle while the previous model is already gone.

import Foundation

extension DaemonStatusDocument.ModelLoadInFlight {
  var headlineTitle: String {
    guard let modelIdentifier else { return "Loading a model" }
    return "Loading \(modelIdentifier)"
  }

  /// Fraction of discrete load units completed when the engine reports them.
  var completionFraction: Double? {
    guard let completedUnits, let totalUnits, totalUnits > 0 else { return nil }
    let clampedCompletedUnits = min(max(completedUnits, 0), totalUnits)
    return Double(clampedCompletedUnits) / Double(totalUnits)
  }

  var completionPercentage: Int? {
    guard let completionFraction else { return nil }
    return Int((completionFraction * 100).rounded(.down))
  }

  var hasDeterminateProgress: Bool { completionFraction != nil }

  var menuBarTitle: String {
    guard let completionPercentage else { return "Loading model" }
    return "Loading \(steadyWidthCount(completionPercentage, minimumDigitCount: 2))%"
  }

  var phaseTitle: String { "Loading" }

  var flightTitle: String {
    guard let completionPercentage else { return "Loading the model" }
    return "Loading the model · \(completionPercentage)%"
  }

  var progressTitle: String {
    guard let completionPercentage, let completedUnits, let totalUnits, totalUnits > 0 else {
      return "Loading the model"
    }
    let clampedCompletedUnits = min(max(completedUnits, 0), totalUnits)
    return "\(completionPercentage)% · \(clampedCompletedUnits) / \(totalUnits)"
  }

  var elapsedTimeMetricTitle: String { "Elapsed" }

  // A load without progress reports no clock, and a frozen "0.0 s" would read as stuck.
  var elapsedTimeTitle: String {
    guard let elapsedMilliseconds, elapsedMilliseconds >= 0 else { return "In progress" }
    return String(format: "%.1f s", Double(elapsedMilliseconds) / 1_000)
  }
}
