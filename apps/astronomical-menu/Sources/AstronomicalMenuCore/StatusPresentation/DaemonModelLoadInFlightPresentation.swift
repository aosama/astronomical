// Owns the words the menu uses for a model load or Neural Engine compilation,
// which stand between the user and a menu bar that looks idle while work is in flight.

import Foundation

extension DaemonStatusDocument.ModelLoadInFlight {
  var isCompilingNeuralEngine: Bool { stage == "compiling_neural_engine" }

  var headlineTitle: String {
    if isCompilingNeuralEngine {
      guard let modelIdentifier else { return "Compiling a model" }
      return "Compiling \(modelIdentifier)"
    }
    guard let modelIdentifier else { return "Loading a model" }
    return "Loading \(modelIdentifier)"
  }

  /// Fraction of discrete load or compilation units completed when the engine reports them.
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
    if isCompilingNeuralEngine {
      guard let completionPercentage else { return "Compiling…" }
      return "Compiling \(steadyWidthCount(completionPercentage, minimumDigitCount: 2))%"
    }
    guard let completionPercentage else { return "Loading model" }
    return "Loading \(steadyWidthCount(completionPercentage, minimumDigitCount: 2))%"
  }

  var phaseTitle: String { isCompilingNeuralEngine ? "Compiling" : "Loading" }

  var flightTitle: String {
    let baseTitle = isCompilingNeuralEngine ? "Compiling for Neural Engine" : "Loading the model"
    guard let completionPercentage else { return baseTitle }
    return "\(baseTitle) · \(completionPercentage)%"
  }

  var progressTitle: String {
    guard let completionPercentage, let completedUnits, let totalUnits, totalUnits > 0 else {
      return isCompilingNeuralEngine ? "Compiling for Neural Engine" : "Loading the model"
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
