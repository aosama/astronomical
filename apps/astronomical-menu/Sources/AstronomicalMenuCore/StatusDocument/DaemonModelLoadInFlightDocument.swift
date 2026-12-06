// Decodes the daemon's report that a model load or Neural Engine compilation is under way.

import Foundation

extension DaemonStatusDocument {
  struct ModelLoadInFlight: Codable, Equatable {
    let modelIdentifier: String?
    let stage: String?
    let completedUnits: Int?
    let totalUnits: Int?
    let elapsedMilliseconds: Int?

    init(
      modelIdentifier: String?,
      stage: String? = nil,
      completedUnits: Int? = nil,
      totalUnits: Int? = nil,
      elapsedMilliseconds: Int? = nil
    ) {
      self.modelIdentifier = modelIdentifier
      self.stage = stage
      self.completedUnits = completedUnits
      self.totalUnits = totalUnits
      self.elapsedMilliseconds = elapsedMilliseconds
    }

    enum CodingKeys: String, CodingKey {
      case modelIdentifier = "model_id"
      case stage
      case completedUnits = "completed_units"
      case totalUnits = "total_units"
      case elapsedMilliseconds = "elapsed_millis"
    }
  }
}
