import Foundation

/// Generations remain optional because unavailable or pre-acknowledgement status cannot safely
/// claim that persisted configuration is effective.
struct ConfigurationStatusDocument: Codable, Equatable {
  let configuredGeneration: String?
  let resolvedGeneration: String?
  let effectiveGeneration: String?
  let isEffective: Bool
  let restartRequired: Bool
  let modelDiscoveryDiagnostics: [ModelDiscoveryDiagnosticDocument]?

  enum CodingKeys: String, CodingKey {
    case configuredGeneration = "configured_generation"
    case resolvedGeneration = "resolved_generation"
    case effectiveGeneration = "effective_generation"
    case isEffective = "is_effective"
    case restartRequired = "restart_required"
    case modelDiscoveryDiagnostics = "model_discovery_diagnostics"
  }
}

struct ModelDiscoveryDiagnosticDocument: Codable, Equatable {
  let code: String
  let modelID: String
  let configuredRootNumbers: [Int]

  var message: String {
    // /v1/status intentionally withholds filesystem paths, so the menu bar refers to folders
    // by their 1-based position in settings in plain language rather than raw JSON field names.
    if code == "unavailable_model_directory" {
      return unavailableModelFolderMessage()
    }
    return duplicateModelFolderMessage()
  }

  private var formattedFolderNumbers: String {
    configuredRootNumbers.map { "#\($0)" }.joined(separator: ", ")
  }

  private func unavailableModelFolderMessage() -> String {
    switch configuredRootNumbers.count {
    case 0:
      return
        "A model folder in your settings is missing or unreadable. Other models remain available."
    case 1:
      return
        "Model folder \(formattedFolderNumbers) in your settings is missing or unreadable. Other models remain available."
    default:
      return
        "Model folders \(formattedFolderNumbers) in your settings are missing or unreadable. Other models remain available."
    }
  }

  private func duplicateModelFolderMessage() -> String {
    if configuredRootNumbers.isEmpty {
      return
        "Model \(modelID) appears in multiple model folders in your settings. Remove one duplicate folder."
    }
    return
      "Model \(modelID) appears in model folders \(formattedFolderNumbers) in your settings. Remove one duplicate folder."
  }

  enum CodingKeys: String, CodingKey {
    case code
    case modelID = "model_id"
    case configuredRootNumbers = "configured_root_numbers"
  }
}
