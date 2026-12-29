// Decodes the public status progress union without forcing image steps into token-specific fields.
// Keeping this wire boundary explicit prevents a newly added server activity from invalidating the
// complete menu status document and hiding otherwise valid model telemetry.

import Foundation

extension DaemonStatusDocument {
  struct Progress: Codable, Equatable {
    enum Unit: Equatable {
      case tokens
      case steps
    }

    let phase: String
    let completedUnitCount: UInt32
    let totalUnitCount: UInt32
    let elapsedMilliseconds: UInt64
    let unit: Unit
    /// Present while a prompt is read one layer at a time. No token is finished until the last
    /// layer has read the whole prompt, so the daemon reports how many layers are done.
    let completedLayerCount: UInt32?
    let totalLayerCount: UInt32?
    /// Live human-readable detail, target model, and operation label for active
    /// GPU N-gram jobs (`phase == "ngram_database"`).
    let detail: String?
    let modelIdentifier: String?
    let operation: String?

    enum CodingKeys: String, CodingKey {
      case phase
      case processedTokens = "processed_tokens"
      case totalTokens = "total_tokens"
      case completedSteps = "completed_steps"
      case totalSteps = "total_steps"
      case elapsedMilliseconds = "elapsed_ms"
      case completedLayers = "completed_layers"
      case totalLayers = "total_layers"
      case detail
      case modelIdentifier = "model_id"
      case operation
    }

    init(from decoder: Decoder) throws {
      let container = try decoder.container(keyedBy: CodingKeys.self)
      phase = try container.decode(String.self, forKey: .phase)
      elapsedMilliseconds = try container.decode(UInt64.self, forKey: .elapsedMilliseconds)

      let processedTokens = try container.decodeIfPresent(UInt32.self, forKey: .processedTokens)
      let totalTokens = try container.decodeIfPresent(UInt32.self, forKey: .totalTokens)
      let completedSteps = try container.decodeIfPresent(UInt32.self, forKey: .completedSteps)
      let totalSteps = try container.decodeIfPresent(UInt32.self, forKey: .totalSteps)
      completedLayerCount = try container.decodeIfPresent(UInt32.self, forKey: .completedLayers)
      totalLayerCount = try container.decodeIfPresent(UInt32.self, forKey: .totalLayers)
      detail = try container.decodeIfPresent(String.self, forKey: .detail)
      modelIdentifier = try container.decodeIfPresent(String.self, forKey: .modelIdentifier)
      operation = try container.decodeIfPresent(String.self, forKey: .operation)

      switch (processedTokens, totalTokens, completedSteps, totalSteps) {
      case let (.some(completedTokenCount), .some(totalTokenCount), .none, .none):
        completedUnitCount = completedTokenCount
        totalUnitCount = totalTokenCount
        unit = .tokens
      case let (.none, .none, .some(completedStepCount), .some(totalStepCount)):
        completedUnitCount = completedStepCount
        totalUnitCount = totalStepCount
        unit = .steps
      default:
        throw DecodingError.dataCorruptedError(
          forKey: .phase,
          in: container,
          debugDescription: "Progress must contain exactly one complete token or step count pair"
        )
      }
    }

    func encode(to encoder: Encoder) throws {
      var container = encoder.container(keyedBy: CodingKeys.self)
      try container.encode(phase, forKey: .phase)
      try container.encode(elapsedMilliseconds, forKey: .elapsedMilliseconds)
      try container.encodeIfPresent(completedLayerCount, forKey: .completedLayers)
      try container.encodeIfPresent(totalLayerCount, forKey: .totalLayers)
      try container.encodeIfPresent(detail, forKey: .detail)
      try container.encodeIfPresent(modelIdentifier, forKey: .modelIdentifier)
      try container.encodeIfPresent(operation, forKey: .operation)
      switch unit {
      case .tokens:
        try container.encode(completedUnitCount, forKey: .processedTokens)
        try container.encode(totalUnitCount, forKey: .totalTokens)
      case .steps:
        try container.encode(completedUnitCount, forKey: .completedSteps)
        try container.encode(totalUnitCount, forKey: .totalSteps)
      }
    }

    /// Whether completion is counted in layers: no tokens have finished yet
    /// (single whole-prompt layer-major pass) and the daemon reported layers.
    /// Once tokens advance across groups or the last layer finishes, token
    /// counts drive monotonic progress and ETA instead.
    var isCountedInLayers: Bool {
      unit == .tokens && completedUnitCount == 0 && totalUnitCount > 0
        && completedLayerCount != nil && (totalLayerCount ?? 0) > 0
    }

    /// Completion from 0 to 1: layers done while a prompt is read one layer at a time, units done
    /// otherwise.
    var completionFraction: Double {
      if isCountedInLayers, let completedLayerCount, let totalLayerCount {
        return Double(min(completedLayerCount, totalLayerCount)) / Double(totalLayerCount)
      }
      guard totalUnitCount > 0 else { return 0 }
      return Double(min(completedUnitCount, totalUnitCount)) / Double(totalUnitCount)
    }

    var completionPercentageTitle: String {
      "\(Int((completionFraction * 100).rounded(.down)))%"
    }

    var hasCompletedDenoising: Bool {
      phase == "denoising" && totalUnitCount > 0 && completedUnitCount >= totalUnitCount
    }

    var imagePhaseTitle: String {
      switch phase {
      case "preparing": "Preparing image"
      case "encoding_prompt": "Encoding prompt"
      case "denoising": "Generating image"
      case "decoding": "Decoding image"
      case "encoding_image": "Encoding image"
      default: "Generating image"
      }
    }

    var shortImagePhaseTitle: String {
      switch phase {
      case "preparing": "Preparing"
      case "encoding_prompt": "Prompt"
      case "denoising": "Generating"
      case "decoding": "Decoding"
      case "encoding_image": "Encoding"
      default: "Active"
      }
    }

    var isPromptPreparationPhase: Bool {
      phase == "preparing_prompt" || phase == "restoring_prompt_cache"
        || phase == "encoding_images"
    }

    var promptPreparationPhaseTitle: String {
      switch phase {
      case "restoring_prompt_cache": "Restoring prompt cache"
      case "encoding_images": "Encoding images"
      default: "Preparing prompt"
      }
    }

    var promptPreparationUnitNoun: String? {
      switch phase {
      case "restoring_prompt_cache": "blocks"
      case "encoding_images": "images"
      default: nil
      }
    }

    var shortPromptPreparationTitle: String {
      switch phase {
      case "restoring_prompt_cache": "Restoring"
      case "encoding_images": "Images"
      default: "Preparing"
      }
    }
  }
}
