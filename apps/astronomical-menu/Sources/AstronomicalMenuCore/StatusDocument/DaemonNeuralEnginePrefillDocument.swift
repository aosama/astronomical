// Decodes what the Neural Engine is doing for the loaded model. The state stays a string so a state
// added by a newer daemon shows nothing instead of invalidating the whole status document.

import Foundation

extension DaemonStatusDocument {
  struct NeuralEnginePrefill: Codable, Equatable {
    let state: String
    let completedProgramCount: UInt32?
    let totalProgramCount: UInt32?
    let estimatedRemainingMilliseconds: UInt64?
    let isWaitingToMeasure: Bool?
    let measuredSpeedPercent: UInt32?
    let reason: String?
    let sliceName: String?
    let layerCount: UInt32?
    let loadedLayerCount: UInt32?
    let tileTokenCount: UInt32?
    let weightEncoding: String?
    let prefillFlopsSharePercent: UInt32?
    let weightPayloadBytes: UInt64?
    let offloadedTokensCount: UInt64?
    let totalAnePredictMilliseconds: UInt64?

    enum CodingKeys: String, CodingKey {
      case state, reason
      case completedProgramCount = "completed_program_count"
      case totalProgramCount = "total_program_count"
      case estimatedRemainingMilliseconds = "estimated_remaining_ms"
      case isWaitingToMeasure = "is_waiting_to_measure"
      case measuredSpeedPercent = "measured_speed_percent"
      case sliceName = "slice_name"
      case layerCount = "layer_count"
      case loadedLayerCount = "loaded_layer_count"
      case tileTokenCount = "tile_token_count"
      case weightEncoding = "weight_encoding"
      case prefillFlopsSharePercent = "prefill_flops_share_percent"
      case weightPayloadBytes = "weight_payload_bytes"
      case offloadedTokensCount = "offloaded_tokens_count"
      case totalAnePredictMilliseconds = "total_ane_predict_ms"
    }
  }
}
