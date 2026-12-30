// Decodes live Apple Neural Engine vision tower capabilities and telemetry from `/v1/status`.
// Keeping this DTO decoupled from prefill telemetry lets hybrid GPU+ANE vision models surface
// rich hardware status even when Neural Engine prompt prefill is turned off.

import Foundation

extension DaemonStatusDocument {
  struct NeuralEngineVision: Codable, Equatable, Sendable {
    let layerCount: UInt32
    let weightEncoding: String
    let patchBuckets: [UInt32]
    let gpuMemorySavedBytes: UInt64
    let state: String
    let activeBucketPatches: UInt32?
    let loadedBucketCount: UInt32
    let imagesEncodedCount: UInt64
    let visualTokensEncodedCount: UInt64
    let totalEncodeMilliseconds: UInt64
    let lastEncodeMilliseconds: UInt64?
    let lastBucketPatches: UInt32?
    let lastVisualTokenCount: UInt32?

    enum CodingKeys: String, CodingKey {
      case state
      case layerCount = "layer_count"
      case weightEncoding = "weight_encoding"
      case patchBuckets = "patch_buckets"
      case gpuMemorySavedBytes = "gpu_memory_saved_bytes"
      case activeBucketPatches = "active_bucket_patches"
      case loadedBucketCount = "loaded_bucket_count"
      case imagesEncodedCount = "images_encoded_count"
      case visualTokensEncodedCount = "visual_tokens_encoded_count"
      case totalEncodeMilliseconds = "total_encode_ms"
      case lastEncodeMilliseconds = "last_encode_ms"
      case lastBucketPatches = "last_bucket_patches"
      case lastVisualTokenCount = "last_visual_token_count"
    }
  }
}
