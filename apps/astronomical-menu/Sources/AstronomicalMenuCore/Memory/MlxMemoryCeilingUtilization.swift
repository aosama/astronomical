import Foundation

/// Engine-published split of unused MLX headroom (issue #509).
///
/// The worker composes this from the same RAM-budget owner that admits
/// forwards, so the menu must not invent a second arithmetic. Missing on
/// older snapshots; the popover then keeps a single undifferentiated
/// headroom row.
struct MlxMemoryCeilingUtilization: Codable, Equatable {
  let unusedHeadroomBytes: UInt64
  let reservedModelCoreSlackBytes: UInt64
  let reservedContextGrowthBytes: UInt64
  let reservedActivationAndWorkspaceBytes: UInt64
  let unseatedExpertEntitlementBytes: UInt64
  let unexplainedHeadroomBytes: UInt64
  let ownerOverrunBytes: UInt64
  /// Room under the limit that nothing needs, such as what is left when the
  /// whole model fits with space to spare. Absent from engines that do not
  /// report it.
  var unneededHeadroomBytes: UInt64?
  /// Room left unused so memory macOS has wired stays under its line.
  /// Absent from engines that do not report it.
  var reservedSystemWiredCeilingBytes: UInt64?
  /// Room kept free for the mlx buffer cache. Absent from engines that do
  /// not report it.
  var reservedMlxBufferCacheBytes: UInt64?
  /// Active Apple Neural Engine wired program and IOSurface bytes governed
  /// under the single memory ceiling (#3002). Absent from engines that do not
  /// report it.
  var reservedNeuralEngineWiredBytes: UInt64?

  enum CodingKeys: String, CodingKey {
    case unusedHeadroomBytes = "unused_headroom_bytes"
    case reservedModelCoreSlackBytes = "reserved_model_core_slack_bytes"
    case reservedContextGrowthBytes = "reserved_context_growth_bytes"
    case reservedActivationAndWorkspaceBytes = "reserved_activation_and_workspace_bytes"
    case unseatedExpertEntitlementBytes = "unseated_expert_entitlement_bytes"
    case unexplainedHeadroomBytes = "unexplained_headroom_bytes"
    case ownerOverrunBytes = "owner_overrun_bytes"
    case unneededHeadroomBytes = "unneeded_headroom_bytes"
    case reservedSystemWiredCeilingBytes = "reserved_system_wired_ceiling_bytes"
    case reservedMlxBufferCacheBytes = "reserved_mlx_buffer_cache_bytes"
    case reservedNeuralEngineWiredBytes = "reserved_neural_engine_wired_bytes"
  }
}

/// Headroom owners scaled onto the popover's remaining-capacity width.
///
/// Occupied MLX bytes stay in the existing ownership bar. This split only
/// paints the unused remainder, so the headline active/ceiling number is
/// unchanged. Integer scaling keeps the colored segments summing to
/// `availableByteCount` instead of drifting from the occupancy bar.
struct MlxHeadroomSplit: Equatable {
  let unusedBudgetByteCount: UInt64
  let reservedContextGrowthByteCount: UInt64
  let reservedActivationByteCount: UInt64
  let reservedModelCoreSlackByteCount: UInt64
  let unexplainedHeadroomByteCount: UInt64
  let remainderByteCount: UInt64
  let ownerOverrunByteCount: UInt64
  let enginePublishedTheSplit: Bool

  static func undifferentiated(availableByteCount: UInt64) -> MlxHeadroomSplit {
    MlxHeadroomSplit(
      unusedBudgetByteCount: 0,
      reservedContextGrowthByteCount: 0,
      reservedActivationByteCount: 0,
      reservedModelCoreSlackByteCount: 0,
      unexplainedHeadroomByteCount: 0,
      remainderByteCount: availableByteCount,
      ownerOverrunByteCount: 0,
      enginePublishedTheSplit: false
    )
  }

  static func from(
    utilization: MlxMemoryCeilingUtilization?,
    availableByteCount: UInt64
  ) -> MlxHeadroomSplit {
    guard let utilization else {
      return .undifferentiated(availableByteCount: availableByteCount)
    }
    // Room nothing needs joins the "Unused" row: to a person both are
    // memory under the limit that is not in use and not promised to work
    // in progress. It once went to "Held for activations", where a 9B model
    // under a 36 GB limit showed 31 GB held that nothing was holding.
    // The system wired reserve and the `mlx_buffer_cache` room join that
    // row too. The overview already names the wired reserve on its own line.
    let weights = [
      utilization.unseatedExpertEntitlementBytes
        + (utilization.unneededHeadroomBytes ?? 0)
        + (utilization.reservedSystemWiredCeilingBytes ?? 0)
        + (utilization.reservedMlxBufferCacheBytes ?? 0)
        + (utilization.reservedNeuralEngineWiredBytes ?? 0),
      utilization.reservedContextGrowthBytes,
      utilization.reservedActivationAndWorkspaceBytes,
      utilization.reservedModelCoreSlackBytes,
      utilization.unexplainedHeadroomBytes,
    ]
    let allocated = allocateProportions(weights, onto: availableByteCount)
    let allocatedSum = allocated.reduce(0, +)
    return MlxHeadroomSplit(
      unusedBudgetByteCount: allocated[0],
      reservedContextGrowthByteCount: allocated[1],
      reservedActivationByteCount: allocated[2],
      reservedModelCoreSlackByteCount: allocated[3],
      unexplainedHeadroomByteCount: allocated[4],
      remainderByteCount: availableByteCount.saturatingSubtracting(allocatedSum),
      ownerOverrunByteCount: scaledOwnerOverrun(
        rawOwnerOverrunBytes: utilization.ownerOverrunBytes,
        rawOwnerWeightSum: weights.reduce(0, +),
        availableByteCount: availableByteCount
      ),
      enginePublishedTheSplit: true
    )
  }

  /// Scales the owner overrun by the same proportion the named owners are
  /// scaled onto the available-capacity width, so every legend row shares one
  /// unit scale (issue #643). The raw engine value is a deficit — headroom
  /// owners promised beyond what physically exists — and can exceed the whole
  /// ceiling; passing it through raw next to scaled rows produced impossible
  /// legend values. The scaled value stays within the available width because
  /// the raw overrun can never exceed the owner weight sum it is scaled by.
  /// It stays a legend-only row: when an overrun exists the owners' claims
  /// already fill the painted width, and a deficit is not capacity to paint.
  private static func scaledOwnerOverrun(
    rawOwnerOverrunBytes: UInt64,
    rawOwnerWeightSum: UInt64,
    availableByteCount: UInt64
  ) -> UInt64 {
    guard rawOwnerWeightSum > 0 else { return 0 }
    // Same expression form as allocateProportions so the overrun lands on
    // exactly the unit scale the other legend rows use, not an approximation
    // of it.
    return UInt64(
      (Double(rawOwnerOverrunBytes) / Double(rawOwnerWeightSum))
        * Double(availableByteCount)
    )
  }

  var paintedByteCount: UInt64 {
    unusedBudgetByteCount
      + reservedContextGrowthByteCount
      + reservedActivationByteCount
      + reservedModelCoreSlackByteCount
      + unexplainedHeadroomByteCount
      + remainderByteCount
  }
}

/// Distributes `total` across `weights` with integer proportions.
///
/// Remainder bytes go to the last positive weight so the painted bar never
/// undershoots the unused-capacity width by rounding.
func allocateProportions(_ weights: [UInt64], onto total: UInt64) -> [UInt64] {
  let weightSum = weights.reduce(0, +)
  guard weightSum > 0, total > 0 else {
    return Array(repeating: 0, count: weights.count)
  }
  var allocated = weights.map { weight in
    UInt64((Double(weight) / Double(weightSum)) * Double(total))
  }
  let allocatedSum = allocated.reduce(0, +)
  let roundingRemainder = total.saturatingSubtracting(allocatedSum)
  if roundingRemainder > 0, let lastPositiveIndex = allocated.lastIndex(where: { $0 > 0 }) {
    allocated[lastPositiveIndex] += roundingRemainder
  } else if roundingRemainder > 0, !allocated.isEmpty {
    allocated[allocated.count - 1] += roundingRemainder
  }
  return allocated
}
