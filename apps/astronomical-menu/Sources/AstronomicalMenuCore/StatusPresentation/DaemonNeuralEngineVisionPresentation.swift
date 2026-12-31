// Pure presentation model for the menu bar popover's Apple Neural Engine and
// Tri-Silicon showcase card. Kept free of SwiftUI so every state (hybrid ANE
// vision, thermal offload, active image encoding, pure ANE, dual prefill, off)
// is directly unit-tested without tiny multi-column truncation.

import Foundation

enum SiliconEngineKind: Equatable {
  case neuralEngine
  case gpu
  case storage
}

struct SiliconEngineRow: Equatable {
  let kind: SiliconEngineKind
  let engineLabel: String
  let symbolName: String
  let primaryValue: String
  let secondaryDetail: String?
}

struct NeuralEngineThermalOffloadControlPresentation: Equatable {
  let title: String
  let subtitle: String
  let isEnabled: Bool
  let selectedMode: String
  let supportsConcurrentOverlap: Bool

  init(
    title: String,
    subtitle: String,
    isEnabled: Bool,
    selectedMode: String? = nil,
    supportsConcurrentOverlap: Bool = false
  ) {
    self.title = title
    self.subtitle = subtitle
    self.isEnabled = isEnabled
    self.selectedMode = selectedMode ?? (isEnabled ? "thermal_offload" : "off")
    self.supportsConcurrentOverlap = supportsConcurrentOverlap
  }
}

struct NeuralEngineCardPresentation: Equatable {
  let statusBadge: String
  let isLiveActive: Bool
  let showsCompileProgressBar: Bool
  let siliconRows: [SiliconEngineRow]
  let accessibilitySummary: String
  let thermalOffloadControl: NeuralEngineThermalOffloadControlPresentation?

  init(
    statusBadge: String,
    isLiveActive: Bool,
    showsCompileProgressBar: Bool = false,
    siliconRows: [SiliconEngineRow],
    accessibilitySummary: String,
    thermalOffloadControl: NeuralEngineThermalOffloadControlPresentation?
  ) {
    self.statusBadge = statusBadge
    self.isLiveActive = isLiveActive
    self.showsCompileProgressBar = showsCompileProgressBar
    self.siliconRows = siliconRows
    self.accessibilitySummary = accessibilitySummary
    self.thermalOffloadControl = thermalOffloadControl
  }
}

extension DaemonStatusDocument.NeuralEngineVision {
  var isCompiling: Bool { state == "compiling" }
  var isEncoding: Bool { state == "encoding" }
  var isBusy: Bool { isCompiling || isEncoding }

  var savedGpuMemoryShortTitle: String {
    guard gpuMemorySavedBytes > 0 else { return "0 GB GPU" }
    return "−\(gigabyteValueText(byteCount: gpuMemorySavedBytes)) GPU"
  }

  var idleResidencyShortTitle: String {
    loadedBucketCount == 0 ? "0 MB idle" : "\(loadedBucketCount) loaded"
  }

  var averageEncodeMilliseconds: UInt64? {
    guard imagesEncodedCount > 0 else { return nil }
    return totalEncodeMilliseconds / imagesEncodedCount
  }
}

extension DaemonStatusDocument.NeuralEnginePrefill {
  /// Pure-ANE models (such as Bonsai-ANE) report `active` with no GPU
  /// speedup ratio because every chunk runs 100% on the Neural Engine.
  var isPureNeuralEngine: Bool {
    isEngaged && measuredSpeedPercent == nil
  }
}

extension DaemonStatusDocument {
  /// True when the loaded model is actively using the Apple Neural Engine
  /// for image vision encoding or cold vision compilation right now.
  var isEncodingImagesOnNeuralEngine: Bool {
    guard let neuralEngineVision else { return false }
    if neuralEngineVision.isBusy { return true }
    return activity == "prompt_processing" && progress?.phase == "encoding_images"
  }

  /// Presentation model for the popover's Apple Neural Engine & Tri-Silicon
  /// card, shown in both everyday and technical modes whenever an ANE-powered
  /// model is loaded. Returns `nil` for GPU-only models.
  var neuralEngineCardPresentation: NeuralEngineCardPresentation? {
    if let neuralEngineVision {
      let activeHybridPrefill =
        neuralEnginePrefill?.isHybridAnePrefill == true ? neuralEnginePrefill : nil
      return visionNeuralEngineCardPresentation(
        vision: neuralEngineVision,
        hybridPrefill: activeHybridPrefill)
    }
    if let neuralEnginePrefill,
      neuralEnginePrefill.isEngaged || neuralEnginePrefill.isPreparing
        || neuralEnginePrefill.isHybridAnePrefill
    {
      return prefillNeuralEngineCardPresentation(prefill: neuralEnginePrefill)
    }
    if showsNeuralEngineThermalOffloadToggle {
      return disabledThermalOffloadCardPresentation()
    }
    return nil
  }

  private func thermalOffloadControlPresentation(
    hybridPrefill: NeuralEnginePrefill?
  ) -> NeuralEngineThermalOffloadControlPresentation? {
    guard showsNeuralEngineThermalOffloadToggle else { return nil }
    let isEnabled = isNeuralEngineThermalOffloadEnabled
    let supportsOverlap = showsNeuralEngineConcurrentOverlapMode
    let selectedMode =
      supportsOverlap
      ? (neuralEnginePrefillMode == "concurrent_overlap"
        ? "concurrent_overlap"
        : (neuralEnginePrefillMode == "off" ? "off" : "thermal_offload"))
      : (isEnabled ? "thermal_offload" : "off")
    if isEnabled, let hybridPrefill, hybridPrefill.isConcurrentOverlap {
      let flopsPercent = hybridPrefill.prefillFlopsSharePercent ?? 0
      return NeuralEngineThermalOffloadControlPresentation(
        title: "Neural Engine prefill",
        subtitle: "\(flopsPercent)% prompt math in parallel with GPU",
        isEnabled: true,
        selectedMode: selectedMode,
        supportsConcurrentOverlap: supportsOverlap)
    }
    if isEnabled, let hybridPrefill, hybridPrefill.isThermalOffload {
      let flopsPercent = hybridPrefill.prefillFlopsSharePercent ?? 0
      let controlTitle = supportsOverlap ? "Neural Engine prefill" : "Thermal offload"
      return NeuralEngineThermalOffloadControlPresentation(
        title: controlTitle,
        subtitle: "\(flopsPercent)% of prompt math on Neural Engine",
        isEnabled: true,
        selectedMode: selectedMode,
        supportsConcurrentOverlap: supportsOverlap)
    }
    return NeuralEngineThermalOffloadControlPresentation(
      title: supportsOverlap ? "Neural Engine prefill" : "Thermal offload",
      subtitle: isEnabled ? "Ready for next model load" : "Off · all text prefill on GPU",
      isEnabled: isEnabled,
      selectedMode: selectedMode,
      supportsConcurrentOverlap: supportsOverlap)
  }

  private func gpuTokensPerSecondPrefix() -> String? {
    if activity == "generating", let currentPhaseTokensPerSecond {
      return "\(Int(currentPhaseTokensPerSecond.rounded())) tok/s"
    }
    if servingSession.averageGenerationTokensPerSecond > 0 {
      return "\(Int(servingSession.averageGenerationTokensPerSecond.rounded())) tok/s"
    }
    return nil
  }

  private func defaultGpuRowValue(fallbackSuffix: String = "MLX Metal") -> String {
    if let speedPrefix = gpuTokensPerSecondPrefix() {
      return "\(speedPrefix) · \(fallbackSuffix)"
    }
    return fallbackSuffix == "MLX Metal" ? "MLX Metal · Language" : "MLX Metal · \(fallbackSuffix)"
  }

  private func defaultSsdRowValue() -> String {
    let hasExpertsOnSsd =
      expertPlacement?.stockSentence?.localizedCaseInsensitiveContains("SSD") == true
      || expertMemoryMode == "paged"
    if hasExpertsOnSsd {
      return "Streaming experts & cache"
    }
    if astroSsdPromptCache?.active == true {
      return "Prompt cache active"
    }
    return "NVMe SSD ready"
  }

  private func disabledThermalOffloadCardPresentation() -> NeuralEngineCardPresentation {
    let gpuValue = defaultGpuRowValue(fallbackSuffix: "All text prefill")
    let ssdValue = defaultSsdRowValue()
    return NeuralEngineCardPresentation(
      statusBadge: "GPU ONLY",
      isLiveActive: false,
      siliconRows: [
        SiliconEngineRow(
          kind: .neuralEngine,
          engineLabel: "Neural Engine",
          symbolName: "cpu.fill",
          primaryValue: "Prompt offload off",
          secondaryDetail: "Toggle below to resume on ANE"),
        SiliconEngineRow(
          kind: .gpu,
          engineLabel: "Apple GPU",
          symbolName: "sparkles",
          primaryValue: gpuValue,
          secondaryDetail: nil),
        SiliconEngineRow(
          kind: .storage,
          engineLabel: "Apple SSD",
          symbolName: "internaldrive.fill",
          primaryValue: ssdValue,
          secondaryDetail: nil),
      ],
      accessibilitySummary:
        "Neural Engine prompt offload is off. Apple GPU: \(gpuValue). Apple SSD: \(ssdValue).",
      thermalOffloadControl: thermalOffloadControlPresentation(hybridPrefill: nil))
  }

  private func visionNeuralEngineCardPresentation(
    vision: NeuralEngineVision,
    hybridPrefill: NeuralEnginePrefill?
  ) -> NeuralEngineCardPresentation {
    let prefillTokens = hybridPrefill?.offloadedTokensCount ?? 0
    let prefillPredictMs = hybridPrefill?.totalAnePredictMilliseconds ?? 0
    let prefillFlopsPercent = hybridPrefill?.prefillFlopsSharePercent ?? 0
    let isOverlap = hybridPrefill?.isConcurrentOverlap == true
    let thermalToggleOff =
      showsNeuralEngineThermalOffloadToggle && !isNeuralEngineThermalOffloadEnabled

    let statusBadge: String
    if vision.isCompiling {
      if let activeBucket = vision.activeBucketPatches {
        statusBadge = "COMPILING · \(compactPatchBucketLabel(activeBucket))"
      } else {
        statusBadge = "COMPILING"
      }
    } else if vision.isEncoding, let activeBucket = vision.activeBucketPatches {
      statusBadge = "ENCODING · \(compactPatchBucketLabel(activeBucket))"
    } else if isEncodingImagesOnNeuralEngine {
      statusBadge = "ENCODING"
    } else if hybridPrefill != nil {
      if activity == "prompt_processing" {
        statusBadge = isOverlap ? "OVERLAP · LIVE" : "OFFLOAD · LIVE"
      } else {
        statusBadge = isOverlap ? "VISION + OVERLAP" : "VISION + PROMPT"
      }
    } else if thermalToggleOff {
      statusBadge = "GPU ONLY"
    } else {
      statusBadge = "VISION · \(vision.idleResidencyShortTitle.uppercased())"
    }

    let anePrimary: String
    let aneDetail: String
    if vision.isCompiling {
      if let activeBucket = vision.activeBucketPatches {
        anePrimary = "Compiling \(groupedPatchCount(activeBucket))p on ANE"
        aneDetail = "First-time setup · cached after"
      } else {
        anePrimary = "Compiling Vision"
        aneDetail = "Building Neural Engine graph"
      }
    } else if vision.isEncoding, let activeBucket = vision.activeBucketPatches {
      anePrimary = "Encoding \(groupedPatchCount(activeBucket))p image"
      aneDetail = "Vision on ANE · GPU stays free"
    } else if isEncodingImagesOnNeuralEngine {
      anePrimary = "Encoding image on ANE"
      aneDetail = "Vision on ANE · GPU stays free"
    } else if hybridPrefill != nil {
      anePrimary =
        isOverlap
        ? "Vision · Prompt overlap"
        : "Vision · Prompt offload"
      if activity == "prompt_processing" {
        aneDetail =
          isOverlap
          ? "Running alongside GPU · \(vision.savedGpuMemoryShortTitle)"
          : "GPU rests on ANE tiles · \(vision.savedGpuMemoryShortTitle)"
      } else if prefillTokens > 0 {
        aneDetail =
          "\(groupedTokenCountText(prefillTokens)) tok · \(prefillPredictMs) ms · \(vision.savedGpuMemoryShortTitle)"
      } else if vision.imagesEncodedCount > 0, let lastMs = vision.lastEncodeMilliseconds {
        let imageNoun = vision.imagesEncodedCount == 1 ? "image" : "images"
        aneDetail =
          "\(vision.imagesEncodedCount) \(imageNoun) · \(lastMs) ms · \(vision.savedGpuMemoryShortTitle)"
      } else if isOverlap {
        aneDetail = "\(prefillFlopsPercent)% concurrent · \(vision.savedGpuMemoryShortTitle)"
      } else {
        aneDetail = "\(prefillFlopsPercent)% prompt math · \(vision.savedGpuMemoryShortTitle)"
      }
    } else if thermalToggleOff {
      anePrimary = "Prompt offload off"
      aneDetail = "Vision ready (\(vision.savedGpuMemoryShortTitle))"
    } else {
      anePrimary = "Vision"
      if vision.imagesEncodedCount > 0, let lastMs = vision.lastEncodeMilliseconds {
        let imageNoun = vision.imagesEncodedCount == 1 ? "image" : "images"
        aneDetail =
          "\(vision.imagesEncodedCount) \(imageNoun) · \(lastMs) ms · \(vision.idleResidencyShortTitle)"
      } else {
        aneDetail = "\(vision.savedGpuMemoryShortTitle) · \(vision.idleResidencyShortTitle)"
      }
    }

    let gpuValue: String
    if isEncodingImagesOnNeuralEngine {
      gpuValue = vision.isCompiling ? "Free during ANE compile" : "Free during vision pass"
    } else if thermalToggleOff {
      gpuValue = defaultGpuRowValue(fallbackSuffix: "All text prefill")
    } else {
      gpuValue = defaultGpuRowValue()
    }
    let ssdValue = defaultSsdRowValue()

    return NeuralEngineCardPresentation(
      statusBadge: statusBadge,
      isLiveActive: isEncodingImagesOnNeuralEngine
        || (hybridPrefill != nil && activity == "prompt_processing"),
      showsCompileProgressBar: vision.isCompiling,
      siliconRows: [
        SiliconEngineRow(
          kind: .neuralEngine,
          engineLabel: "Neural Engine",
          symbolName: "cpu.fill",
          primaryValue: anePrimary,
          secondaryDetail: aneDetail),
        SiliconEngineRow(
          kind: .gpu,
          engineLabel: "Apple GPU",
          symbolName: "sparkles",
          primaryValue: gpuValue,
          secondaryDetail: nil),
        SiliconEngineRow(
          kind: .storage,
          engineLabel: "Apple SSD",
          symbolName: "internaldrive.fill",
          primaryValue: ssdValue,
          secondaryDetail: nil),
      ],
      accessibilitySummary:
        "\(anePrimary), \(aneDetail). Apple GPU: \(gpuValue). Apple SSD: \(ssdValue).",
      thermalOffloadControl: thermalOffloadControlPresentation(hybridPrefill: hybridPrefill))
  }

  private func prefillNeuralEngineCardPresentation(
    prefill: NeuralEnginePrefill
  ) -> NeuralEngineCardPresentation {
    let ssdValue = defaultSsdRowValue()
    if prefill.isPreparing {
      let progressText =
        prefill.metricTitle(showsEstimate: !isActive) ?? "Preparing programs"
      return NeuralEngineCardPresentation(
        statusBadge: "PREPARING",
        isLiveActive: true,
        showsCompileProgressBar: true,
        siliconRows: [
          SiliconEngineRow(
            kind: .neuralEngine,
            engineLabel: "Neural Engine",
            symbolName: "cpu.fill",
            primaryValue: "Preparing graphs",
            secondaryDetail: progressText),
          SiliconEngineRow(
            kind: .gpu,
            engineLabel: "Apple GPU",
            symbolName: "sparkles",
            primaryValue: "Serving · MLX Metal",
            secondaryDetail: nil),
          SiliconEngineRow(
            kind: .storage,
            engineLabel: "Apple SSD",
            symbolName: "internaldrive.fill",
            primaryValue: ssdValue,
            secondaryDetail: nil),
        ],
        accessibilitySummary: "\(progressText). Serving on MLX Metal. Apple SSD: \(ssdValue).",
        thermalOffloadControl: nil)
    }

    if prefill.isHybridAnePrefill {
      let tileTokens = prefill.tileTokenCount ?? 512
      let flopsPercent = prefill.prefillFlopsSharePercent ?? 0
      let offloadedTokens = prefill.offloadedTokensCount ?? 0
      let predictMs = prefill.totalAnePredictMilliseconds ?? 0
      let isOverlap = prefill.isConcurrentOverlap
      let primaryTitle = isOverlap ? "Prompt overlap" : "Thermal offload"
      let badge: String
      if activity == "prompt_processing" {
        badge = isOverlap ? "OVERLAP · LIVE" : "OFFLOAD · LIVE"
      } else {
        badge = isOverlap ? "OVERLAP" : "THERMAL OFFLOAD"
      }
      let aneDetail: String
      if offloadedTokens > 0 {
        aneDetail =
          isOverlap
          ? "\(groupedTokenCountText(offloadedTokens)) tok · \(predictMs) ms · \(flopsPercent)% overlap"
          : "\(groupedTokenCountText(offloadedTokens)) tok · \(predictMs) ms · \(flopsPercent)% math"
      } else if isOverlap {
        aneDetail = "\(flopsPercent)% concurrent · \(tileTokens)t tiles"
      } else {
        aneDetail = "\(flopsPercent)% prompt math · \(tileTokens)t tiles"
      }
      let gpuValue: String
      if activity == "prompt_processing" {
        gpuValue = isOverlap ? "Parallel with ANE" : "Rests on ANE tiles"
      } else {
        gpuValue = defaultGpuRowValue()
      }
      return NeuralEngineCardPresentation(
        statusBadge: badge,
        isLiveActive: activity == "prompt_processing",
        siliconRows: [
          SiliconEngineRow(
            kind: .neuralEngine,
            engineLabel: "Neural Engine",
            symbolName: "cpu.fill",
            primaryValue: primaryTitle,
            secondaryDetail: aneDetail),
          SiliconEngineRow(
            kind: .gpu,
            engineLabel: "Apple GPU",
            symbolName: "sparkles",
            primaryValue: gpuValue,
            secondaryDetail: nil),
          SiliconEngineRow(
            kind: .storage,
            engineLabel: "Apple SSD",
            symbolName: "internaldrive.fill",
            primaryValue: ssdValue,
            secondaryDetail: nil),
        ],
        accessibilitySummary:
          "\(primaryTitle) on Neural Engine, \(aneDetail). Apple GPU: \(gpuValue). Apple SSD: \(ssdValue).",
        thermalOffloadControl: thermalOffloadControlPresentation(hybridPrefill: prefill))
    }

    if prefill.isPureNeuralEngine {
      return NeuralEngineCardPresentation(
        statusBadge: "100% ANE",
        isLiveActive: isActive,
        siliconRows: [
          SiliconEngineRow(
            kind: .neuralEngine,
            engineLabel: "Neural Engine",
            symbolName: "cpu.fill",
            primaryValue: "Pure Neural Engine",
            secondaryDetail: "100% compute on ANE"),
          SiliconEngineRow(
            kind: .gpu,
            engineLabel: "Apple GPU",
            symbolName: "sparkles",
            primaryValue: "0% GPU · Completely free",
            secondaryDetail: nil),
          SiliconEngineRow(
            kind: .storage,
            engineLabel: "Apple SSD",
            symbolName: "internaldrive.fill",
            primaryValue: ssdValue,
            secondaryDetail: nil),
        ],
        accessibilitySummary:
          "Running 100% on Apple Neural Engine with 0% GPU use. Apple SSD: \(ssdValue).",
        thermalOffloadControl: nil)
    }

    let speedBadge: String
    if let measuredSpeedPercent = prefill.measuredSpeedPercent {
      speedBadge = String(format: "ENGAGED · %.2f×", Double(measuredSpeedPercent) / 100)
    } else {
      speedBadge = "ENGAGED"
    }
    return NeuralEngineCardPresentation(
      statusBadge: speedBadge,
      isLiveActive: activity == "prompt_processing",
      siliconRows: [
        SiliconEngineRow(
          kind: .neuralEngine,
          engineLabel: "Neural Engine",
          symbolName: "cpu.fill",
          primaryValue: "Dual Prefill",
          secondaryDetail: "Accelerates long prompts"),
        SiliconEngineRow(
          kind: .gpu,
          engineLabel: "Apple GPU",
          symbolName: "sparkles",
          primaryValue: "MLX Metal · Shared work",
          secondaryDetail: nil),
        SiliconEngineRow(
          kind: .storage,
          engineLabel: "Apple SSD",
          symbolName: "internaldrive.fill",
          primaryValue: ssdValue,
          secondaryDetail: nil),
      ],
      accessibilitySummary:
        "Apple Neural Engine dual prefill engaged alongside MLX Metal. Apple SSD: \(ssdValue).",
      thermalOffloadControl: nil)
  }
}

func compactPatchBucketLabel(_ patchCount: UInt32) -> String {
  if patchCount >= 1_000 {
    let thousands = Double(patchCount) / 1_000.0
    if patchCount.isMultiple(of: 1_000) {
      return "\(patchCount / 1_000)K"
    }
    let roundedTenths = (thousands * 10).rounded() / 10
    if roundedTenths.truncatingRemainder(dividingBy: 1) == 0 {
      return "\(Int(roundedTenths))K"
    }
    return String(format: "%.1fK", roundedTenths)
  }
  return "\(patchCount)"
}

func groupedPatchCount(_ patchCount: UInt32) -> String {
  Int(patchCount).formatted(.number.grouping(.automatic).locale(Locale(identifier: "en_US")))
}
