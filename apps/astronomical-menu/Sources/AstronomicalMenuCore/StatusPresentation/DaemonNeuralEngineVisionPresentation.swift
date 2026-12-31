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
}

struct NeuralEngineCardPresentation: Equatable {
  let statusBadge: String
  let isLiveActive: Bool
  let siliconRows: [SiliconEngineRow]
  let accessibilitySummary: String
  let thermalOffloadControl: NeuralEngineThermalOffloadControlPresentation?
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
      let activeThermalOffload =
        neuralEnginePrefill?.isThermalOffload == true ? neuralEnginePrefill : nil
      return visionNeuralEngineCardPresentation(
        vision: neuralEngineVision,
        thermalOffload: activeThermalOffload)
    }
    if let neuralEnginePrefill,
      neuralEnginePrefill.isEngaged || neuralEnginePrefill.isPreparing
        || neuralEnginePrefill.isThermalOffload
    {
      return prefillNeuralEngineCardPresentation(prefill: neuralEnginePrefill)
    }
    if showsNeuralEngineThermalOffloadToggle {
      return disabledThermalOffloadCardPresentation()
    }
    return nil
  }

  private func thermalOffloadControlPresentation(
    thermalOffload: NeuralEnginePrefill?
  ) -> NeuralEngineThermalOffloadControlPresentation? {
    guard showsNeuralEngineThermalOffloadToggle else { return nil }
    let isEnabled = isNeuralEngineThermalOffloadEnabled
    if isEnabled, let thermalOffload, thermalOffload.isThermalOffload {
      let layers = thermalOffload.layerCount ?? 0
      let flopsPercent = thermalOffload.prefillFlopsSharePercent ?? 0
      return NeuralEngineThermalOffloadControlPresentation(
        title: "Thermal offload (\(layers)L)",
        subtitle: "\(flopsPercent)% of prompt math on Neural Engine",
        isEnabled: true)
    }
    return NeuralEngineThermalOffloadControlPresentation(
      title: "Thermal offload",
      subtitle: isEnabled ? "Ready for next model load" : "Off · all text prefill on GPU",
      isEnabled: isEnabled)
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
      thermalOffloadControl: thermalOffloadControlPresentation(thermalOffload: nil))
  }

  private func visionNeuralEngineCardPresentation(
    vision: NeuralEngineVision,
    thermalOffload: NeuralEnginePrefill?
  ) -> NeuralEngineCardPresentation {
    let thermalLayers = thermalOffload?.layerCount ?? 0
    let thermalTokens = thermalOffload?.offloadedTokensCount ?? 0
    let thermalPredictMs = thermalOffload?.totalAnePredictMilliseconds ?? 0
    let thermalFlopsPercent = thermalOffload?.prefillFlopsSharePercent ?? 0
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
    } else if thermalOffload != nil {
      statusBadge =
        activity == "prompt_processing"
        ? "OFFLOAD · \(thermalLayers)L"
        : "\(vision.layerCount)L + \(thermalLayers)L"
    } else if thermalToggleOff {
      statusBadge = "GPU ONLY"
    } else {
      statusBadge = "\(vision.layerCount)L · \(vision.idleResidencyShortTitle.uppercased())"
    }

    let anePrimary: String
    let aneDetail: String
    if vision.isCompiling {
      if let activeBucket = vision.activeBucketPatches {
        anePrimary = "Compiling \(groupedPatchCount(activeBucket))p on ANE"
        aneDetail = "First-time setup · cached after"
      } else {
        anePrimary = "Compiling \(vision.layerCount)L Vision"
        aneDetail = "Building Neural Engine graph"
      }
    } else if vision.isEncoding, let activeBucket = vision.activeBucketPatches {
      anePrimary = "Encoding \(groupedPatchCount(activeBucket))p image"
      aneDetail = "\(vision.layerCount)L Vision on ANE · GPU stays free"
    } else if isEncodingImagesOnNeuralEngine {
      anePrimary = "Encoding image on ANE"
      aneDetail = "\(vision.layerCount)L Vision on ANE · GPU stays free"
    } else if thermalOffload != nil {
      anePrimary = "\(vision.layerCount)L Vision · \(thermalLayers)L Prompt"
      if activity == "prompt_processing" {
        aneDetail = "GPU rests on ANE tiles · \(vision.savedGpuMemoryShortTitle)"
      } else if thermalTokens > 0 {
        aneDetail =
          "\(groupedTokenCountText(thermalTokens)) tok · \(thermalPredictMs) ms · \(vision.savedGpuMemoryShortTitle)"
      } else if vision.imagesEncodedCount > 0, let lastMs = vision.lastEncodeMilliseconds {
        let imageNoun = vision.imagesEncodedCount == 1 ? "image" : "images"
        aneDetail =
          "\(vision.imagesEncodedCount) \(imageNoun) · \(lastMs) ms · \(vision.savedGpuMemoryShortTitle)"
      } else {
        aneDetail = "\(thermalFlopsPercent)% prompt math · \(vision.savedGpuMemoryShortTitle)"
      }
    } else if thermalToggleOff {
      anePrimary = "Prompt offload off"
      aneDetail = "\(vision.layerCount)L Vision ready (\(vision.savedGpuMemoryShortTitle))"
    } else {
      anePrimary = "\(vision.layerCount)L Vision"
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
        || (thermalOffload != nil && activity == "prompt_processing"),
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
      thermalOffloadControl: thermalOffloadControlPresentation(thermalOffload: thermalOffload))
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

    if prefill.isThermalOffload {
      let layerCount = prefill.layerCount ?? 0
      let tileTokens = prefill.tileTokenCount ?? 512
      let flopsPercent = prefill.prefillFlopsSharePercent ?? 0
      let offloadedTokens = prefill.offloadedTokensCount ?? 0
      let predictMs = prefill.totalAnePredictMilliseconds ?? 0
      let badge =
        activity == "prompt_processing"
        ? "OFFLOAD · \(layerCount)L"
        : "\(layerCount)L OFFLOAD"
      let aneDetail =
        offloadedTokens > 0
        ? "\(groupedTokenCountText(offloadedTokens)) tok · \(predictMs) ms · \(flopsPercent)% math"
        : "\(flopsPercent)% prompt math · \(tileTokens)t tiles"
      let gpuValue =
        activity == "prompt_processing"
        ? "Rests on ANE tiles"
        : defaultGpuRowValue()
      return NeuralEngineCardPresentation(
        statusBadge: badge,
        isLiveActive: activity == "prompt_processing",
        siliconRows: [
          SiliconEngineRow(
            kind: .neuralEngine,
            engineLabel: "Neural Engine",
            symbolName: "cpu.fill",
            primaryValue: "\(layerCount)L Mixer OUT",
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
          "\(layerCount)L Mixer OUT on Neural Engine, \(aneDetail). Apple GPU: \(gpuValue). Apple SSD: \(ssdValue).",
        thermalOffloadControl: thermalOffloadControlPresentation(thermalOffload: prefill))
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
