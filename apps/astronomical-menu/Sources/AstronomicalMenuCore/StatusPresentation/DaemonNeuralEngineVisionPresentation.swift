// Pure presentation model for the menu bar popover's Apple Neural Engine and
// Tri-Silicon showcase card. Kept free of SwiftUI so every state (hybrid ANE
// vision, active bucket encoding, pure ANE, dual prefill, idle release) is
// directly unit-tested.

import Foundation

enum SiliconEngineKind: Equatable {
  case neuralEngine
  case gpu
  case storage
}

struct SiliconEngineChip: Equatable {
  let kind: SiliconEngineKind
  let engineLabel: String
  let symbolName: String
  let primaryValue: String
  let secondaryDetail: String
}

enum NeuralEngineBucketVisualState: Equatable {
  case standby
  case lastUsed
  case active
}

struct NeuralEngineBucketIndicator: Equatable {
  let patchCount: UInt32
  let shortLabel: String
  let visualState: NeuralEngineBucketVisualState
}

struct NeuralEngineCardPresentation: Equatable {
  let statusBadge: String
  let isLiveActive: Bool
  let siliconChips: [SiliconEngineChip]
  let bucketIndicators: [NeuralEngineBucketIndicator]
  let detailFootnote: String
}

extension DaemonStatusDocument.NeuralEngineVision {
  var isCompiling: Bool { state == "compiling" }
  var isEncoding: Bool { state == "encoding" }
  var isBusy: Bool { isCompiling || isEncoding }

  var savedGpuMemoryShortTitle: String {
    guard gpuMemorySavedBytes > 0 else { return "0 GB GPU" }
    return "-\(gigabyteValueText(byteCount: gpuMemorySavedBytes)) GPU"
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

  /// Presentation model for the popover's compact Apple Neural Engine &
  /// Tri-Silicon card, shown in both everyday and technical modes whenever an
  /// ANE-powered model is loaded. Returns `nil` for GPU-only models.
  var neuralEngineCardPresentation: NeuralEngineCardPresentation? {
    if let neuralEngineVision {
      return visionNeuralEngineCardPresentation(vision: neuralEngineVision)
    }
    if let neuralEnginePrefill, neuralEnginePrefill.isEngaged || neuralEnginePrefill.isPreparing {
      return prefillNeuralEngineCardPresentation(prefill: neuralEnginePrefill)
    }
    return nil
  }

  private func visionNeuralEngineCardPresentation(
    vision: NeuralEngineVision
  ) -> NeuralEngineCardPresentation {
    let statusBadge: String
    if vision.isCompiling {
      statusBadge = "COMPILING"
    } else if vision.isEncoding, let activeBucket = vision.activeBucketPatches {
      statusBadge = "ENCODING · \(groupedPatchCount(activeBucket))p"
    } else if isEncodingImagesOnNeuralEngine {
      statusBadge = "ENCODING"
    } else {
      statusBadge = "\(vision.layerCount)L · \(vision.idleResidencyShortTitle.uppercased())"
    }

    let aneDetail: String
    if vision.isEncoding {
      aneDetail = "GPU stays free"
    } else if vision.imagesEncodedCount > 0, let lastMs = vision.lastEncodeMilliseconds {
      aneDetail = "\(vision.imagesEncodedCount) img · \(lastMs) ms"
    } else {
      aneDetail = vision.savedGpuMemoryShortTitle
    }

    let gpuPrimary: String
    let gpuDetail: String
    if activity == "generating", let currentPhaseTokensPerSecond {
      gpuPrimary = "\(Int(currentPhaseTokensPerSecond.rounded())) tok/s"
      gpuDetail = "MLX Metal"
    } else if servingSession.averageGenerationTokensPerSecond > 0 {
      gpuPrimary = "\(Int(servingSession.averageGenerationTokensPerSecond.rounded())) tok/s"
      gpuDetail = "MLX Metal"
    } else {
      gpuPrimary = "MLX Metal"
      gpuDetail = "Language"
    }

    let ssdPrimary: String
    let ssdDetail: String
    let hasExpertsOnSsd =
      expertPlacement?.stockSentence?.localizedCaseInsensitiveContains("SSD") == true
      || expertMemoryMode == "paged"
    if hasExpertsOnSsd {
      ssdPrimary = "Streaming"
      ssdDetail = "Experts & prompt cache"
    } else if astroSsdPromptCache?.active == true {
      ssdPrimary = "Prompt cache"
      ssdDetail = "Active on SSD"
    } else {
      ssdPrimary = "NVMe SSD"
      ssdDetail = "Ready"
    }

    let bucketIndicators = vision.patchBuckets.map { patchCount in
      let visualState: NeuralEngineBucketVisualState
      if vision.isBusy && vision.activeBucketPatches == patchCount {
        visualState = .active
      } else if vision.lastBucketPatches == patchCount {
        visualState = .lastUsed
      } else {
        visualState = .standby
      }
      return NeuralEngineBucketIndicator(
        patchCount: patchCount,
        shortLabel: compactPatchBucketLabel(patchCount),
        visualState: visualState)
    }

    let detailFootnote: String
    if vision.isCompiling {
      detailFootnote = "Compiling \(vision.layerCount)-layer vision tower for Neural Engine…"
    } else if vision.isEncoding, let activeBucket = vision.activeBucketPatches {
      detailFootnote =
        "Running \(vision.layerCount)L ViT on ANE (\(groupedPatchCount(activeBucket))p) · GPU free"
    } else if vision.imagesEncodedCount > 0 {
      let imageNoun = vision.imagesEncodedCount == 1 ? "image" : "images"
      let lastMsText = vision.lastEncodeMilliseconds.map { "last \($0) ms" } ?? ""
      let parts = [
        "\(vision.imagesEncodedCount) \(imageNoun)",
        "\(groupedTokenCountText(vision.visualTokensEncodedCount)) vis tok",
        lastMsText,
        vision.idleResidencyShortTitle,
      ].filter { !$0.isEmpty }
      detailFootnote = parts.joined(separator: " · ")
    } else {
      detailFootnote =
        "\(vision.patchBuckets.count) buckets · \(vision.savedGpuMemoryShortTitle) · \(vision.idleResidencyShortTitle)"
    }

    return NeuralEngineCardPresentation(
      statusBadge: statusBadge,
      isLiveActive: isEncodingImagesOnNeuralEngine,
      siliconChips: [
        SiliconEngineChip(
          kind: .neuralEngine,
          engineLabel: "Neural Engine",
          symbolName: "cpu.fill",
          primaryValue: "\(vision.layerCount)L Vision",
          secondaryDetail: aneDetail),
        SiliconEngineChip(
          kind: .gpu,
          engineLabel: "Apple GPU",
          symbolName: "sparkles",
          primaryValue: gpuPrimary,
          secondaryDetail: gpuDetail),
        SiliconEngineChip(
          kind: .storage,
          engineLabel: "Apple SSD",
          symbolName: "internaldrive.fill",
          primaryValue: ssdPrimary,
          secondaryDetail: ssdDetail),
      ],
      bucketIndicators: bucketIndicators,
      detailFootnote: detailFootnote)
  }

  private func prefillNeuralEngineCardPresentation(
    prefill: NeuralEnginePrefill
  ) -> NeuralEngineCardPresentation {
    if prefill.isPreparing {
      let progressText =
        prefill.metricTitle(showsEstimate: !isActive) ?? "Preparing programs"
      return NeuralEngineCardPresentation(
        statusBadge: "PREPARING",
        isLiveActive: true,
        siliconChips: [
          SiliconEngineChip(
            kind: .neuralEngine,
            engineLabel: "Neural Engine",
            symbolName: "cpu.fill",
            primaryValue: "Preparing",
            secondaryDetail: "Prefill graphs"),
          SiliconEngineChip(
            kind: .gpu,
            engineLabel: "Apple GPU",
            symbolName: "sparkles",
            primaryValue: "Serving",
            secondaryDetail: "MLX Metal"),
          SiliconEngineChip(
            kind: .storage,
            engineLabel: "Apple SSD",
            symbolName: "internaldrive.fill",
            primaryValue: astroSsdPromptCache?.active == true ? "Prompt cache" : "NVMe SSD",
            secondaryDetail: "Storage"),
        ],
        bucketIndicators: [],
        detailFootnote: progressText)
    }

    if prefill.isPureNeuralEngine {
      return NeuralEngineCardPresentation(
        statusBadge: "100% ANE · 0% GPU",
        isLiveActive: isActive,
        siliconChips: [
          SiliconEngineChip(
            kind: .neuralEngine,
            engineLabel: "Neural Engine",
            symbolName: "cpu.fill",
            primaryValue: "Pure ANE",
            secondaryDetail: "100% compute"),
          SiliconEngineChip(
            kind: .gpu,
            engineLabel: "Apple GPU",
            symbolName: "sparkles",
            primaryValue: "0% GPU",
            secondaryDetail: "Completely free"),
          SiliconEngineChip(
            kind: .storage,
            engineLabel: "Apple SSD",
            symbolName: "internaldrive.fill",
            primaryValue: astroSsdPromptCache?.active == true ? "Prompt cache" : "NVMe SSD",
            secondaryDetail: "Storage"),
        ],
        bucketIndicators: [],
        detailFootnote: "Running entirely on Apple Neural Engine · GPU stays free")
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
      siliconChips: [
        SiliconEngineChip(
          kind: .neuralEngine,
          engineLabel: "Neural Engine",
          symbolName: "cpu.fill",
          primaryValue: "Dual Prefill",
          secondaryDetail: "Prompt offload"),
        SiliconEngineChip(
          kind: .gpu,
          engineLabel: "Apple GPU",
          symbolName: "sparkles",
          primaryValue: "MLX Metal",
          secondaryDetail: "Shared work"),
        SiliconEngineChip(
          kind: .storage,
          engineLabel: "Apple SSD",
          symbolName: "internaldrive.fill",
          primaryValue: astroSsdPromptCache?.active == true ? "Prompt cache" : "NVMe SSD",
          secondaryDetail: "Storage"),
      ],
      bucketIndicators: [],
      detailFootnote: "Apple Neural Engine accelerates long prompts beside the GPU")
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

private func groupedPatchCount(_ patchCount: UInt32) -> String {
  Int(patchCount).formatted(.number.grouping(.automatic).locale(Locale(identifier: "en_US")))
}
