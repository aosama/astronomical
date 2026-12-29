// Owns user-facing activity and progress interpretation for the status menu. Keeping presentation
// outside the wire document makes new server states reviewable without enlarging its decoder.

import Foundation

extension DaemonStatusDocument {
  // The worker drops the previous model before loading the next while the daemon still names it,
  // so every fact about "the model" below defers to the load rather than describe one that is gone.
  var isLoadingModel: Bool { modelLoadInFlight != nil }

  /// Concise active caller title shown under `Flight` while an inference
  /// request is running, or `nil` when idle (#3319).
  var activeClientRowTitle: String? { activeClient?.popoverLabel }

  var isActive: Bool {
    activity == "prompt_processing" || activity == "generation_preparation"
      || activity == "generating" || activity == "image_generation" || activity == "speaking"
      || activity == "transcribing" || activity == "ngram_database"
  }

  // Prompt-processing activity is published as soon as the request starts, before
  // the first PrefillProgress event arrives. Only a loaded model whose
  // astro_ssd_prompt_cache is active is restoring saved prompt blocks during that
  // window; other models (such as pure Neural Engine models, or when the
  // astro_ssd_prompt_cache is disabled) are preparing the prompt or encoding images.
  var isRestoringAstroSsdPromptCache: Bool {
    activity == "prompt_processing" && progress == nil && astroSsdPromptCache?.active == true
  }

  var isPreparingPrompt: Bool {
    activity == "prompt_processing" && progress == nil && !isRestoringAstroSsdPromptCache
  }

  // The status endpoint supplies request-elapsed time during prompt processing and phase-elapsed
  // time during generation, so only token progress can produce a meaningful token rate.
  var currentPhaseTokensPerSecond: Double? {
    guard let progress, progress.unit == .tokens, progress.completedUnitCount > 0,
      progress.elapsedMilliseconds > 0
    else {
      return nil
    }
    return Double(progress.completedUnitCount) / (Double(progress.elapsedMilliseconds) / 1_000)
  }

  var flightTitle: String {
    if let modelLoadInFlight { return modelLoadInFlight.flightTitle }
    guard isActive else { return "Standing by" }
    if activity == "generating" {
      if let currentPhaseTokensPerSecond {
        return String(format: "Generating · %.1f tok/s", currentPhaseTokensPerSecond)
      }
      return "Generating"
    }
    if activity == "image_generation", let progress {
      if progress.hasCompletedDenoising { return "Denoising complete" }
      return progress.phase == "denoising"
        ? "\(progress.imagePhaseTitle) · \(progress.completionPercentageTitle)"
        : progress.imagePhaseTitle
    }
    if activity == "generation_preparation" { return "Preparing generation…" }
    if activity == "speaking" { return "Reading text aloud" }
    if activity == "transcribing" { return "Transcribing audio" }
    if activity == "ngram_database" {
      let operationTitle = progress?.operation ?? "Updating N-gram memory"
      if let progress, progress.totalUnitCount > 0 {
        return "\(operationTitle) · \(progress.completionPercentageTitle)"
      }
      return operationTitle
    }
    if isRestoringAstroSsdPromptCache { return "Restoring prompt cache" }
    if isPreparingPrompt { return "Preparing prompt" }
    guard let progress else { return phaseTitle }
    guard let currentPhaseTokensPerSecond else {
      return "Prompt processing · \(progress.completionPercentageTitle)"
    }
    return "Prompt processing · \(progress.completionPercentageTitle) · \(Int(currentPhaseTokensPerSecond.rounded())) avg tok/s"
  }

  var phaseTitle: String {
    if let modelLoadInFlight { return modelLoadInFlight.phaseTitle }
    switch activity {
    case "generating": return "Generating"
    case "generation_preparation": return "Preparing generation"
    case "prompt_processing" where isRestoringAstroSsdPromptCache: return "Restoring prompt cache"
    case "prompt_processing" where isPreparingPrompt: return "Preparing prompt"
    case "prompt_processing": return "Prompt processing"
    case "speaking": return "Reading text aloud"
    case "transcribing": return "Transcribing audio"
    case "ngram_database": return progress?.operation ?? "Updating N-gram memory"
    case "image_generation":
      if let progress {
        return progress.imagePhaseTitle
      }
      return "Generating image"
    default:
      switch status {
      case "ready": return "Ready"
      case "loading": return "Starting"
      case "unloading": return "Unloading"
      default: return "Unavailable"
      }
    }
  }

  /// True when the worker is loading or compiling lazy buckets for the model
  /// that is already loaded (rather than swapping to a different model), so its
  /// disk size and residency stay accurate instead of reverting to "Being prepared".
  private var isPreparingSameLoadedModel: Bool {
    guard let readyModelIdentifier, let modelLoadInFlight else { return false }
    return modelLoadInFlight.modelIdentifier == readyModelIdentifier
  }

  var modelFootprintTitle: String {
    if isLoadingModel && !isPreparingSameLoadedModel { return "Being prepared" }
    if activity == "ngram_database" { return "N-gram GPU job active" }
    // The daemon owns this label so the menu and Observatory cannot drift.
    // An older daemon omits expert_placement. A loaded model then stays fully
    // in memory, and an unloaded one says no model is loaded.
    if let stockSentence = expertPlacement?.stockSentence, !stockSentence.isEmpty {
      return stockSentence
    }
    if readyModelIdentifier == nil {
      return "No model loaded"
    }
    return "All in RAM"
  }

  var modelDiskSizeTitle: String {
    if isLoadingModel && !isPreparingSameLoadedModel { return "Being prepared" }
    if let readyModelSizeBytes {
      return gigabyteText(byteCount: readyModelSizeBytes)
    }
    return "Not measured"
  }

  var progressTitle: String {
    if let modelLoadInFlight { return modelLoadInFlight.progressTitle }
    guard let progress else {
      if isRestoringAstroSsdPromptCache { return "Restoring prompt cache" }
      if isPreparingPrompt { return "Preparing prompt" }
      return "Standing by"
    }
    if progress.unit == .steps {
      if progress.phase == "ngram_database" {
        let detailText = progress.detail?.trimmingCharacters(in: .whitespacesAndNewlines)
        let baseDetail = (detailText?.isEmpty == false ? detailText! : (progress.operation ?? "Updating N-gram memory"))
        if progress.totalUnitCount > 0 {
          return "\(progress.completionPercentageTitle) · \(baseDetail)"
        }
        return baseDetail
      }
      guard progress.phase == "denoising" else { return progress.imagePhaseTitle }
      if progress.hasCompletedDenoising { return "Denoising complete" }
      return "\(progress.completionPercentageTitle) · \(progress.completedUnitCount) / \(progress.totalUnitCount) steps"
    }
    if progress.phase == "generation_preparation" { return "Preparing the first output" }
    if progress.phase == "generation" {
      let tokenCountTitle = "\(progress.completedUnitCount) / \(progress.totalUnitCount) tokens"
      // A request without an explicit output cap reports the endpoint's
      // default budget (65,535), which makes "x / y tokens" read as a
      // permanently near-zero bar; large budgets present as a plain count
      // and no bar.
      if progress.totalUnitCount >= 8_192 {
        return "\(progress.completedUnitCount) tokens"
      }
      return tokenCountTitle
    }
    // A prompt read one layer at a time has no finished tokens to count until its last layer, so
    // the title shows how far the layers have got and how long the prompt is.
    if progress.isCountedInLayers {
      return "\(progress.completionPercentageTitle) · \(progress.totalUnitCount) tokens"
    }
    let tokenCountTitle = "\(progress.completedUnitCount) / \(progress.totalUnitCount) tokens"
    return "\(progress.completionPercentageTitle) · \(tokenCountTitle)"
  }

  var elapsedTimeMetricTitle: String {
    if let modelLoadInFlight { return modelLoadInFlight.elapsedTimeMetricTitle }
    return progress?.unit == .steps || progress?.phase == "generation"
      || progress?.phase == "generation_preparation"
      ? "Elapsed" : "Elapsed / ETA"
  }

  var elapsedTimeTitle: String {
    if let modelLoadInFlight { return modelLoadInFlight.elapsedTimeTitle }
    if isRestoringAstroSsdPromptCache || isPreparingPrompt { return "Calculating" }
    guard let progress else { return "Not active" }
    let elapsedSeconds = Double(progress.elapsedMilliseconds) / 1_000
    guard progress.unit != .steps && progress.phase != "generation"
      && progress.phase != "generation_preparation"
    else {
      return String(format: "%.1f s", elapsedSeconds)
    }
    if progress.isCountedInLayers {
      let completionFraction = progress.completionFraction
      guard completionFraction > 0 else {
        return String(format: "%.1f s / Calculating", elapsedSeconds)
      }
      let estimatedRemainingSeconds = elapsedSeconds * (1 - completionFraction) / completionFraction
      return String(format: "%.1f s / %.1f s", elapsedSeconds, estimatedRemainingSeconds)
    }
    guard progress.completedUnitCount > 0 else {
      return String(format: "%.1f s / Calculating", elapsedSeconds)
    }
    let remainingTokenCount =
      progress.totalUnitCount > progress.completedUnitCount
      ? progress.totalUnitCount - progress.completedUnitCount : 0
    let estimatedRemainingSeconds =
      elapsedSeconds * Double(remainingTokenCount) / Double(progress.completedUnitCount)
    return String(format: "%.1f s / %.1f s", elapsedSeconds, estimatedRemainingSeconds)
  }

  /// Whether the popover draws its progress bar. It does when there is a
  /// completion fraction, and while idle, where an empty bar keeps the section
  /// readable. It does not during an unmeasured model load, an astro SSD prompt
  /// cache restore, a generation against the default budget, or an image phase
  /// other than denoising: the Flight and Progress rows describe those instead.
  var showsProgressBar: Bool {
    if let modelLoadInFlight { return modelLoadInFlight.hasDeterminateProgress }
    if isRestoringAstroSsdPromptCache || isPreparingPrompt { return false }
    guard let progress else { return true }
    // A generation against the endpoint's default budget has no meaningful
    // completion fraction; the popover shows no bar instead of ~0%.
    if progress.phase == "generation" && progress.totalUnitCount >= 8_192 {
      return false
    }
    if progress.phase == "ngram_database" {
      return progress.totalUnitCount > 0
    }
    return progress.unit != .steps || progress.phase == "denoising"
  }

  var progressCompletedUnitCount: UInt32 {
    if let modelLoadInFlight, modelLoadInFlight.hasDeterminateProgress,
      let completedUnits = modelLoadInFlight.completedUnits
    {
      return UInt32(max(0, completedUnits))
    }
    guard let progress else { return 0 }
    if progress.isCountedInLayers, let completedLayerCount = progress.completedLayerCount {
      return completedLayerCount
    }
    return progress.completedUnitCount
  }
  var progressTotalUnitCount: UInt32 {
    if let modelLoadInFlight, modelLoadInFlight.hasDeterminateProgress,
      let totalUnits = modelLoadInFlight.totalUnits
    {
      return UInt32(max(1, totalUnits))
    }
    guard let progress else { return 1 }
    if progress.isCountedInLayers, let totalLayerCount = progress.totalLayerCount {
      return max(1, totalLayerCount)
    }
    return max(1, progress.totalUnitCount)
  }

  /// How much of the progress bar's track to fill. A completed count past the
  /// total (the daemon can report the final token before the total settles)
  /// fills the track instead of overflowing it.
  var progressBarFillFraction: Double {
    usageBarFillFraction(Double(progressCompletedUnitCount) / Double(progressTotalUnitCount))
  }

  /// What VoiceOver reads for the bar. A capped generation's title is a token
  /// count ("27 / 512 tokens") with no percentage, so the bar carries it.
  var progressBarAccessibilityValue: String {
    "\(Int((progressBarFillFraction * 100).rounded(.down))) percent"
  }
}
