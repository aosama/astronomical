import Foundation
import os

private let maximumStatusRefreshErrorCharacterCount = 512
private let maximumWorkerPolicyConfirmationAttempts = 3
private let defaultWorkerPolicyConfirmationRetryDelay = Duration.milliseconds(100)

enum ControlActionFeedback: Equatable {
  case inProgress(String)
  case success(String)
  case failure(String)

  var message: String {
    switch self {
    case let .inProgress(message), let .success(message), let .failure(message): message
    }
  }

  var isFailure: Bool {
    if case .failure = self { return true }
    return false
  }

  var isInProgress: Bool {
    if case .inProgress = self { return true }
    return false
  }
}

@MainActor
final class TelemetryStore: ObservableObject {
  @Published private(set) var statusDocument = DaemonStatusDocument.unavailable
  @Published private(set) var systemTelemetrySnapshot = SystemTelemetrySnapshot.unavailable
  /// The popover's speed tiles, refreshed at most once a second (`SessionSpeedTilesHold`).
  @Published private(set) var sessionSpeedTiles = SessionSpeedTilesPresentation(
    statusDocument: .unavailable)
  @Published private(set) var controlActionFeedback: ControlActionFeedback?
  @Published private(set) var lastStatusRefreshErrorMessage: String?
  private var statusPollJournal = StatusPollJournal()
  private let statusPollLogger = Logger(subsystem: "dev.astronomical.app", category: "status-poll")
  @Published private(set) var hasDiscoveredModels = false
  @Published var editableMaximumMlxMemoryGigabytes: UInt64 = 0
  var onMenuBarPresentationChanged: ((MenuBarPresentation) -> Void)?

  /// Suspends the feedback-dismissal task for its delay. Production sleeps the
  /// real duration; tests inject a gate they release explicitly so assertions
  /// on transient feedback never race the dismissal window.
  typealias ControlActionFeedbackDismissalSleep = @Sendable (Duration) async -> Void

  private let daemonClient: any DaemonClient
  private let controlActionFeedbackDismissalDelay: Duration
  private let controlActionFeedbackDismissalSleep: ControlActionFeedbackDismissalSleep
  private let workerPolicyConfirmationRetryDelay: Duration
  private let systemTelemetrySampler = SystemTelemetrySampler()
  private let systemTelemetryClock = ContinuousClock()
  private var sessionSpeedTilesHold = SessionSpeedTilesHold()
  private var pollingTask: Task<Void, Never>?
  private var latestStatusRefreshTask: Task<DaemonStatusDocument, Never>?
  private var neuralEngineBannerPolicy = NeuralEngineBannerPolicy()
  private var engineDowntimePolicy = EngineDowntimePolicy()
  var onNeuralEngineBannerDue: ((NeuralEngineBanner) -> Void)?
  var onAvailableModelUpdatesChanged: (([DaemonStatusDocument.AvailableModelUpdateSummary]) -> Void)?
  private var latestStatusRefreshSequence = 0
  private var controlActionFeedbackDismissalTask: Task<Void, Never>?
  private var controlActionFeedbackGeneration = 0
  private var requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption: UInt64?
  private var popoverIsVisible = false
  private var lastSystemTelemetrySampleTime: ContinuousClock.Instant?

  init(
    daemonClient: any DaemonClient = LocalDaemonClient(),
    controlActionFeedbackDismissalDelay: Duration = .seconds(1),
    controlActionFeedbackDismissalSleep: ControlActionFeedbackDismissalSleep? = nil,
    workerPolicyConfirmationRetryDelay: Duration = defaultWorkerPolicyConfirmationRetryDelay
  ) {
    self.daemonClient = daemonClient
    self.controlActionFeedbackDismissalDelay = controlActionFeedbackDismissalDelay
    if let controlActionFeedbackDismissalSleep {
      self.controlActionFeedbackDismissalSleep = controlActionFeedbackDismissalSleep
    } else {
      self.controlActionFeedbackDismissalSleep = { delay in try? await Task.sleep(for: delay) }
    }
    self.workerPolicyConfirmationRetryDelay = workerPolicyConfirmationRetryDelay
  }

  func startPolling() {
    pollingTask?.cancel()
    pollingTask = Task { [weak self] in
      while !Task.isCancelled {
        await self?.refresh()
        let refreshInterval =
          self?.statusDocument.isActive == true
          ? Duration.milliseconds(250) : Duration.seconds(1)
        try? await Task.sleep(for: refreshInterval)
      }
    }
  }

  func stopPolling() {
    pollingTask?.cancel()
    pollingTask = nil
  }

  func refreshNow() { Task { await refresh() } }

  func setPopoverVisible(_ popoverIsVisible: Bool) {
    self.popoverIsVisible = popoverIsVisible
    if popoverIsVisible {
      updateSystemTelemetryIfDue(forceUpdate: true)
      // An opened popover shows the latest figures, never ones held from before it closed.
      updateSessionSpeedTiles(for: statusDocument, showsAtOnce: true)
    }
  }

  func reloadConfiguration() {
    Task { await performConfigurationReload() }
  }

  func updateMaximumMlxMemoryLimit() {
    Task { await performMaximumMlxMemoryLimitUpdate(editableMaximumMlxMemoryGigabytes) }
  }

  func restoreMacMaximumMlxMemoryLimit() {
    Task { await performMaximumMlxMemoryLimitUpdate(nil) }
  }

  func setMenuBarSetting(_ menuBarSwitch: MenuBarSwitch, isOn: Bool) {
    Task { await performMenuBarSettingUpdate(menuBarSwitch, isOn: isOn) }
  }

  func setNeuralEngineThermalOffloadEnabled(_ isEnabled: Bool) {
    setNeuralEnginePrefillMode(isEnabled ? "thermal_offload" : "off")
  }

  func setNeuralEnginePrefillMode(_ mode: String) {
    Task { await performNeuralEnginePrefillModeUpdate(mode) }
  }

  /// Saves the choice through the engine and reads it back, so the switch shows what is
  /// stored and never a choice that failed to save.
  func performMenuBarSettingUpdate(_ menuBarSwitch: MenuBarSwitch, isOn: Bool) async {
    do {
      try await daemonClient.updateMenuBarSetting(menuBarSwitch, isOn: isOn)
    } catch {
      presentControlActionFeedback(.failure(controlActionErrorMessage(error)))
    }
    await refresh()
  }

  /// Saves `chunking.neural_engine_prefill_mode` through the engine, surfacing whether it
  /// applied immediately or queued behind an active request.
  func performNeuralEngineThermalOffloadUpdate(_ isEnabled: Bool) async {
    await performNeuralEnginePrefillModeUpdate(isEnabled ? "thermal_offload" : "off")
  }

  func performNeuralEnginePrefillModeUpdate(_ mode: String) async {
    let progressMessage: String
    switch mode {
    case "concurrent_overlap":
      progressMessage = "Enabling Neural Engine concurrent overlap…"
    case "thermal_offload":
      progressMessage = "Enabling Neural Engine thermal offload…"
    default:
      progressMessage = "Turning off Neural Engine prefill…"
    }
    let feedbackGeneration = presentControlActionFeedback(.inProgress(progressMessage))
    do {
      let message = try await daemonClient.updateNeuralEnginePrefillMode(
        mode, modelIdentifier: statusDocument.readyModelIdentifier)
      guard controlActionFeedbackGeneration == feedbackGeneration else { return }
      presentControlActionFeedback(.success(message))
    } catch {
      guard controlActionFeedbackGeneration == feedbackGeneration else { return }
      presentControlActionFeedback(.failure(controlActionErrorMessage(error)))
    }
    await refresh()
  }

  func performMaximumMlxMemoryLimitUpdate(_ maximumMlxMemoryGigabytes: UInt64?) async {
    requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption = requestedMaximumMlxMemoryCeilingBytes(
      maximumMlxMemoryGigabytes)
    let memoryUpdateFeedbackGeneration = presentControlActionFeedback(
      .inProgress("Updating maximum model RAM…"))
    do {
      let updateMessage = try await daemonClient.updateMaximumMlxMemoryGigabytes(
        maximumMlxMemoryGigabytes)
      guard controlActionFeedbackGeneration == memoryUpdateFeedbackGeneration else { return }
      let successFeedbackGeneration = presentControlActionFeedback(.success(updateMessage))
      let refreshedStatusDocument = await refresh()
      guard controlActionFeedbackGeneration == successFeedbackGeneration else { return }
      editableMaximumMlxMemoryGigabytes = appliedMaximumMlxMemoryWholeGigabytes(
        for: refreshedStatusDocument)
    } catch {
      guard controlActionFeedbackGeneration == memoryUpdateFeedbackGeneration else { return }
      requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption = nil
      presentControlActionFeedback(.failure(controlActionErrorMessage(error)))
    }
  }

  func performConfigurationReload() async {
    requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption = nil
    let configurationReloadFeedbackGeneration = presentControlActionFeedback(
      .inProgress("Reloading configuration…"))
    do {
      let configurationReloadResult = try await daemonClient.reloadConfiguration()
      guard controlActionFeedbackGeneration == configurationReloadFeedbackGeneration else {
        return
      }
      if configurationReloadResult.candidateGeneration
        != configurationReloadResult.effectiveGeneration
      {
        await refresh()
        presentControlActionFeedback(
          configurationReloadResult.restApiRestartRequired == true
            ? .inProgress(configurationReloadResult.message)
            : .failure(configurationReloadResult.message))
        return
      }
      // A restart response proves the replacement worker acknowledged its startup policy, but
      // the menu must also observe that exact policy in a fresh status document. Otherwise a
      // poll racing with worker replacement could turn stale readiness into a false success.
      if configurationReloadResult.workerRestartCompleted {
        guard controlActionFeedbackGeneration == configurationReloadFeedbackGeneration else {
          return
        }
        let workerPolicyWasConfirmed = await workerPolicyIsConfirmed(
          configurationReloadResult.workerRuntimeFeatureConfiguration)
        guard controlActionFeedbackGeneration == configurationReloadFeedbackGeneration else {
          return
        }
        guard workerPolicyWasConfirmed else {
          presentControlActionFeedback(
            .failure("Worker restart completed, but its applied configuration was not confirmed")
          )
          return
        }
      }
      presentControlActionFeedback(.success(configurationReloadResult.message))
    } catch {
      guard controlActionFeedbackGeneration == configurationReloadFeedbackGeneration else {
        return
      }
      presentControlActionFeedback(.failure(controlActionErrorMessage(error)))
    }
    // Non-restart edits still refresh telemetry, while restart edits already refreshed above
    // before success feedback was allowed.
    await refresh()
  }

  private func workerPolicyIsConfirmed(
    _ acknowledgedWorkerPolicy: WorkerRuntimeFeatureConfiguration?
  ) async -> Bool {
    for confirmationAttempt in 1...maximumWorkerPolicyConfirmationAttempts {
      let refreshedStatusDocument = await refresh()
      if refreshedStatusDocument.workerRuntimeFeatureConfigurationApplied,
        refreshedStatusDocument.workerRuntimeFeatureConfiguration == acknowledgedWorkerPolicy
      {
        return true
      }
      guard confirmationAttempt < maximumWorkerPolicyConfirmationAttempts else { return false }
      do {
        try await Task.sleep(for: workerPolicyConfirmationRetryDelay)
      } catch {
        return false
      }
    }
    return false
  }

  func beginServerRestart() {
    requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption = nil
    presentControlActionFeedback(.inProgress("Restarting server…"))
  }

  func completeServerRestart(restartMessage: String) {
    requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption = nil
    presentControlActionFeedback(.success(restartMessage))
  }

  func failServerRestart(_ restartError: Error) {
    requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption = nil
    presentControlActionFeedback(.failure(controlActionErrorMessage(restartError)))
  }

  func failServerStartup(_ startupError: Error) {
    presentControlActionFeedback(.failure(controlActionErrorMessage(startupError)))
  }

  func completeServerStartup() {
    if case .failure = controlActionFeedback {
      controlActionFeedbackDismissalTask?.cancel()
      controlActionFeedbackDismissalTask = nil
      controlActionFeedback = nil
    }
  }

  @discardableResult
  func refresh() async -> DaemonStatusDocument {
    latestStatusRefreshSequence += 1
    let statusRefreshSequence = latestStatusRefreshSequence
    let precedingStatusRefreshTask = latestStatusRefreshTask
    let statusRefreshTask = Task { @MainActor [weak self] in
      if let precedingStatusRefreshTask { _ = await precedingStatusRefreshTask.value }
      guard let self else { return DaemonStatusDocument.unavailable }
      return await self.performStatusRefresh()
    }
    latestStatusRefreshTask = statusRefreshTask
    let refreshedStatusDocument = await statusRefreshTask.value
    if statusRefreshSequence == latestStatusRefreshSequence {
      latestStatusRefreshTask = nil
    }
    return refreshedStatusDocument
  }

  private func performStatusRefresh() async -> DaemonStatusDocument {
    let refreshResult: (statusDocument: DaemonStatusDocument, errorMessage: String?)
    do {
      refreshResult = (try await daemonClient.fetchStatus(), nil)
      hasDiscoveredModels = await daemonClient.modelsAreAvailable()
    } catch {
      // Polling must remain self-healing, while retaining enough bounded context to distinguish
      // contract drift from an ordinary stopped server during acceptance and support.
      refreshResult = (.unavailable, boundedStatusRefreshErrorMessage(error))
      hasDiscoveredModels = false
    }
    lastStatusRefreshErrorMessage = refreshResult.errorMessage
    apply(refreshResult.statusDocument)
    if systemTelemetrySamplingIsRequired(
      popoverIsVisible: popoverIsVisible,
      requestIsActive: refreshResult.statusDocument.isActive
    ) {
      updateSystemTelemetryIfDue(forceUpdate: false)
    }
    return refreshResult.statusDocument
  }

  private func updateSystemTelemetryIfDue(forceUpdate: Bool) {
    let currentSampleTime = systemTelemetryClock.now
    let elapsedSinceLastSample = lastSystemTelemetrySampleTime.map {
      $0.duration(to: currentSampleTime)
    }
    guard forceUpdate || systemTelemetrySampleIsDue(elapsedSinceLastSample: elapsedSinceLastSample)
    else { return }
    systemTelemetrySnapshot = systemTelemetrySampler.sample()
    lastSystemTelemetrySampleTime = currentSampleTime
  }

  private func updateSessionSpeedTiles(
    for latestStatusDocument: DaemonStatusDocument, showsAtOnce: Bool
  ) {
    let shownTiles = sessionSpeedTilesHold.presentation(
      for: SessionSpeedTilesPresentation(statusDocument: latestStatusDocument),
      at: systemTelemetryClock.now, showsAtOnce: showsAtOnce)
    if shownTiles != sessionSpeedTiles { sessionSpeedTiles = shownTiles }
  }

  private func apply(_ nextStatusDocument: DaemonStatusDocument) {
    let previouslyAppliedWholeGigabytes = appliedMaximumMlxMemoryWholeGigabytes(for: statusDocument)
    let previousAvailableModelUpdates = statusDocument.availableModelUpdates
    statusDocument = nextStatusDocument
    updateSessionSpeedTiles(for: nextStatusDocument, showsAtOnce: false)
    editableMaximumMlxMemoryGigabytes = maximumModelMemoryThumbAfterStatusPoll(
      chosenWholeGigabytes: editableMaximumMlxMemoryGigabytes,
      previouslyAppliedWholeGigabytes: previouslyAppliedWholeGigabytes,
      appliedWholeGigabytes: appliedMaximumMlxMemoryWholeGigabytes(for: nextStatusDocument),
      popoverIsVisible: popoverIsVisible)
    let engineIsDown = engineDowntimePolicy.engineIsDown(for: nextStatusDocument, at: Date())
    if let journalEntry = statusPollJournal.entry(
      statusDocument: nextStatusDocument, pollErrorMessage: lastStatusRefreshErrorMessage,
      engineIsDown: engineIsDown)
    {
      statusPollLogger.notice("\(journalEntry, privacy: .public)")
    }
    onMenuBarPresentationChanged?(
      MenuBarPresentation(statusDocument: nextStatusDocument, engineIsDown: engineIsDown))
    if let neuralEngineBanner = neuralEngineBannerPolicy.banner(
      for: nextStatusDocument, at: Date())
    {
      onNeuralEngineBannerDue?(neuralEngineBanner)
    }
    if nextStatusDocument.availableModelUpdates != previousAvailableModelUpdates {
      onAvailableModelUpdatesChanged?(nextStatusDocument.availableModelUpdates)
    }
    resolveMaximumMlxMemoryFeedbackIfReady()
  }

  @discardableResult
  private func presentControlActionFeedback(_ feedback: ControlActionFeedback) -> Int {
    controlActionFeedbackDismissalTask?.cancel()
    controlActionFeedbackDismissalTask = nil
    controlActionFeedbackGeneration += 1
    controlActionFeedback = feedback
    return controlActionFeedbackGeneration
  }

  private func resolveMaximumMlxMemoryFeedbackIfReady() {
    guard let requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption,
      statusDocument.status != "unavailable",
      case .success = controlActionFeedback
    else { return }

    if liveMlxMemoryCeilingAdoptedRequest(
      liveCeilingBytes: statusDocument.mlxMemoryCeilingBytes,
      requestedCeilingBytes: requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption,
      wiredResidencyBudgetBytes: statusDocument.wiredResidencyBudgetBytes
    ) {
      self.requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption = nil
      scheduleMaximumMlxMemoryFeedbackDismissal()
    } else if let mlxMemoryLimitError = statusDocument.mlxMemoryLimitError {
      self.requestedMaximumMlxMemoryCeilingBytesAwaitingAdoption = nil
      presentControlActionFeedback(.failure(mlxMemoryLimitError))
    }
  }

  private func scheduleMaximumMlxMemoryFeedbackDismissal() {
    let feedbackGeneration = controlActionFeedbackGeneration
    let controlActionFeedbackDismissalSleep = controlActionFeedbackDismissalSleep
    let dismissalDelay = controlActionFeedbackDismissalDelay
    controlActionFeedbackDismissalTask?.cancel()
    controlActionFeedbackDismissalTask = Task { [weak self] in
      await controlActionFeedbackDismissalSleep(dismissalDelay)
      guard let self, self.controlActionFeedbackGeneration == feedbackGeneration else { return }
      self.controlActionFeedback = nil
      self.controlActionFeedbackDismissalTask = nil
    }
  }

  private func requestedMaximumMlxMemoryCeilingBytes(
    _ maximumMlxMemoryGigabytes: UInt64?
  ) -> UInt64? {
    guard let maximumMlxMemoryGigabytes else {
      return statusDocument.machineMlxMemoryCeilingBytes
    }
    let (requestedMlxMemoryCeilingBytes, overflowOccurred) =
      maximumMlxMemoryGigabytes.multipliedReportingOverflow(by: 1_073_741_824)
    return overflowOccurred ? nil : requestedMlxMemoryCeilingBytes
  }

  var minimumWholeGigabytes: UInt64 {
    (statusDocument.minimumMlxMemoryCeilingBytes + 1_073_741_823) / 1_073_741_824
  }

  /// Largest whole-GB setting the engine serves unchanged; the slider never
  /// offers a value the engine would cap (issue #1282).
  var maximumWholeGigabytes: UInt64 {
    reachableMaximumMlxMemoryWholeGigabytes(for: statusDocument)
  }

  var maximumMlxMemoryControlPresentation: MaximumMlxMemoryControlPresentation {
    MaximumMlxMemoryControlPresentation(
      statusDocument: statusDocument,
      editableMaximumWholeGigabytes: editableMaximumMlxMemoryGigabytes
    )
  }


  private func controlActionErrorMessage(_ controlActionError: Error) -> String {
    if let localizedControlActionError = controlActionError as? LocalizedError,
      let localizedMessage = localizedControlActionError.errorDescription
    {
      return localizedMessage
    }
    return controlActionError.localizedDescription
  }

  private func boundedStatusRefreshErrorMessage(_ statusRefreshError: Error) -> String {
    let detailedErrorMessage: String
    switch statusRefreshError {
    case let DecodingError.keyNotFound(missingKey, context):
      detailedErrorMessage = decodingErrorMessage(
        kind: "Missing field", codingPath: context.codingPath + [missingKey])
    case let DecodingError.typeMismatch(_, context):
      detailedErrorMessage = decodingErrorMessage(
        kind: "Unexpected field type", codingPath: context.codingPath)
    case let DecodingError.valueNotFound(_, context):
      detailedErrorMessage = decodingErrorMessage(
        kind: "Missing field value", codingPath: context.codingPath)
    case let DecodingError.dataCorrupted(context):
      detailedErrorMessage = decodingErrorMessage(
        kind: context.debugDescription, codingPath: context.codingPath)
    default:
      detailedErrorMessage = controlActionErrorMessage(statusRefreshError)
    }
    return String(detailedErrorMessage.prefix(maximumStatusRefreshErrorCharacterCount))
  }

  private func decodingErrorMessage(kind: String, codingPath: [CodingKey]) -> String {
    let fieldPath = codingPath.map(\.stringValue).joined(separator: ".")
    return fieldPath.isEmpty ? kind : "\(kind) at \(fieldPath)"
  }
}
