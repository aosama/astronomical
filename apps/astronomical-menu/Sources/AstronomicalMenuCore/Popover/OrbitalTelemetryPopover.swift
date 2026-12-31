import AppKit
import SwiftUI

enum PopoverTypography {
  static let bodyPointSize = NSFont.preferredFont(forTextStyle: .body).pointSize + 1
  static let captionPointSize = NSFont.preferredFont(forTextStyle: .caption1).pointSize + 1
  static let headlinePointSize = NSFont.preferredFont(forTextStyle: .headline).pointSize + 1

  static let body = Font.system(size: bodyPointSize)
  static let monospacedBody = Font.system(size: bodyPointSize, design: .monospaced)
  static let boldCaption = Font.system(size: captionPointSize, weight: .bold)
  static let semiboldCaption = Font.system(size: captionPointSize, weight: .semibold)
  static let headline = Font.system(size: headlinePointSize, weight: .semibold)
}

enum PopoverLayout {
  static let width: CGFloat = 390
  static let edgePadding: CGFloat = 16
  /// The width rows lay out in, which contract tests measure against.
  static let contentWidth: CGFloat = width - 2 * edgePadding
}

/// Where this build reads its configuration and which port its engine serves.
///
/// Built as a plain string and shown verbatim: SwiftUI formats an integer
/// interpolated into `Text` as a quantity, which showed port 6732 as "6,732".
func configurationLocationTitle(_ applicationIdentity: ApplicationIdentity) -> String {
  "Config: \(applicationIdentity.expectedConfigurationFile) · Port \(applicationIdentity.daemonPort)"
}

struct OrbitalTelemetryPopover: View {
  @Environment(\.colorScheme) private var colorScheme
  @ObservedObject var telemetryStore: TelemetryStore
  @ObservedObject var updateNoticeStore: UpdateNoticeStore
  let applicationIdentity: ApplicationIdentity
  let openObservatory: () -> Void
  let openDownloadModels: () -> Void
  let openChat: () -> Void
  let reloadConfiguration: () -> Void
  let restartServer: () -> Void
  let updateCheckSupported: Bool
  /// Opens the main app's updater. The overflow menu's "Check for Updates…"
  /// and the row about an available version both lead there.
  let checkForUpdates: () -> Void
  /// Opens the main app's model-update permission prompt when a newer model
  /// version is available on Hugging Face.
  let openModelUpdates: () -> Void
  let terminalCommandSupported: Bool
  let installTerminalCommand: () -> Void
  let removeTerminalCommand: () -> Void
  let revealConfiguration: () -> Void
  let showSettings: () -> Void
  let quitApplication: () -> Void

  // The popover is one vertical stack. Each section below is a view builder
  // rather than a nested container, so the stack still spaces every row
  // individually and the layout is the same as one long body.
  var body: some View {
    let statusDocument = telemetryStore.statusDocument
    VStack(alignment: .leading, spacing: 10) {
      PopoverModelHeader(applicationIdentity: applicationIdentity, statusDocument: statusDocument)
      HStack(alignment: .top, spacing: 16) {
        summaryMetric("Size on disk", statusDocument.modelDiskSizeTitle)
        residencySummary(statusDocument)
      }
      if let neuralEngineCard = statusDocument.neuralEngineCardPresentation {
        PopoverNeuralEngineCard(
          presentation: neuralEngineCard,
          onToggleThermalOffload: statusDocument.status == "unavailable"
            ? nil
            : { isEnabled in
              telemetryStore.setNeuralEngineThermalOffloadEnabled(isEnabled)
            },
          onSelectPrefillMode: statusDocument.status == "unavailable"
            ? nil
            : { selectedMode in
              telemetryStore.setNeuralEnginePrefillMode(selectedMode)
            })
      }
      notices(statusDocument)
      Divider()
      activityRows(statusDocument)
      Divider()
      SessionSpeedTiles(tilesPresentation: telemetryStore.sessionSpeedTiles)
      Divider()
      // Everyday rows answer "what is it doing and how much memory"; the technical rows answer
      // a developer's questions and appear only when the person asks for them in Settings.
      if statusDocument.menuBarShowsTechnicalDetails {
        resourceRows(statusDocument)
      } else {
        EverydayMemoryRow(statusDocument: statusDocument)
        MaximumModelMemorySlider(telemetryStore: telemetryStore, statusDocument: statusDocument)
      }
      controlFeedbackRows(statusDocument)
      if statusDocument.menuBarShowsTechnicalDetails {
        Divider()
        buildIdentityRows(statusDocument)
      }
      footer(statusDocument)
    }
    .font(PopoverTypography.body)
    .padding(PopoverLayout.edgePadding).frame(width: PopoverLayout.width).background(
      orbitalTelemetryBackgroundColor(colorScheme: colorScheme)
    )
  }

  @ViewBuilder
  private func notices(_ statusDocument: DaemonStatusDocument) -> some View {
    if statusDocument.status == "unavailable",
      let statusRefreshErrorMessage = telemetryStore.lastStatusRefreshErrorMessage
    {
      StatusRefreshErrorView(message: statusRefreshErrorMessage)
    }
    if let availableUpdate = updateNoticeStore.availableUpdate {
      UpdateAvailableRow(availableUpdate: availableUpdate, openUpdater: checkForUpdates)
    }
    if !statusDocument.availableModelUpdates.isEmpty {
      ModelUpdateAvailableRow(
        availableModelUpdates: statusDocument.availableModelUpdates,
        openModelUpdates: openModelUpdates)
    }
  }

  @ViewBuilder
  private func activityRows(_ statusDocument: DaemonStatusDocument) -> some View {
    metricRow("Flight", statusDocument.flightTitle)
    if let activeClientRowTitle = statusDocument.activeClientRowTitle {
      metricRow("Client", activeClientRowTitle)
    }
    if statusDocument.externalApiPaused {
      Text("External API paused")
        .font(.caption)
        .foregroundStyle(.orange)
    }
    PopoverProgressRow(statusDocument: statusDocument)
    metricRow(statusDocument.elapsedTimeMetricTitle, statusDocument.elapsedTimeTitle)
    if statusDocument.menuBarShowsTechnicalDetails,
      let neuralEngineTitle = statusDocument.neuralEnginePrefill?.metricTitle(
      showsEstimate: !statusDocument.isActive)
    {
      metricRow("Neural Engine", neuralEngineTitle)
      if let neuralEngineReason = statusDocument.neuralEnginePrefill?.unavailableReasonTitle {
        Text(neuralEngineReason)
          .font(.caption)
          .foregroundStyle(.secondary)
          .fixedSize(horizontal: false, vertical: true)
      }
    }
  }

  @ViewBuilder
  private func resourceRows(_ statusDocument: DaemonStatusDocument) -> some View {
    GPUUtilizationBar(
      gpuUtilizationPercentage: telemetryStore.systemTelemetrySnapshot.gpuUtilizationPercentage
    )
    MemoryPressureIndicator(
      memoryPressureTitle: telemetryStore.systemTelemetrySnapshot.memoryPressureTitle
    )
    MlxMemoryBreakdownBar(
      activeByteCount: statusDocument.mlxMemoryActiveBytes,
      limitByteCount: statusDocument.mlxMemoryCeilingBytes,
      breakdown: statusDocument.mlxMemoryBreakdown,
      headroomSplit: statusDocument.mlxHeadroomSplit,
      sourceTitle: statusDocument.mlxMemorySourceTitle
    )
    MaximumModelMemorySlider(telemetryStore: telemetryStore, statusDocument: statusDocument)
    PromptReuseBar(
      reusedFraction: statusDocument.sessionPromptReuseFraction,
      percentageTitle: statusDocument.sessionPromptReusePercentageTitle,
      breakdownTitle: statusDocument.sessionPromptReuseBreakdownTitle
    )
  }

  @ViewBuilder
  private func controlFeedbackRows(_ statusDocument: DaemonStatusDocument) -> some View {
    if let controlActionFeedback = telemetryStore.controlActionFeedback {
      Text(controlActionFeedback.message)
        .font(.caption)
        // A success only confirms what the person just did, so it reads as quiet text like
        // progress; red is kept for a change that did not happen.
        .foregroundStyle(controlActionFeedback.isFailure ? .red : .secondary)
        .accessibilityLabel("Server control: \(controlActionFeedback.message)")
    }
    if let discoveryDiagnostic = statusDocument.configuration?.modelDiscoveryDiagnostics?.first {
      VStack(alignment: .leading, spacing: 6) {
        Text(discoveryDiagnostic.message)
          .font(.caption)
          .foregroundStyle(.orange)
        Button("Reveal config", action: revealConfiguration)
      }
      .accessibilityElement(children: .combine)
      .accessibilityLabel("Model discovery warning. \(discoveryDiagnostic.message)")
    }
  }

  private func buildIdentityRows(_ statusDocument: DaemonStatusDocument) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      if let serverApplication = statusDocument.application {
        Text(serverApplication.buildTitle)
          .font(.caption.monospaced())
      } else {
        Text(applicationIdentity.buildTitle)
          .font(.caption.monospaced())
      }
      if let serverIdentity = statusDocument.application,
        serverIdentity.version != applicationIdentity.version
          || serverIdentity.commit != applicationIdentity.commit
      {
        Text("App bundle: \(applicationIdentity.buildTitle)")
          .font(.caption)
          .foregroundStyle(.orange)
      }
      Text(verbatim: configurationLocationTitle(applicationIdentity))
        .font(.caption)
        .foregroundStyle(.secondary)
    }
  }

  @ViewBuilder
  private func footer(_ statusDocument: DaemonStatusDocument) -> some View {
    let footerPresentation = PopoverFooterPresentation(
      statusDocument: statusDocument, hasDiscoveredModels: telemetryStore.hasDiscoveredModels)
    if footerPresentation.offersModelDownload {
      Button(action: openDownloadModels) {
        Label("Download a model", systemImage: "arrow.down.circle").frame(maxWidth: .infinity)
      }
      .buttonStyle(.borderedProminent)
      .tint(AstronomicalBrandPalette.accentColor)
    }
    HStack(spacing: 8) {
      chatButton(carriesAccent: footerPresentation.chatCarriesAccent)
      // The ⋯ menu carries Restart at all times.
      if footerPresentation.offersRestartInPlaceOfObservatory {
        Button("Restart server", action: restartServer)
      } else {
        Button(action: openObservatory) { Label("Observatory", systemImage: "safari") }
      }
      Spacer()
      Menu {
        // The main app owns the updater; this asks it for a check, so the
        // menu bar keeps the one update control people reach for here.
        if updateCheckSupported {
          Button("Check for Updates…", action: checkForUpdates)
          Divider()
        }
        if terminalCommandSupported {
          Button("Install “astronomical” command in terminal…", action: installTerminalCommand)
          Button("Remove “astronomical” terminal command…", action: removeTerminalCommand)
          Divider()
        }
        // The same stored value as the switch on Observatory's Settings page: it is saved in
        // config.json through the engine, so it cannot be changed while the engine is stopped.
        Toggle(
          "Show progress and speed in menu bar",
          isOn: menuBarSettingBinding(.progressAndSpeed, statusDocument.menuBarShowsProgressAndSpeed)
        )
        .disabled(statusDocument.status == "unavailable")
        Toggle(
          "Show technical details",
          isOn: menuBarSettingBinding(.technicalDetails, statusDocument.menuBarShowsTechnicalDetails)
        )
        .disabled(statusDocument.status == "unavailable")
        if statusDocument.showsNeuralEngineConcurrentOverlapMode {
          Menu("Neural Engine prefill") {
            Picker(
              "Neural Engine prefill",
              selection: neuralEnginePrefillModeBinding(statusDocument.neuralEnginePrefillMode)
            ) {
              Text("Off (GPU only)").tag("off")
              Text("Thermal offload (cooler GPU)").tag("thermal_offload")
              Text("Concurrent overlap (faster prefill)").tag("concurrent_overlap")
            }
          }
          .disabled(statusDocument.status == "unavailable")
        } else {
          Toggle(
            "Neural Engine thermal offload",
            isOn: neuralEngineThermalOffloadBinding(statusDocument.isNeuralEngineThermalOffloadEnabled)
          )
          .disabled(statusDocument.status == "unavailable")
        }
        Divider()
        if statusDocument.menuBarShowsTechnicalDetails {
          Button("Reload config", action: reloadConfiguration)
        }
        Button("Restart server", action: restartServer)
        // Automatic checks, the update channel and Launch at Login live
        // in the main app's menu: they are settings of the main app, which
        // owns the updater and registers this agent at login.
        Button("Settings…", action: showSettings)
        Button("Reveal config", action: revealConfiguration)
        Button("Quit Astronomical", action: quitApplication)
      } label: {
        Image(systemName: "ellipsis.circle")
      }
      .menuStyle(.borderlessButton)
    }
  }

  private func menuBarSettingBinding(_ menuBarSwitch: MenuBarSwitch, _ isOn: Bool) -> Binding<Bool> {
    Binding(
      get: { isOn },
      set: { requestedIsOn in telemetryStore.setMenuBarSetting(menuBarSwitch, isOn: requestedIsOn) })
  }

  private func neuralEngineThermalOffloadBinding(_ isEnabled: Bool) -> Binding<Bool> {
    Binding(
      get: { isEnabled },
      set: { requestedIsEnabled in
        telemetryStore.setNeuralEngineThermalOffloadEnabled(requestedIsEnabled)
      })
  }

  private func neuralEnginePrefillModeBinding(_ currentMode: String) -> Binding<String> {
    Binding(
      get: { currentMode },
      set: { requestedMode in
        telemetryStore.setNeuralEnginePrefillMode(requestedMode)
      })
  }

  @ViewBuilder
  private func chatButton(carriesAccent: Bool) -> some View {
    let chatLabel = Label("Chat", systemImage: "bubble.left.and.bubble.right")
    if carriesAccent {
      Button(action: openChat) { chatLabel }
        .buttonStyle(.borderedProminent)
        .tint(AstronomicalBrandPalette.accentColor)
    } else {
      Button(action: openChat) { chatLabel }
    }
  }

  private func metricRow(_ metricLabel: String, _ metricText: String) -> some View {
    PopoverMetricRow(metricLabel: metricLabel, metricText: metricText)
  }

  private func summaryMetric(_ metricLabel: String, _ metricText: String) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(metricLabel).font(.caption).foregroundStyle(.secondary)
      Text(metricText).font(PopoverTypography.monospacedBody).lineLimit(1)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }

  private func residencySummary(_ statusDocument: DaemonStatusDocument) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text("Residency").font(.caption).foregroundStyle(.secondary)
      // The daemon keeps these labels short enough for one line of this
      // half-width cell; the scale factor only covers an unexpected label
      // (or a larger system font), so the row never wraps.
      // Width arithmetic: the popover is 390pt wide; minus 32pt padding and
      // 16pt column spacing leaves about 171pt per cell. The monospaced body
      // is the system body size + 1 (about 14pt), about 8.4pt per character,
      // so about 20 characters fit and the daemon keeps labels to 18.
      Text(statusDocument.modelFootprintTitle)
        .font(PopoverTypography.monospacedBody)
        .lineLimit(1)
        .minimumScaleFactor(0.75)
      // The daemon's reply sentence ("Experts are being served from RAM.")
      // is left to Observatory: it wrapped to two more lines here and the
      // popover is already long, while the label above says the same thing.
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}

func orbitalTelemetryBackgroundColor(colorScheme: ColorScheme) -> Color {
  if colorScheme == .dark {
    return Color(.sRGB, red: 24 / 255, green: 25 / 255, blue: 25 / 255, opacity: 1)
  }
  return Color(nsColor: .windowBackgroundColor)
}

struct GPUUtilizationBar: View {
  let gpuUtilizationPercentage: Double?

  // Statements are not allowed in a ViewBuilder block, so the optional-to-
  // zero fallback lives beside the view instead of inside its body.
  private var observedUtilizationFraction: Double {
    if let gpuUtilizationPercentage {
      return gpuUtilizationPercentage / 100
    }
    return 0
  }

  var body: some View {
    VStack(spacing: 5) {
      HStack {
        Text("GPU utilization").foregroundStyle(.secondary)
        Spacer()
        if let gpuUtilizationPercentage {
          Text("\(Int(gpuUtilizationPercentage.rounded()))%")
            .font(PopoverTypography.monospacedBody)
        } else {
          Text("Unavailable")
            .font(PopoverTypography.monospacedBody)
        }
      }
      HorizontalUsageBar(
        usageFraction: usageBarFillFraction(observedUtilizationFraction),
        fillColor: .green
      )
    }
    .accessibilityElement(children: .combine)
  }
}

struct MemoryPressureIndicator: View {
  let memoryPressureTitle: SystemMemoryPressureTitle

  var body: some View {
    HStack {
      Text("Memory pressure").foregroundStyle(.secondary)
      Spacer()
      Text(memoryPressureTitle.rawValue)
        .font(PopoverTypography.monospacedBody)
        .foregroundStyle(memoryPressureTitle.tintColor)
    }
    .accessibilityElement(children: .combine)
    .accessibilityLabel("macOS memory pressure: \(memoryPressureTitle.rawValue)")
  }
}

extension SystemMemoryPressureTitle {
  var tintColor: Color {
    switch self {
    case .normal: return .green
    case .warning: return .orange
    case .critical: return .red
    case .unavailable: return .secondary
    }
  }
}

struct PromptReuseBar: View {
  let reusedFraction: Double
  let percentageTitle: String
  let breakdownTitle: String

  var body: some View {
    VStack(spacing: 5) {
      HStack {
        Text("Cache efficacy").foregroundStyle(.secondary)
        Spacer()
        Text(percentageTitle).font(PopoverTypography.monospacedBody)
      }
      HorizontalUsageBar(usageFraction: usageBarFillFraction(reusedFraction), fillColor: AstronomicalBrandPalette.accentColor)
      HStack {
        Text("Target work").foregroundStyle(.secondary)
        Spacer()
        Text(breakdownTitle).font(PopoverTypography.monospacedBody)
      }
    }
    .accessibilityElement(children: .combine)
  }
}

/// Fill fraction for a usage bar's track. Out-of-range and NaN inputs clamp to
/// the track so a fill can never render outside its capsule.
func usageBarFillFraction(_ fraction: Double) -> Double {
  if fraction.isNaN { return 0 }
  return min(1, max(0, fraction))
}

struct HorizontalUsageBar: View {
  let usageFraction: Double
  let fillColor: Color

  var body: some View {
    GeometryReader { geometry in
      ZStack(alignment: .leading) {
        Capsule().fill(.secondary.opacity(0.18))
        Capsule().fill(fillColor).frame(width: geometry.size.width * usageBarFillFraction(usageFraction))
      }
    }
    .frame(height: 7)
  }
}
