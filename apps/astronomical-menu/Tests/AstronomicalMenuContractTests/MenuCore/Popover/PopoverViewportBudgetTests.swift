import AppKit
import SwiftUI
import XCTest

@testable import AstronomicalMenuCore

private final class StaticPopoverDaemonClient: DaemonClient, @unchecked Sendable {
  private let statusDocument: DaemonStatusDocument

  init(statusDocument: DaemonStatusDocument) {
    self.statusDocument = statusDocument
  }

  func fetchStatus() async throws -> DaemonStatusDocument { statusDocument }
  func reloadConfiguration() async throws -> ConfigurationReloadResult {
    ConfigurationReloadResult(message: "Config reloaded")
  }
  func requestShutdown() async throws {}
  func healthIsAvailable() async -> Bool { true }
}

@MainActor
final class PopoverViewportBudgetTests: XCTestCase {
  // MARK: - Positive, negative, and boundary tests for viewport height policy

  func test_should_reserve_vertical_margin_below_visible_screen_height() {
    XCTAssertEqual(
      popoverMaximumHeight(visibleScreenHeight: 982),
      982 - PopoverViewportPolicy.screenVerticalMargin
    )
    XCTAssertEqual(
      popoverMaximumHeight(visibleScreenHeight: 840.7),
      floor(840.7 - PopoverViewportPolicy.screenVerticalMargin)
    )
  }

  func test_should_clamp_to_minimum_height_on_short_displays() {
    XCTAssertEqual(
      popoverMaximumHeight(visibleScreenHeight: 300),
      PopoverViewportPolicy.minimumMaximumHeight
    )
    XCTAssertEqual(
      popoverMaximumHeight(visibleScreenHeight: 1),
      PopoverViewportPolicy.minimumMaximumHeight
    )
  }

  func test_should_use_fallback_height_when_screen_height_is_missing_or_invalid() {
    XCTAssertEqual(
      popoverMaximumHeight(visibleScreenHeight: nil),
      PopoverViewportPolicy.fallbackMaximumHeight
    )
    XCTAssertEqual(
      popoverMaximumHeight(visibleScreenHeight: 0),
      PopoverViewportPolicy.fallbackMaximumHeight
    )
    XCTAssertEqual(
      popoverMaximumHeight(visibleScreenHeight: -420),
      PopoverViewportPolicy.fallbackMaximumHeight
    )
    XCTAssertEqual(
      popoverMaximumHeight(visibleScreenHeight: .nan),
      PopoverViewportPolicy.fallbackMaximumHeight
    )
    XCTAssertEqual(
      popoverMaximumHeight(visibleScreenHeight: .infinity),
      PopoverViewportPolicy.fallbackMaximumHeight
    )
  }

  func test_should_hug_natural_body_height_without_scrolling_when_content_fits() {
    let allocation = popoverScrollableBodyAllocation(
      naturalBodyHeight: 420,
      pinnedHeaderHeight: 68,
      pinnedFooterHeight: 56,
      maximumPopoverHeight: 860
    )
    XCTAssertFalse(allocation.isScrollable)
    XCTAssertEqual(allocation.resolvedHeight, 420)
    XCTAssertEqual(allocation.maximumHeight, 736)
  }

  func test_should_clamp_body_height_and_enable_scrolling_when_expanded_content_overflows() {
    let allocation = popoverScrollableBodyAllocation(
      naturalBodyHeight: 1080,
      pinnedHeaderHeight: 72,
      pinnedFooterHeight: 58,
      maximumPopoverHeight: 800
    )
    XCTAssertTrue(allocation.isScrollable)
    XCTAssertEqual(allocation.maximumHeight, 670)
    XCTAssertEqual(allocation.resolvedHeight, 670)
  }

  func test_should_keep_minimum_scrollable_body_height_even_when_chrome_exhausts_budget() {
    let allocation = popoverScrollableBodyAllocation(
      naturalBodyHeight: 900,
      pinnedHeaderHeight: 200,
      pinnedFooterHeight: 200,
      maximumPopoverHeight: 360
    )
    XCTAssertTrue(allocation.isScrollable)
    XCTAssertEqual(allocation.maximumHeight, PopoverViewportPolicy.minimumScrollableBodyHeight)
    XCTAssertEqual(allocation.resolvedHeight, PopoverViewportPolicy.minimumScrollableBodyHeight)
  }

  func test_should_leave_resolved_height_unconstrained_until_first_measurement_pass() {
    let allocation = popoverScrollableBodyAllocation(
      naturalBodyHeight: 0,
      pinnedHeaderHeight: 0,
      pinnedFooterHeight: 0,
      maximumPopoverHeight: 800
    )
    XCTAssertFalse(allocation.isScrollable)
    XCTAssertNil(allocation.resolvedHeight)
    XCTAssertEqual(
      allocation.maximumHeight,
      800 - PopoverViewportPolicy.estimatedPinnedHeaderHeight
        - PopoverViewportPolicy.estimatedPinnedFooterHeight
    )
  }

  // MARK: - AppKit NSHostingView layout contracts

  private func makeExpandedTechnicalStatusDocument() throws -> DaemonStatusDocument {
    let visionSection: [String: Any] = [
      "layer_count": 27,
      "weight_encoding": "fp16",
      "patch_buckets": [256, 576, 1024, 2304, 4096],
      "gpu_memory_saved_bytes": 893_142_496,
      "state": "ready",
      "loaded_bucket_count": 1,
      "images_encoded_count": 2,
      "visual_tokens_encoded_count": 1024,
      "total_encode_ms": 620,
    ]
    let payload: [String: Any] = [
      "status": "ready",
      "activity": "prompt_processing",
      "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
      "model_size_bytes": 33_970_000_000,
      "expert_memory_mode": "40 layers in RAM",
      "mlx_memory_active_bytes": 26_091_926_323,
      "mlx_memory_ceiling_bytes": 39_191_576_576,
      "mlx_memory_source": "idle_sample",
      "mlx_memory_breakdown": [
        "expert_payload_bytes": 19_456_202_178,
        "model_core_payload_bytes": 3_027_951_943,
        "runtime_work_bytes": 1_181_116_006,
        "context_state_payload_bytes": 2_426_656_194,
        "available_bytes": 13_099_650_253,
      ],
      "mlx_headroom_split": [
        "reserved_context_growth_bytes": 0,
        "reserved_activation_bytes": 0,
        "reserved_model_core_slack_bytes": 418_759_311,
        "unused_budget_bytes": 12_680_890_942,
        "owner_overrun_bytes": 386_547_056,
      ],
      "menu_bar_shows_progress_and_speed": true,
      "menu_bar_shows_technical_details": true,
      "astro_ssd_prompt_cache": ["active": true],
      "neural_engine_prefill": ["state": "active", "offloaded_prompt_tokens": 126_464],
      "neural_engine_vision": visionSection,
      "progress": [
        "phase": "prompt_processing",
        "processed_tokens": 75_776,
        "total_tokens": 100_115,
        "elapsed_ms": 80_400,
      ],
      "active_client": [
        "activity_id": 11,
        "verified_process": [
          "pid": 78878,
          "process_name": "opencode",
          "executable_name": "opencode",
          "executable_path": "/usr/local/bin/opencode",
        ],
        "user_agent": "opencode/1.0",
        "transport": "http_loopback",
        "endpoint": "/v1/chat/completions",
        "model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "elapsed_ms": 80_400,
      ],
      "serving_session": [
        "completed_requests": 26,
        "active_requests": 1,
        "average_prompt_tokens_per_second": 1853.0,
        "average_generation_tokens_per_second": 93.0,
        "prompt_tokens_reused": 40_000,
        "prompt_tokens_evaluated": 60_000,
      ],
    ]
    let encodedPayload = try JSONSerialization.data(withJSONObject: payload)
    return try JSONDecoder().decode(DaemonStatusDocument.self, from: encodedPayload)
  }

  private func makeCompactEverydayStatusDocument() throws -> DaemonStatusDocument {
    let statusJSON = """
      {
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "Ornith-9B",
        "model_size_bytes": 5400000000,
        "expert_memory_mode": "All layers in RAM",
        "mlx_memory_active_bytes": 5800000000,
        "mlx_memory_ceiling_bytes": 38654705664,
        "menu_bar_shows_progress_and_speed": true,
        "menu_bar_shows_technical_details": false,
        "serving_session": {
          "completed_requests": 3,
          "active_requests": 0,
          "average_prompt_tokens_per_second": 1400.0,
          "average_generation_tokens_per_second": 85.0
        }
      }
      """
    return try JSONDecoder().decode(DaemonStatusDocument.self, from: Data(statusJSON.utf8))
  }

  private func makePopover(
    statusDocument: DaemonStatusDocument,
    viewportBudget: PopoverViewportBudget
  ) async -> OrbitalTelemetryPopover {
    let telemetryStore = TelemetryStore(
      daemonClient: StaticPopoverDaemonClient(statusDocument: statusDocument))
    _ = await telemetryStore.refresh()
    let updateNoticeStore = UpdateNoticeStore(
      installedBuildNumber: 2213,
      settingsReader: StubUpdateSettingsReader(checksAutomatically: false),
      feedFetcher: StubUpdateFeedFetcher(feedText: nil),
      operatingSystemVersion: OperatingSystemVersion(
        majorVersion: 14, minorVersion: 0, patchVersion: 0))
    return OrbitalTelemetryPopover(
      telemetryStore: telemetryStore,
      updateNoticeStore: updateNoticeStore,
      viewportBudget: viewportBudget,
      applicationIdentity: testApplicationIdentity(channel: .development),
      openObservatory: {},
      openDownloadModels: {},
      openChat: {},
      reloadConfiguration: {},
      restartServer: {},
      updateCheckSupported: true,
      checkForUpdates: {},
      openModelUpdates: {},
      terminalCommandSupported: true,
      installTerminalCommand: {},
      removeTerminalCommand: {},
      revealConfiguration: {},
      showSettings: {},
      quitApplication: {}
    )
  }

  private func measureRenderedPopoverHeight(_ popover: OrbitalTelemetryPopover) -> CGFloat {
    let hostingView = NSHostingView(rootView: popover)
    let window = NSWindow(
      contentRect: NSRect(x: 0, y: 0, width: PopoverLayout.width, height: 1200),
      styleMask: [.borderless],
      backing: .buffered,
      defer: false
    )
    window.contentView = hostingView
    // Pump two layout passes so SwiftUI PreferenceKeys propagate measured
    // section heights back to the popover before reading fittingSize.
    for _ in 0..<3 {
      hostingView.layoutSubtreeIfNeeded()
      RunLoop.main.run(until: Date().addingTimeInterval(0.02))
    }
    return hostingView.fittingSize.height
  }

  func test_should_cap_expanded_technical_popover_height_within_display_budget() async throws {
    let shortDisplayHeight: CGFloat = 760
    let viewportBudget = PopoverViewportBudget(visibleScreenHeight: shortDisplayHeight)
    let popover = await makePopover(
      statusDocument: try makeExpandedTechnicalStatusDocument(),
      viewportBudget: viewportBudget
    )

    let renderedHeight = measureRenderedPopoverHeight(popover)

    XCTAssertGreaterThan(renderedHeight, 300)
    XCTAssertLessThanOrEqual(
      renderedHeight,
      viewportBudget.maximumHeight + 1.0,
      "Expanded technical-details popover overflowed display budget (\(viewportBudget.maximumHeight)pt)"
    )
  }

  func test_should_not_stretch_compact_everyday_popover_to_tall_display_budget() async throws {
    let tallDisplayHeight: CGFloat = 1200
    let viewportBudget = PopoverViewportBudget(visibleScreenHeight: tallDisplayHeight)
    let popover = await makePopover(
      statusDocument: try makeCompactEverydayStatusDocument(),
      viewportBudget: viewportBudget
    )

    let renderedHeight = measureRenderedPopoverHeight(popover)

    XCTAssertGreaterThan(renderedHeight, 250)
    XCTAssertLessThan(
      renderedHeight,
      viewportBudget.maximumHeight - 150,
      "Compact everyday popover should hug its natural content height instead of stretching to screen height"
    )
  }

  func test_should_shrink_popover_height_when_technical_details_are_turned_off() async throws {
    let laptopDisplayHeight: CGFloat = 900
    let viewportBudget = PopoverViewportBudget(visibleScreenHeight: laptopDisplayHeight)
    let expandedPopover = await makePopover(
      statusDocument: try makeExpandedTechnicalStatusDocument(),
      viewportBudget: viewportBudget
    )
    let compactPopover = await makePopover(
      statusDocument: try makeCompactEverydayStatusDocument(),
      viewportBudget: viewportBudget
    )

    let expandedHeight = measureRenderedPopoverHeight(expandedPopover)
    let compactHeight = measureRenderedPopoverHeight(compactPopover)

    XCTAssertLessThanOrEqual(expandedHeight, viewportBudget.maximumHeight + 1.0)
    XCTAssertLessThan(
      compactHeight,
      expandedHeight - 100,
      "Turning off technical details must shrink the popover well below the clamped technical height"
    )
  }
}
