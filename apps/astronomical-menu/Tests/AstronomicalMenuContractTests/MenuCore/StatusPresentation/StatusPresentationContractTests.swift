import AppKit
import SwiftUI
import XCTest

@testable import AstronomicalMenuCore

final class StatusPresentationContractTests: XCTestCase {
  func test_should_clamp_the_utilization_bar_fill_fraction_to_the_track() {
    // A fill wider than its track renders outside the capsule as a solid bar;
    // every usage bar must clamp the fraction before sizing its fill.
    XCTAssertEqual(usageBarFillFraction(0), 0)
    XCTAssertEqual(usageBarFillFraction(0.5), 0.5)
    XCTAssertEqual(usageBarFillFraction(1), 1)
    XCTAssertEqual(usageBarFillFraction(1.2), 1)
    XCTAssertEqual(usageBarFillFraction(.infinity), 1)
    XCTAssertEqual(usageBarFillFraction(-3), 0)
    XCTAssertEqual(usageBarFillFraction(.nan), 0)
  }

  func test_should_present_target_astro_ssd_prompt_cache_reuse() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"idle","serving_session":{"completed_request_count":2,"total_prompt_token_count":90000,"total_reused_prompt_token_count":0,"target_prompt_work_token_count":10000,"target_reused_prompt_work_token_count":8000,"average_prefill_tok_per_second":1000,"average_generation_tok_per_second":20}}
        """.utf8)
    )

    XCTAssertEqual(statusDocument.sessionPromptReusePercentageTitle, "80%")
    XCTAssertEqual(statusDocument.sessionPromptReuseFraction, 0.8, accuracy: 0.0001)
    XCTAssertEqual(statusDocument.sessionPromptReuseBreakdownTitle, "8,000 reused · 2,000 new")
  }

  func test_should_present_every_system_memory_pressure_state_with_explicit_text() {
    XCTAssertEqual(SystemMemoryPressureTitle.normal.rawValue, "Normal")
    XCTAssertEqual(SystemMemoryPressureTitle.warning.rawValue, "Warning")
    XCTAssertEqual(SystemMemoryPressureTitle.critical.rawValue, "Critical")
    XCTAssertEqual(SystemMemoryPressureTitle.unavailable.rawValue, "Unavailable")
  }

  func test_should_use_the_colorblind_safe_mlx_memory_palette() throws {
    let expectedColorComponents: [(Color, CGFloat, CGFloat, CGFloat)] = [
      (MlxMemoryPalette.experts, 10, 132, 255),
      (MlxMemoryPalette.modelCore, 86, 180, 233),
      (MlxMemoryPalette.contextState, 240, 228, 66),
      (MlxMemoryPalette.runtimeWork, 167, 139, 250),
      (MlxMemoryPalette.reservedContextGrowth, 204, 121, 167),
      (MlxMemoryPalette.reservedActivations, 213, 94, 0),
    ]

    for (paletteColor, expectedRed, expectedGreen, expectedBlue) in expectedColorComponents {
      let sRGBColor = try XCTUnwrap(NSColor(paletteColor).usingColorSpace(.sRGB))
      XCTAssertEqual(sRGBColor.redComponent * 255, expectedRed, accuracy: 0.5)
      XCTAssertEqual(sRGBColor.greenComponent * 255, expectedGreen, accuracy: 0.5)
      XCTAssertEqual(sRGBColor.blueComponent * 255, expectedBlue, accuracy: 0.5)
    }
  }

  func test_should_describe_each_mlx_memory_category_in_its_click_explanation() {
    XCTAssertEqual(
      MlxMemoryLegendItem.experts.explanationText,
      "Sparse MoE weights currently resident in MLX, including loaded expert pages."
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.modelCore.explanationText,
      "Always-resident non-expert weights, including embeddings, attention, and vision weights."
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.contextState.explanationText,
      "Decoder state for the active request, including conversation key-value state. It is released after completion and is separate from the client conversation window."
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.runtimeWork.explanationText,
      "Temporary computation work and other active MLX memory not attributed above."
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.available.explanationText,
      "Calculated capacity below this Mac's MLX ceiling. It is not free RAM; macOS memory pressure and temporary work can reduce what is safely usable."
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.unusedBudget.explanationText,
      "Room under your limit that is not in use: space granted for expert weights that are not in RAM yet, or space left over because the whole model fits. Distinct from Experts, which are weights already resident."
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.reservedContextGrowth.explanationText,
      "Held so conversation state can grow. Spending it on expert weights invites eviction mid-request."
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.reservedActivations.explanationText,
      "Held for temporary decode and prefill workspace, including one expert page. It is a promise, not idle RAM."
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.unexplainedHeadroom.explanationText,
      "Unused capacity with no named owner yet. The engine reports this instead of folding it into a reserved bucket."
    )
  }

  func test_should_name_each_mlx_memory_explanation_control() {
    XCTAssertEqual(MlxMemoryLegendItem.experts.infoButtonAccessibilityLabel, "Explain Experts")
    XCTAssertEqual(MlxMemoryLegendItem.modelCore.infoButtonAccessibilityLabel, "Explain Model core")
    XCTAssertEqual(MlxMemoryLegendItem.contextState.infoButtonAccessibilityLabel, "Explain Live context state")
    XCTAssertEqual(MlxMemoryLegendItem.runtimeWork.infoButtonAccessibilityLabel, "Explain Runtime work")
    XCTAssertEqual(
      MlxMemoryLegendItem.available.infoButtonAccessibilityLabel,
      "Explain Nominal MLX headroom"
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.unusedBudget.infoButtonAccessibilityLabel,
      "Explain Unused"
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.reservedContextGrowth.infoButtonAccessibilityLabel,
      "Explain Held for context"
    )
    XCTAssertEqual(
      MlxMemoryLegendItem.ownerOverrun.infoButtonAccessibilityLabel,
      "Explain Owner overrun"
    )
  }

  func test_should_match_the_available_memory_color_to_the_unused_utilization_track() throws {
    // Nominal headroom reuses the same translucent secondary track as the unused
    // portion of the GPU utilization and prompt-reuse bars.
    let availableAppearanceColor = try XCTUnwrap(NSColor(MlxMemoryPalette.available).usingColorSpace(.sRGB))
    let trackAppearanceColor = try XCTUnwrap(NSColor(Color.secondary.opacity(0.18)).usingColorSpace(.sRGB))
    XCTAssertEqual(availableAppearanceColor.redComponent, trackAppearanceColor.redComponent, accuracy: 0.001)
    XCTAssertEqual(availableAppearanceColor.greenComponent, trackAppearanceColor.greenComponent, accuracy: 0.001)
    XCTAssertEqual(availableAppearanceColor.blueComponent, trackAppearanceColor.blueComponent, accuracy: 0.001)
    XCTAssertEqual(availableAppearanceColor.alphaComponent, trackAppearanceColor.alphaComponent, accuracy: 0.001)
    let unusedBudgetAppearanceColor = try XCTUnwrap(
      NSColor(MlxMemoryPalette.unusedBudget).usingColorSpace(.sRGB))
    XCTAssertEqual(
      unusedBudgetAppearanceColor.redComponent, trackAppearanceColor.redComponent, accuracy: 0.001)
    XCTAssertEqual(
      unusedBudgetAppearanceColor.greenComponent, trackAppearanceColor.greenComponent, accuracy: 0.001)
    XCTAssertEqual(
      unusedBudgetAppearanceColor.blueComponent, trackAppearanceColor.blueComponent, accuracy: 0.001)
    XCTAssertEqual(
      unusedBudgetAppearanceColor.alphaComponent, trackAppearanceColor.alphaComponent, accuracy: 0.001)
  }

  func test_should_match_the_visually_rendered_dark_background() throws {
    var resolvedActualBackgroundColor: NSColor?
    var resolvedExpectedBackgroundColor: NSColor?
    try XCTUnwrap(NSAppearance(named: .darkAqua)).performAsCurrentDrawingAppearance {
      resolvedActualBackgroundColor = NSColor(
        orbitalTelemetryBackgroundColor(colorScheme: ColorScheme.dark)
      ).usingColorSpace(.sRGB)
      resolvedExpectedBackgroundColor = NSColor(
        srgbRed: 24 / 255,
        green: 25 / 255,
        blue: 25 / 255,
        alpha: 1
      )
    }

    let actualBackgroundColor = try XCTUnwrap(resolvedActualBackgroundColor)
    let expectedBackgroundColor = try XCTUnwrap(resolvedExpectedBackgroundColor)
    XCTAssertEqual(actualBackgroundColor.redComponent, expectedBackgroundColor.redComponent, accuracy: 0.001)
    XCTAssertEqual(actualBackgroundColor.greenComponent, expectedBackgroundColor.greenComponent, accuracy: 0.001)
    XCTAssertEqual(actualBackgroundColor.blueComponent, expectedBackgroundColor.blueComponent, accuracy: 0.001)
    XCTAssertEqual(actualBackgroundColor.alphaComponent, expectedBackgroundColor.alphaComponent, accuracy: 0.001)
  }

  func test_should_freeze_the_status_item_width_only_while_the_popover_is_open() {
    XCTAssertEqual(
      menuBarStatusItemLength(popoverIsShown: true, currentButtonWidth: 180),
      180
    )
    XCTAssertEqual(
      menuBarStatusItemLength(popoverIsShown: false, currentButtonWidth: 180),
      NSStatusItem.variableLength
    )
  }

  func test_should_keep_the_status_item_title_stable_while_the_popover_is_open() {
    // Negative: opened while idle (empty or short channel badge) must not overflow
    // the locked status item if a wide progress title starts before closing.
    XCTAssertEqual(
      menuBarTitleToDisplay(
        currentTitle: "", latestTitle: " 24 tok/s", popoverIsShown: true),
      ""
    )
    XCTAssertEqual(
      menuBarTitleToDisplay(
        currentTitle: " DEV", latestTitle: " DEV · Prompt 75% · 2206 tok/s", popoverIsShown: true),
      " DEV"
    )
    // Positive & boundary: steady-width prompt progress updates (including 3-to-4
    // digit transitions padded to 4 figure spaces) and narrower phase transitions
    // update live while the popover is open so menu bar and popover never disagree.
    XCTAssertEqual(
      menuBarTitleToDisplay(
        currentTitle: " DEV · Prompt 68% · \u{2007}886 tok/s",
        latestTitle: " DEV · Prompt 75% · 2206 tok/s",
        popoverIsShown: true),
      " DEV · Prompt 75% · 2206 tok/s"
    )
    XCTAssertEqual(
      menuBarTitleToDisplay(
        currentTitle: " DEV · Prompt 99% · 2206 tok/s",
        latestTitle: " DEV · 142 tok/s",
        popoverIsShown: true),
      " DEV · 142 tok/s"
    )
    XCTAssertEqual(
      menuBarTitleToDisplay(
        currentTitle: "", latestTitle: " 24 tok/s", popoverIsShown: false),
      " 24 tok/s"
    )
  }

  func test_should_anchor_the_popover_to_the_status_item_icon() {
    let statusButtonBounds = CGRect(x: 0, y: 0, width: 180, height: 24)
    let statusItemImageRect = CGRect(x: 3, y: 3, width: 18, height: 18)

    XCTAssertEqual(
      popoverAnchorRect(
        statusButtonBounds: statusButtonBounds,
        statusItemImageRect: statusItemImageRect
      ),
      statusItemImageRect
    )
    XCTAssertEqual(
      popoverAnchorRect(statusButtonBounds: statusButtonBounds, statusItemImageRect: nil),
      statusButtonBounds
    )
  }

  func test_should_render_memory_using_the_apple_marketing_gigabyte() {
    XCTAssertEqual(gigabyteText(byteCount: 0), "Not measured")
    // 1 GB on screen is 2³⁰ bytes — the unit Apple prints on the box.
    XCTAssertEqual(gigabyteText(byteCount: 1_073_741_824), "1.00 GB")
    XCTAssertEqual(gigabyteText(byteCount: 1_000_000_000), "0.93 GB")
    XCTAssertEqual(gigabyteText(byteCount: 22_253_813_590), "20.73 GB")
    // The real `iogpu.wired_limit_mb=38912` value is 40_802_189_312 bytes.
    XCTAssertEqual(gigabyteText(byteCount: 40_802_189_312), "38.00 GB")
    XCTAssertEqual(gigabyteValueText(byteCount: 0), "0.00 GB")
  }

  func test_should_present_a_large_default_generation_budget_as_a_plain_token_count() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"generating","ready_model_id":"Ternary-Bonsai","progress":{"phase":"generation","processed_tokens":27,"total_tokens":65535,"elapsed_ms":1000},"expert_memory_mode":"resident","serving_session":{"completed_request_count":1,"total_prompt_token_count":4096,"total_reused_prompt_token_count":0,"average_prefill_tok_per_second":1000,"average_generation_tok_per_second":27.0}}
        """.utf8)
    )

    XCTAssertEqual(statusDocument.progressTitle, "27 tokens")
    XCTAssertFalse(statusDocument.showsProgressBar)
    XCTAssertEqual(statusDocument.flightTitle, "Generating · 27.0 tok/s")
    XCTAssertEqual(statusDocument.elapsedTimeMetricTitle, "Elapsed")
  }

  func test_should_render_generation_rate_for_an_active_generation() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"generating","ready_model_id":"Ornith","ready_model_size_bytes":18420000000,"progress":{"phase":"generation","processed_tokens":27,"total_tokens":512,"elapsed_ms":1000},"expert_memory_mode":"paged","expert_placement":{"stock_sentence":"Size not measured","reply_sentence":"This reply is streaming experts from the SSD."},"mlx_memory_snapshot":{"source":"decode_submitted","active_memory_bytes":12000000000,"mlx_buffer_cache_bytes":2000000000,"peak_memory_bytes":14000000000,"expert_payload_bytes":5000000000,"model_core_payload_bytes":4000000000,"context_state_payload_bytes":1000000000},"mlx_memory_ceiling_bytes":40000000000,"serving_session":{"completed_request_count":4,"total_prompt_token_count":4096,"total_reused_prompt_token_count":2048,"average_prefill_tok_per_second":1000,"average_generation_tok_per_second":27.4}}
        """.utf8)
    )

    XCTAssertEqual(statusDocument.menuBarActivityTitle, "27 tok/s")
    XCTAssertEqual(statusDocument.phaseTitle, "Generating")
    XCTAssertEqual(statusDocument.modelFootprintTitle, "Size not measured")
    XCTAssertEqual(statusDocument.progressTitle, "27 / 512 tokens")
    XCTAssertEqual(statusDocument.elapsedTimeMetricTitle, "Elapsed")
    XCTAssertEqual(statusDocument.elapsedTimeTitle, "1.0 s")
    XCTAssertEqual(statusDocument.progressCompletedUnitCount, 27)
    XCTAssertEqual(statusDocument.progressTotalUnitCount, 512)
    XCTAssertEqual(statusDocument.mlxMemoryLimitTitle, "37.25 GB")
    XCTAssertEqual(
      SessionSpeedTilesPresentation(statusDocument: statusDocument).caption,
      "Average this session · 4 requests, 1 running")
    XCTAssertEqual(statusDocument.modelDiskSizeTitle, "17.15 GB")
    XCTAssertEqual(statusDocument.mlxMemoryBreakdown.expertPayloadByteCount, 5_000_000_000)
    XCTAssertEqual(statusDocument.mlxMemoryBreakdown.runtimeWorkByteCount, 2_000_000_000)
    XCTAssertEqual(statusDocument.mlxMemoryBreakdown.availableByteCount, 28_000_000_000)
    XCTAssertEqual(
      statusDocument.mlxMemoryBreakdown.expertPayloadByteCount
        + statusDocument.mlxMemoryBreakdown.modelCorePayloadByteCount
        + statusDocument.mlxMemoryBreakdown.contextStatePayloadByteCount
        + statusDocument.mlxMemoryBreakdown.runtimeWorkByteCount,
      statusDocument.mlxMemoryActiveBytes
    )
  }

  func test_should_present_image_generation_as_active_model_work() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"image_generation","ready_model_id":"fictional/flux-model","ready_model_size_bytes":4200000000,"progress":{"phase":"denoising","completed_steps":2,"total_steps":4,"elapsed_ms":1000},"expert_memory_mode":null}
        """.utf8)
    )

    XCTAssertTrue(statusDocument.isActive)
    XCTAssertEqual(statusDocument.menuBarActivityTitle, "Image 50%")
    XCTAssertEqual(statusDocument.phaseTitle, "Generating image")
    XCTAssertEqual(statusDocument.flightTitle, "Generating image · 50%")
    XCTAssertEqual(statusDocument.progressTitle, "50% · 2 / 4 steps")
    XCTAssertEqual(statusDocument.elapsedTimeMetricTitle, "Elapsed")
    XCTAssertEqual(statusDocument.elapsedTimeTitle, "1.0 s")
    XCTAssertEqual(statusDocument.progressCompletedUnitCount, 2)
    XCTAssertEqual(statusDocument.progressTotalUnitCount, 4)
    XCTAssertEqual(statusDocument.modelFootprintTitle, "All in RAM")
    XCTAssertEqual(statusDocument.modelDiskSizeTitle, "3.91 GB")
  }

  func test_should_present_speech_as_active_model_work() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"speaking","ready_model_id":"fictional/speech-model"}"#.utf8
      )
    )

    XCTAssertTrue(statusDocument.isActive)
    XCTAssertEqual(statusDocument.menuBarActivityTitle, "Speaking…")
    XCTAssertEqual(statusDocument.phaseTitle, "Reading text aloud")
    XCTAssertEqual(statusDocument.flightTitle, "Reading text aloud")
  }

  func test_should_present_transcription_as_active_model_work() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"transcribing","ready_model_id":"fictional/whisper-model"}"#.utf8
      )
    )

    XCTAssertTrue(statusDocument.isActive)
    XCTAssertEqual(statusDocument.menuBarActivityTitle, "Transcribing…")
    XCTAssertEqual(statusDocument.phaseTitle, "Transcribing audio")
    XCTAssertEqual(statusDocument.flightTitle, "Transcribing audio")
  }

  func test_should_keep_post_denoising_image_work_active_without_claiming_completion() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"image_generation","ready_model_id":"fictional/flux-model","progress":{"phase":"decoding","completed_steps":4,"total_steps":4,"elapsed_ms":1250}}"#.utf8
      )
    )

    XCTAssertEqual(statusDocument.menuBarActivityTitle, "Image · Decoding")
    XCTAssertEqual(statusDocument.phaseTitle, "Decoding image")
    XCTAssertEqual(statusDocument.flightTitle, "Decoding image")
    XCTAssertEqual(statusDocument.progressTitle, "Decoding image")
    XCTAssertFalse(statusDocument.showsProgressBar)
  }

  func test_should_label_completed_denoising_as_one_finished_phase_not_a_finished_image() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"image_generation","ready_model_id":"fictional/flux-model","progress":{"phase":"denoising","completed_steps":4,"total_steps":4,"elapsed_ms":1000}}"#.utf8
      )
    )

    XCTAssertEqual(statusDocument.menuBarActivityTitle, "Image · Denoising")
    XCTAssertEqual(statusDocument.flightTitle, "Denoising complete")
    XCTAssertEqual(statusDocument.progressTitle, "Denoising complete")
    XCTAssertTrue(statusDocument.isActive)
  }

  func test_should_present_the_daemon_label_for_a_fully_seated_library() throws {
    // Seated bytes own the residency row, and the daemon's label is displayed
    // as published even when the reply-scoped mode is still hybrid.
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"idle","ready_model_id":"Ornith","expert_memory_mode":"resident","expert_residency":{"total_layer_count":40,"resident_expert_count":10240,"resident_expert_payload_bytes":19595788288},"expert_placement":{"stock_sentence":"40 layers in RAM","reply_sentence":"Experts are being served from RAM."}}
        """.utf8)
    )

    XCTAssertEqual(statusDocument.modelFootprintTitle, "40 layers in RAM")
  }

  func test_should_show_each_hybrid_library_label_from_the_daemon() throws {
    let partialLibrary = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"idle","ready_model_id":"Ornith","expert_memory_mode":"hybrid","expert_placement":{"stock_sentence":"2.00 GB on SSD","reply_sentence":"The last reply read experts from the SSD."},"expert_residency":{"total_layer_count":40,"resident_expert_count":8000,"resident_expert_payload_bytes":19200000000}}
        """.utf8)
    )
    XCTAssertEqual(partialLibrary.modelFootprintTitle, "2.00 GB on SSD")

    let coldLibrary = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"idle","ready_model_id":"Ornith","expert_memory_mode":"hybrid","expert_placement":{"stock_sentence":"All on SSD","reply_sentence":"The last reply read experts from the SSD."},"expert_residency":{"total_layer_count":40,"resident_expert_count":0,"resident_expert_payload_bytes":0}}
        """.utf8)
    )
    XCTAssertEqual(coldLibrary.modelFootprintTitle, "All on SSD")
  }

  func test_should_follow_unmeasured_bytes_when_paging_has_no_library_size() throws {
    // A mode event can arrive before the next residency sample. The residency
    // row follows the last measured bytes, and unmeasured paging says so.
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"idle","ready_model_id":"Ornith","expert_memory_mode":"paged","expert_residency":{"total_layer_count":40,"resident_expert_count":0,"resident_expert_payload_bytes":0},"expert_placement":{"stock_sentence":"Size not measured","reply_sentence":"Experts stream from the SSD when a reply needs them."}}
        """.utf8)
    )

    XCTAssertEqual(statusDocument.modelFootprintTitle, "Size not measured")
  }

  func test_should_label_each_worker_owned_mlx_memory_snapshot_source() throws {
    let expectedSourceTitles = [
      "model_loaded": "Model loaded",
      "prefill": "Prompt snapshot",
      "decode_submitted": "Live decode",
      "finalized": "After cleanup",
      "idle_poll": "Idle sample",
      "memory_limit_adjusted": "Memory limit adjusted",
    ]

    for (source, expectedSourceTitle) in expectedSourceTitles {
      let statusDocument = try JSONDecoder().decode(
        DaemonStatusDocument.self,
        from: Data(
          """
          {"status":"ready","activity":"idle","mlx_memory_snapshot":{"source":"\(source)","active_memory_bytes":12000000000,"mlx_buffer_cache_bytes":0,"peak_memory_bytes":12000000000,"expert_payload_bytes":5000000000,"model_core_payload_bytes":4000000000,"context_state_payload_bytes":1000000000},"mlx_memory_ceiling_bytes":40000000000}
          """.utf8)
      )

      XCTAssertEqual(statusDocument.mlxMemorySourceTitle, expectedSourceTitle)
      XCTAssertEqual(statusDocument.mlxMemoryActiveBytes, 12_000_000_000)
      XCTAssertEqual(statusDocument.mlxMemoryBreakdown.availableByteCount, 28_000_000_000)
    }
  }

  func test_should_keep_idle_progress_and_model_footprint_placeholders_visible() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"idle","ready_model_id":null,"progress":null,"expert_memory_mode":null,"mlx_memory_snapshot":null,"mlx_memory_ceiling_bytes":40000000000,"serving_session":{"completed_request_count":0,"total_prompt_token_count":0,"total_reused_prompt_token_count":0,"average_prefill_tok_per_second":0,"average_generation_tok_per_second":0}}
        """.utf8)
    )

    XCTAssertEqual(statusDocument.flightTitle, "Standing by")
    XCTAssertEqual(statusDocument.progressTitle, "Standing by")
    XCTAssertEqual(statusDocument.elapsedTimeTitle, "Not active")
    XCTAssertEqual(statusDocument.progressCompletedUnitCount, 0)
    XCTAssertEqual(statusDocument.progressTotalUnitCount, 1)
    XCTAssertEqual(statusDocument.modelFootprintTitle, "No model loaded")
    XCTAssertEqual(statusDocument.mlxMemoryLimitTitle, "37.25 GB")
  }

  /// Prompt-processing without a worker-reported progress stage must never
  /// falsely claim an `astro_ssd_prompt_cache` restore just because the
  /// `astro_ssd_prompt_cache` is enabled: a 0-block miss or vision-encoding
  /// handoff reports Preparing prompt.
  func test_should_name_prompt_processing_without_progress_as_preparing_regardless_of_cache_flag() throws {
    for payload in [
      #"{"status":"ready","activity":"prompt_processing","astro_ssd_prompt_cache":{"active":true}}"#,
      #"{"status":"ready","activity":"prompt_processing","astro_ssd_prompt_cache":{"active":false}}"#,
      #"{"status":"ready","activity":"prompt_processing"}"#,
    ] {
      let statusDocument = try JSONDecoder().decode(
        DaemonStatusDocument.self,
        from: Data(payload.utf8)
      )

      XCTAssertEqual(statusDocument.menuBarActivityTitle, "Preparing…")
      XCTAssertEqual(statusDocument.phaseTitle, "Preparing prompt")
      XCTAssertEqual(statusDocument.flightTitle, "Preparing prompt")
      XCTAssertEqual(statusDocument.progressTitle, "Preparing prompt")
      XCTAssertFalse(statusDocument.showsProgressBar)
      XCTAssertEqual(statusDocument.elapsedTimeTitle, "Calculating")
    }
  }

  func test_should_render_worker_reported_prompt_cache_restore_and_image_encoding_progress() throws {
    let restoringDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"prompt_processing","progress":{"phase":"restoring_prompt_cache","completed_steps":12,"total_steps":39,"elapsed_ms":1200}}"#.utf8
      )
    )
    XCTAssertEqual(restoringDocument.menuBarActivityTitle, "Restoring 30%")
    XCTAssertEqual(restoringDocument.phaseTitle, "Restoring prompt cache")
    XCTAssertEqual(restoringDocument.flightTitle, "Restoring prompt cache · 30%")
    XCTAssertEqual(restoringDocument.progressTitle, "30% · 12 / 39 blocks")
    XCTAssertTrue(restoringDocument.showsProgressBar)
    XCTAssertEqual(restoringDocument.elapsedTimeMetricTitle, "Elapsed / ETA")
    XCTAssertEqual(restoringDocument.elapsedTimeTitle, "1.2 s / 2.7 s")

    let encodingDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"prompt_processing","progress":{"phase":"encoding_images","completed_steps":3,"total_steps":18,"elapsed_ms":7500}}"#.utf8
      )
    )
    XCTAssertEqual(encodingDocument.menuBarActivityTitle, "Images 16%")
    XCTAssertEqual(encodingDocument.phaseTitle, "Encoding images")
    XCTAssertEqual(encodingDocument.flightTitle, "Encoding images · 16%")
    XCTAssertEqual(encodingDocument.progressTitle, "16% · 3 / 18 images")
    XCTAssertTrue(encodingDocument.showsProgressBar)
    XCTAssertEqual(encodingDocument.elapsedTimeMetricTitle, "Elapsed / ETA")
    XCTAssertEqual(encodingDocument.elapsedTimeTitle, "7.5 s / 37.5 s")

    let openingEncodingDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"prompt_processing","progress":{"phase":"encoding_images","completed_steps":0,"total_steps":18,"elapsed_ms":1200}}"#.utf8
      )
    )
    XCTAssertEqual(openingEncodingDocument.menuBarActivityTitle, "Images \u{2007}0%")
    XCTAssertEqual(openingEncodingDocument.progressTitle, "0% · 0 / 18 images")
    XCTAssertEqual(openingEncodingDocument.elapsedTimeTitle, "1.2 s / Calculating")

    let preparingDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"prompt_processing","progress":{"phase":"preparing_prompt","completed_steps":0,"total_steps":0,"elapsed_ms":400}}"#.utf8
      )
    )
    XCTAssertEqual(preparingDocument.menuBarActivityTitle, "Preparing…")
    XCTAssertEqual(preparingDocument.phaseTitle, "Preparing prompt")
    XCTAssertEqual(preparingDocument.flightTitle, "Preparing prompt")
    XCTAssertEqual(preparingDocument.progressTitle, "Preparing prompt")
    XCTAssertFalse(preparingDocument.showsProgressBar)
    XCTAssertEqual(preparingDocument.elapsedTimeMetricTitle, "Elapsed")
    XCTAssertEqual(preparingDocument.elapsedTimeTitle, "0.4 s")
  }

  func test_should_present_only_prompt_work_remaining_after_astro_ssd_prompt_cache_restoration() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"prompt_processing","progress":{"phase":"target","processed_tokens":2048,"total_tokens":5000,"elapsed_ms":1000}}"#.utf8
      )
    )

    XCTAssertEqual(statusDocument.progressTitle, "40% · 2,048 / 5,000 tokens")
    XCTAssertEqual(statusDocument.progressCompletedUnitCount, 2_048)
    XCTAssertEqual(statusDocument.progressTotalUnitCount, 5_000)
  }

  func test_should_calculate_eta_after_the_first_progress_token() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"prompt_processing","progress":{"phase":"target","processed_tokens":0,"total_tokens":14412,"elapsed_ms":250}}"#.utf8
      )
    )

    XCTAssertEqual(
      statusDocument.elapsedTimeTitle,
      "0.2 s / Calculating"
    )
    XCTAssertEqual(statusDocument.flightTitle, "Prompt processing · 0%")
  }

  func test_should_use_plain_language_for_prompt_processing_rate() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"prompt_processing","ready_model_id":"Ornith","progress":{"phase":"target","processed_tokens":1076,"total_tokens":14412,"elapsed_ms":1000},"expert_memory_mode":"resident","mlx_memory_snapshot":{"source":"prefill","active_memory_bytes":12000000000,"mlx_buffer_cache_bytes":2000000000,"peak_memory_bytes":14000000000,"expert_payload_bytes":0,"model_core_payload_bytes":0,"context_state_payload_bytes":0},"mlx_memory_ceiling_bytes":40000000000,"serving_session":{"completed_request_count":0,"total_prompt_token_count":0,"total_reused_prompt_token_count":0,"average_prefill_tok_per_second":0,"average_generation_tok_per_second":0}}
        """.utf8)
    )

    XCTAssertEqual(statusDocument.menuBarActivityTitle, "Prompt \u{2007}7% · 1076 tok/s")
    XCTAssertEqual(statusDocument.flightTitle, "Prompt processing · 1,076 tok/s")
    XCTAssertEqual(statusDocument.elapsedTimeMetricTitle, "Elapsed / ETA")
    XCTAssertEqual(statusDocument.elapsedTimeTitle, "1.0 s / 12.4 s")
  }

  func test_should_use_singular_request_grammar_for_one_completed_request() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"idle","ready_model_id":"Ornith","progress":null,"expert_memory_mode":"resident","mlx_memory_snapshot":{"source":"finalized","active_memory_bytes":12000000000,"mlx_buffer_cache_bytes":2000000000,"peak_memory_bytes":14000000000,"expert_payload_bytes":0,"model_core_payload_bytes":0,"context_state_payload_bytes":0},"mlx_memory_ceiling_bytes":40000000000,"serving_session":{"completed_request_count":1,"total_prompt_token_count":4096,"total_reused_prompt_token_count":2048,"average_prefill_tok_per_second":1000,"average_generation_tok_per_second":70.4}}
        """.utf8)
    )

    let tilesPresentation = SessionSpeedTilesPresentation(statusDocument: statusDocument)
    XCTAssertEqual(tilesPresentation.caption, "Average this session · 1 request")
    XCTAssertEqual(tilesPresentation.writingTile.speedTitle, "70 tok/s")
  }

  func test_should_explain_how_much_of_the_session_prompts_were_reused_and_new() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"idle","serving_session":{"completed_request_count":3,"total_prompt_token_count":20637,"total_reused_prompt_token_count":16384,"average_prefill_tok_per_second":1000,"average_generation_tok_per_second":70.4}}
        """.utf8)
    )

    XCTAssertEqual(
      statusDocument.sessionPromptReusePercentageTitle,
      "79.3%"
    )
    XCTAssertEqual(
      statusDocument.sessionPromptReuseBreakdownTitle,
      "16,384 reused · 4,253 new"
    )
    XCTAssertEqual(statusDocument.sessionPromptReuseFraction, 16_384.0 / 20_637.0)
  }

  func test_should_distinguish_loading_from_unavailable() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(#"{"status":"loading","activity":"idle"}"#.utf8)
    )

    XCTAssertEqual(statusDocument.phaseTitle, "Starting")
    XCTAssertEqual(statusDocument.menuBarActivityTitle, "Starting")
  }

  func test_should_distinguish_unloading_from_loading_and_unavailable() throws {
    let unloadingDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(#"{"status":"unloading","activity":"idle","unloading_model_id":"freed-model"}"#.utf8)
    )

    XCTAssertEqual(unloadingDocument.phaseTitle, "Unloading")
    XCTAssertEqual(unloadingDocument.menuBarActivityTitle, "Unloading")
    XCTAssertEqual(
      unloadingDocument.menuBarStateSentence(engineIsDown: false),
      "Unloading freed-model"
    )
  }

  func test_should_not_round_partial_prompt_reuse_up_to_one_hundred_percent() {
    XCTAssertEqual(
      promptReusePercentageText(
        reusedPromptTokenCount: 73_728,
        totalPromptTokenCount: 73_945
      ),
      "99.7%"
    )
    XCTAssertEqual(
      promptReusePercentageText(
        reusedPromptTokenCount: 4_000,
        totalPromptTokenCount: 4_000
      ),
      "100%"
    )
    XCTAssertEqual(
      promptReusePercentageText(
        reusedPromptTokenCount: UInt64.max - 1,
        totalPromptTokenCount: UInt64.max
      ),
      "99.9%"
    )
  }

  func test_should_keep_the_menus_own_residency_fallbacks_within_one_line() throws {
    // The menu's residency cell fits about 20 monospaced characters; the
    // daemon keeps its labels to 18, and these fallbacks must stay under that
    // limit too, since the menu shows them when the daemon sends no sentence.
    let olderDaemonWithoutModel = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(#"{"status":"ready","activity":"idle","ready_model_id":null}"#.utf8)
    )
    let olderDaemonWithReadyModel = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(#"{"status":"ready","activity":"idle","ready_model_id":"Ornith"}"#.utf8)
    )
    let loadingModel = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"idle","model_load_in_flight":{"model_id":"Ornith"}}"#.utf8)
    )

    XCTAssertEqual(olderDaemonWithoutModel.modelFootprintTitle, "No model loaded")
    XCTAssertEqual(olderDaemonWithReadyModel.modelFootprintTitle, "All in RAM")
    XCTAssertEqual(loadingModel.modelFootprintTitle, "Being prepared")
    XCTAssertLessThanOrEqual(olderDaemonWithoutModel.modelFootprintTitle.count, 18)
    XCTAssertLessThanOrEqual(olderDaemonWithReadyModel.modelFootprintTitle.count, 18)
    XCTAssertLessThanOrEqual(loadingModel.modelFootprintTitle.count, 18)
  }
}
