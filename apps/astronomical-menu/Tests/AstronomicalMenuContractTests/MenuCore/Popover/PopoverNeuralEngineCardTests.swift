import AppKit
import SwiftUI
import XCTest

@testable import AstronomicalMenuCore

@MainActor
final class PopoverNeuralEngineCardTests: XCTestCase {
  private func decodeStatus(_ json: String) throws -> DaemonStatusDocument {
    try JSONDecoder().decode(DaemonStatusDocument.self, from: Data(json.utf8))
  }

  func test_should_omit_neural_engine_card_for_gpu_only_models_without_ane_telemetry() throws {
    let gpuOnly = try decodeStatus(
      #"{"status":"ready","activity":"idle","ready_model_id":"Qwen4-35B-A3B-4bit","serving_session":{"completed_request_count":1,"average_generation_tok_per_second":92}}"#
    )
    XCTAssertNil(gpuOnly.neuralEngineCardPresentation)
    XCTAssertFalse(gpuOnly.isEncodingImagesOnNeuralEngine)

    let prefillOff = try decodeStatus(
      #"{"status":"ready","activity":"idle","ready_model_id":"Qwen4-35B-A3B-4bit","neural_engine_prefill":{"state":"off"}}"#
    )
    XCTAssertNil(prefillOff.neuralEngineCardPresentation)
  }

  func test_should_present_idle_hybrid_ane_vision_tower_as_stacked_rows_fitting_popover_width()
    throws
  {
    let hybridIdle = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "menu_bar_shows_technical_details": false,
        "astro_ssd_prompt_cache": { "active": true },
        "serving_session": { "completed_request_count": 2, "average_generation_tok_per_second": 92.4 },
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [256, 576, 1024, 2304, 4096],
          "gpu_memory_saved_bytes": 893142496,
          "state": "ready",
          "loaded_bucket_count": 0,
          "images_encoded_count": 0,
          "visual_tokens_encoded_count": 0,
          "total_encode_ms": 0
        }
      }
      """)

    let card = try XCTUnwrap(hybridIdle.neuralEngineCardPresentation)
    XCTAssertEqual(card.statusBadge, "VISION · 0 MB IDLE")
    XCTAssertFalse(card.isLiveActive)
    XCTAssertEqual(card.siliconRows.count, 3)
    XCTAssertEqual(card.siliconRows[0].primaryValue, "Vision")
    XCTAssertEqual(card.siliconRows[0].secondaryDetail, "−0.83 GB GPU · 0 MB idle")
    XCTAssertEqual(card.siliconRows[1].primaryValue, "92 tok/s · MLX Metal")
    XCTAssertNil(card.siliconRows[1].secondaryDetail)
    XCTAssertEqual(card.siliconRows[2].primaryValue, "Prompt cache active")
    XCTAssertNil(card.siliconRows[2].secondaryDetail)

    let view = PopoverNeuralEngineCard(presentation: card)
      .frame(width: PopoverLayout.contentWidth)
    let fittedSize = NSHostingView(rootView: view).fittingSize
    XCTAssertGreaterThan(fittedSize.height, 90)
    XCTAssertLessThan(fittedSize.height, 175)
  }

  func test_should_surface_active_image_encoding_on_neural_engine_row_and_menu_bar_title() throws {
    let encodingDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "prompt_processing",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "progress": { "phase": "encoding_images", "completed_steps": 1, "total_steps": 2, "elapsed_ms": 400 },
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [256, 576, 1024, 2304, 4096],
          "gpu_memory_saved_bytes": 893142496,
          "state": "encoding",
          "active_bucket_patches": 1024,
          "loaded_bucket_count": 1,
          "images_encoded_count": 1,
          "visual_tokens_encoded_count": 256,
          "total_encode_ms": 29,
          "last_encode_ms": 29,
          "last_bucket_patches": 1024,
          "last_visual_token_count": 256
        }
      }
      """)

    XCTAssertTrue(encodingDoc.isEncodingImagesOnNeuralEngine)
    XCTAssertEqual(encodingDoc.phaseTitle, "ANE Vision")
    XCTAssertEqual(encodingDoc.flightTitle, "ANE Vision · 50%")
    XCTAssertEqual(encodingDoc.menuBarActivityTitle, "ANE · Images 50%")

    let card = try XCTUnwrap(encodingDoc.neuralEngineCardPresentation)
    XCTAssertEqual(card.statusBadge, "ENCODING · 1K")
    XCTAssertTrue(card.isLiveActive)
    XCTAssertEqual(card.siliconRows[0].primaryValue, "Encoding 1,024p image")
    XCTAssertEqual(card.siliconRows[0].secondaryDetail, "Vision on ANE · GPU stays free")
    XCTAssertEqual(card.siliconRows[1].primaryValue, "Free during vision pass")
  }

  func test_should_surface_cold_ane_vision_bucket_compilation_with_indeterminate_progress_bar()
    throws
  {
    let compilingDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "prompt_processing",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "progress": { "phase": "encoding_images", "unit": "steps", "completed_steps": 0, "total_steps": 1, "elapsed_ms": 21100 },
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [1024, 4096],
          "gpu_memory_saved_bytes": 893142496,
          "state": "compiling",
          "active_bucket_patches": 4096,
          "loaded_bucket_count": 0,
          "images_encoded_count": 0,
          "visual_tokens_encoded_count": 0,
          "total_encode_ms": 0
        }
      }
      """)

    XCTAssertTrue(compilingDoc.isCompilingNeuralEngineVision)
    XCTAssertEqual(compilingDoc.menuBarActivityTitle, "ANE · Compiling 21s")
    XCTAssertEqual(compilingDoc.phaseTitle, "ANE Compiling")
    XCTAssertEqual(compilingDoc.flightTitle, "Compiling for Neural Engine")
    XCTAssertEqual(compilingDoc.progressTitle, "4,096p · one-time")
    XCTAssertEqual(compilingDoc.elapsedTimeMetricTitle, "Elapsed")
    XCTAssertEqual(compilingDoc.elapsedTimeTitle, "21.1 s")
    XCTAssertFalse(compilingDoc.showsProgressBar)
    XCTAssertTrue(compilingDoc.showsIndeterminateProgressBar)
    XCTAssertTrue(compilingDoc.usesNeuralEngineProgressTint)

    let card = try XCTUnwrap(compilingDoc.neuralEngineCardPresentation)
    XCTAssertEqual(card.statusBadge, "COMPILING · 4.1K")
    XCTAssertTrue(card.isLiveActive)
    XCTAssertTrue(card.showsCompileProgressBar)
    XCTAssertEqual(card.siliconRows[0].primaryValue, "Compiling 4,096p on ANE")
    XCTAssertEqual(card.siliconRows[0].secondaryDetail, "First-time setup · cached after")
    XCTAssertEqual(card.siliconRows[1].primaryValue, "Free during ANE compile")

    // Boundary: sub-second compile elapsed shows ellipsis instead of "0s".
    let initialCompilingDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "prompt_processing",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "progress": { "phase": "encoding_images", "unit": "steps", "completed_steps": 0, "total_steps": 1, "elapsed_ms": 400 },
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [1024, 4096],
          "gpu_memory_saved_bytes": 893142496,
          "state": "compiling",
          "loaded_bucket_count": 0,
          "images_encoded_count": 0,
          "visual_tokens_encoded_count": 0,
          "total_encode_ms": 0
        }
      }
      """)
    XCTAssertEqual(initialCompilingDoc.menuBarActivityTitle, "ANE · Compiling…")
    XCTAssertEqual(initialCompilingDoc.progressTitle, "One-time setup")
    XCTAssertTrue(initialCompilingDoc.showsIndeterminateProgressBar)

    let progressRow = PopoverProgressRow(statusDocument: compilingDoc)
      .frame(width: PopoverLayout.contentWidth)
    let rowSize = NSHostingView(rootView: progressRow).fittingSize
    XCTAssertLessThanOrEqual(rowSize.width, PopoverLayout.contentWidth + 1)

    let cardView = PopoverNeuralEngineCard(presentation: card)
      .frame(width: PopoverLayout.contentWidth)
    let cardSize = NSHostingView(rootView: cardView).fittingSize
    XCTAssertGreaterThan(cardSize.height, 95)
    XCTAssertLessThan(cardSize.height, 195)
  }

  func test_should_report_completed_ane_images_and_released_zero_mb_idle_state() throws {
    let settledDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [256, 576, 1024, 2304, 4096],
          "gpu_memory_saved_bytes": 893142496,
          "state": "ready",
          "loaded_bucket_count": 0,
          "images_encoded_count": 3,
          "visual_tokens_encoded_count": 3072,
          "total_encode_ms": 93,
          "last_encode_ms": 29,
          "last_bucket_patches": 4096,
          "last_visual_token_count": 1024
        }
      }
      """)

    let card = try XCTUnwrap(settledDoc.neuralEngineCardPresentation)
    XCTAssertEqual(card.statusBadge, "VISION · 0 MB IDLE")
    XCTAssertEqual(card.siliconRows[0].primaryValue, "Vision")
    XCTAssertEqual(card.siliconRows[0].secondaryDetail, "3 images · 29 ms · 0 MB idle")
  }

  func test_should_present_pure_ane_and_dual_prefill_models_in_stacked_rows() throws {
    let pureAne = try decodeStatus(
      #"{"status":"ready","activity":"generating","ready_model_id":"Bonsai-ANE","neural_engine_prefill":{"state":"active"}}"#
    )
    let pureCard = try XCTUnwrap(pureAne.neuralEngineCardPresentation)
    XCTAssertEqual(pureCard.statusBadge, "100% ANE")
    XCTAssertTrue(pureCard.isLiveActive)
    XCTAssertEqual(pureCard.siliconRows[0].primaryValue, "Pure Neural Engine")
    XCTAssertEqual(pureCard.siliconRows[1].primaryValue, "0% GPU · Completely free")

    let dualPrefill = try decodeStatus(
      #"{"status":"ready","activity":"idle","ready_model_id":"Qwen-Dense","neural_engine_prefill":{"state":"active","measured_speed_percent":128}}"#
    )
    let dualCard = try XCTUnwrap(dualPrefill.neuralEngineCardPresentation)
    XCTAssertEqual(dualCard.statusBadge, "ENGAGED · 1.28×")
    XCTAssertFalse(dualCard.isLiveActive)
  }

  func test_should_present_combined_ane_vision_thermal_offload_and_disabled_toggle_states()
    throws
  {
    let combinedDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "astro_ssd_prompt_cache": { "active": true },
        "serving_session": { "completed_request_count": 2, "average_generation_tok_per_second": 103.0 },
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [256, 576, 1024, 2304, 4096],
          "gpu_memory_saved_bytes": 901943132,
          "state": "ready",
          "loaded_bucket_count": 0,
          "images_encoded_count": 0,
          "visual_tokens_encoded_count": 0,
          "total_encode_ms": 0
        },
        "neural_engine_prefill": {
          "state": "thermal_offload",
          "slice_name": "mixer_out",
          "layer_count": 40,
          "loaded_layer_count": 40,
          "tile_token_count": 512,
          "weight_encoding": "pre_scaled_w8a8",
          "prefill_flops_share_percent": 12,
          "weight_payload_bytes": 335544320,
          "offloaded_tokens_count": 1536,
          "total_ane_predict_ms": 77
        }
      }
      """)
    let combinedCard = try XCTUnwrap(combinedDoc.neuralEngineCardPresentation)
    XCTAssertEqual(combinedCard.statusBadge, "VISION + PROMPT")
    XCTAssertEqual(combinedCard.siliconRows[0].primaryValue, "Vision · Prompt offload")
    XCTAssertEqual(combinedCard.siliconRows[0].secondaryDetail, "1,536 tok · 77 ms · −0.84 GB GPU")
    XCTAssertEqual(combinedCard.siliconRows[1].primaryValue, "103 tok/s · MLX Metal")
    XCTAssertEqual(combinedCard.siliconRows[2].primaryValue, "Prompt cache active")

    // Active prompt_processing on a vision+overlap model must report parallel GPU
    // prefill work instead of stale previous-reply decode tok/s (#3785).
    let liveVisionOverlapPrefillDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "prompt_processing",
        "ready_model_id": "Qwen4-35B-A3B-MLX-ANE-vision-DFLASH2",
        "astro_ssd_prompt_cache": { "active": true },
        "progress": { "phase": "target", "processed_tokens": 75776, "total_tokens": 100115, "elapsed_ms": 34300 },
        "serving_session": { "completed_request_count": 1, "average_generation_tok_per_second": 56.0 },
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [1024, 4096],
          "gpu_memory_saved_bytes": 901943132,
          "state": "ready",
          "loaded_bucket_count": 1,
          "images_encoded_count": 1,
          "visual_tokens_encoded_count": 966,
          "total_encode_ms": 1995
        },
        "neural_engine_prefill": {
          "state": "concurrent_overlap",
          "slice_name": "shared_expert+in_proj_z",
          "layer_count": 80,
          "loaded_layer_count": 80,
          "tile_token_count": 512,
          "weight_encoding": "fp16+pre_scaled_w8a8",
          "prefill_flops_share_percent": 17,
          "weight_payload_bytes": 587984475,
          "offloaded_tokens_count": 75776,
          "total_ane_predict_ms": 5800
        }
      }
      """)
    let liveVisionOverlapCard = try XCTUnwrap(liveVisionOverlapPrefillDoc.neuralEngineCardPresentation)
    XCTAssertEqual(liveVisionOverlapCard.statusBadge, "OVERLAP · LIVE")
    XCTAssertEqual(liveVisionOverlapCard.siliconRows[1].primaryValue, "Parallel with ANE")
    XCTAssertFalse(liveVisionOverlapCard.siliconRows[1].primaryValue.contains("56"))

    let view = PopoverNeuralEngineCard(presentation: combinedCard)
      .frame(width: PopoverLayout.contentWidth)
    let fittedSize = NSHostingView(rootView: view).fittingSize
    XCTAssertGreaterThan(fittedSize.height, 90)
    XCTAssertLessThan(fittedSize.height, 180)

    // Hybrid vision model with thermal offload switched off keeps vision ready.
    let visionOffDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "neural_engine_prefill_mode": "off",
        "loaded_model_supports_neural_engine_thermal_offload": true,
        "serving_session": { "completed_request_count": 1, "average_generation_tok_per_second": 103.0 },
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [256, 576, 1024, 2304, 4096],
          "gpu_memory_saved_bytes": 901943132,
          "state": "ready",
          "loaded_bucket_count": 0,
          "images_encoded_count": 0,
          "visual_tokens_encoded_count": 0,
          "total_encode_ms": 0
        },
        "neural_engine_prefill": { "state": "off" }
      }
      """)
    let visionOffCard = try XCTUnwrap(visionOffDoc.neuralEngineCardPresentation)
    XCTAssertEqual(visionOffCard.statusBadge, "GPU ONLY")
    XCTAssertEqual(visionOffCard.siliconRows[0].primaryValue, "Prompt offload off")
    XCTAssertEqual(visionOffCard.siliconRows[0].secondaryDetail, "Vision ready (−0.84 GB GPU)")
    XCTAssertEqual(visionOffCard.siliconRows[1].primaryValue, "103 tok/s · All text prefill")

    // Standalone text hybrid with thermal offload switched off directs back to Observatory.
    let disabledHybridDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "Qwen4-35B-A3B-Text-ANE",
        "neural_engine_prefill_mode": "off",
        "loaded_model_supports_neural_engine_thermal_offload": true,
        "neural_engine_prefill": { "state": "off" }
      }
      """)
    let disabledCard = try XCTUnwrap(disabledHybridDoc.neuralEngineCardPresentation)
    XCTAssertEqual(disabledCard.statusBadge, "GPU ONLY")
    XCTAssertEqual(disabledCard.siliconRows[0].primaryValue, "Prompt offload off")
    XCTAssertEqual(disabledCard.siliconRows[0].secondaryDetail, "Re-enable in Observatory")

    // Standalone thermal offload actively running prompt processing.
    let standaloneDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "prompt_processing",
        "ready_model_id": "Qwen4-35B-A3B-Text-ANE",
        "neural_engine_prefill": {
          "state": "thermal_offload",
          "slice_name": "mixer_out",
          "layer_count": 40,
          "loaded_layer_count": 40,
          "tile_token_count": 512,
          "weight_encoding": "pre_scaled_w8a8",
          "prefill_flops_share_percent": 12,
          "weight_payload_bytes": 335544320,
          "offloaded_tokens_count": 0,
          "total_ane_predict_ms": 0
        }
      }
      """)
    let standaloneCard = try XCTUnwrap(standaloneDoc.neuralEngineCardPresentation)
    XCTAssertEqual(standaloneCard.statusBadge, "OFFLOAD · LIVE")
    XCTAssertTrue(standaloneCard.isLiveActive)
    XCTAssertEqual(standaloneCard.siliconRows[0].primaryValue, "Thermal offload")
    XCTAssertEqual(standaloneCard.siliconRows[1].primaryValue, "Rests on ANE tiles")
  }

  func test_should_present_concurrent_overlap_and_surface_unavailable_prefill_beside_vision()
    throws
  {
    let overlapWithVisionDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "prompt_processing",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "neural_engine_prefill_mode": "on",
        "loaded_model_supports_neural_engine_thermal_offload": true,
        "astro_ssd_prompt_cache": { "active": true },
        "serving_session": { "completed_request_count": 3, "average_generation_tok_per_second": 108.0 },
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [1024, 4096],
          "gpu_memory_saved_bytes": 901943132,
          "state": "ready",
          "loaded_bucket_count": 0,
          "images_encoded_count": 0,
          "visual_tokens_encoded_count": 0,
          "total_encode_ms": 0
        },
        "neural_engine_prefill": {
          "state": "concurrent_overlap",
          "slice_name": "shared_expert+in_proj_z",
          "layer_count": 70,
          "loaded_layer_count": 70,
          "tile_token_count": 512,
          "weight_encoding": "fp16+pre_scaled_w8a8",
          "prefill_flops_share_percent": 14,
          "weight_payload_bytes": 471859200,
          "offloaded_tokens_count": 4096,
          "total_ane_predict_ms": 165
        }
      }
      """)

    let overlapCard = try XCTUnwrap(overlapWithVisionDoc.neuralEngineCardPresentation)
    XCTAssertEqual(overlapCard.statusBadge, "OVERLAP · LIVE")
    XCTAssertTrue(overlapCard.isLiveActive)
    XCTAssertEqual(overlapCard.siliconRows[0].primaryValue, "Vision · Prompt overlap")
    XCTAssertEqual(overlapCard.siliconRows[0].secondaryDetail, "Running alongside GPU · −0.84 GB GPU")
    XCTAssertEqual(
      overlapWithVisionDoc.neuralEnginePrefill?.metricTitle(showsEstimate: false),
      "Concurrent overlap · 4,096 tok")

    let view = PopoverNeuralEngineCard(presentation: overlapCard)
      .frame(width: PopoverLayout.contentWidth)
    let fittedSize = NSHostingView(rootView: view).fittingSize
    XCTAssertGreaterThan(fittedSize.height, 90)
    XCTAssertLessThan(fittedSize.height, 180)

    // Hybrid vision model whose prefill fell back to unavailable surfaces that explicitly (#3684).
    let visionPrefillUnavailableDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "neural_engine_prefill_mode": "on",
        "loaded_model_supports_neural_engine_thermal_offload": true,
        "serving_session": { "completed_request_count": 1, "average_generation_tok_per_second": 98.0 },
        "neural_engine_vision": {
          "layer_count": 27,
          "weight_encoding": "fp16",
          "patch_buckets": [1024, 4096],
          "gpu_memory_saved_bytes": 901943132,
          "state": "ready",
          "loaded_bucket_count": 0,
          "images_encoded_count": 0,
          "visual_tokens_encoded_count": 0,
          "total_encode_ms": 0
        },
        "neural_engine_prefill": {
          "state": "unavailable",
          "reason": "insufficient memory headroom"
        }
      }
      """)
    let unavailableVisionCard = try XCTUnwrap(visionPrefillUnavailableDoc.neuralEngineCardPresentation)
    XCTAssertEqual(unavailableVisionCard.statusBadge, "VISION ONLY")
    XCTAssertEqual(unavailableVisionCard.siliconRows[0].primaryValue, "Vision · Prefill on GPU")
    XCTAssertEqual(
      unavailableVisionCard.siliconRows[0].secondaryDetail,
      "Prefill unavailable · −0.84 GB GPU")
    XCTAssertEqual(unavailableVisionCard.siliconRows[1].primaryValue, "98 tok/s · All text prefill")
    XCTAssertTrue(unavailableVisionCard.accessibilitySummary.contains("insufficient memory headroom"))

    // Upgraded v1.2 thermal offload (Attention-IN + Shared Expert, 80L) reports its real slice title.
    let hybridThermalDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "Qwen4-35B-A3B-Text-ANE",
        "neural_engine_prefill_mode": "on",
        "loaded_model_supports_neural_engine_thermal_offload": true,
        "neural_engine_prefill": {
          "state": "thermal_offload",
          "slice_name": "attn_in+shared_expert",
          "layer_count": 80,
          "loaded_layer_count": 80,
          "tile_token_count": 512,
          "weight_encoding": "pre_scaled_w8a8+fp16",
          "prefill_flops_share_percent": 37,
          "weight_payload_bytes": 1181116006,
          "offloaded_tokens_count": 8192,
          "total_ane_predict_ms": 406
        }
      }
      """)
    let hybridThermalCard = try XCTUnwrap(hybridThermalDoc.neuralEngineCardPresentation)
    XCTAssertEqual(hybridThermalCard.statusBadge, "THERMAL OFFLOAD")
    XCTAssertEqual(hybridThermalCard.siliconRows[0].primaryValue, "Thermal offload")
  }

  func test_should_resolve_neural_engine_emerald_and_ink_for_light_and_dark_appearances() throws {
    let lightAppearance = try XCTUnwrap(NSAppearance(named: .aqua))
    let darkAppearance = try XCTUnwrap(NSAppearance(named: .darkAqua))

    XCTAssertEqual(
      AstronomicalBrandPalette.resolveNeuralEngine(for: lightAppearance),
      AstronomicalBrandPalette.lightAppearanceNeuralEngine)
    XCTAssertEqual(
      AstronomicalBrandPalette.resolveNeuralEngine(for: darkAppearance),
      AstronomicalBrandPalette.darkAppearanceNeuralEngine)
    XCTAssertEqual(
      AstronomicalBrandPalette.resolveNeuralEngineInk(for: lightAppearance),
      AstronomicalBrandPalette.lightAppearanceNeuralEngineInk)
    XCTAssertEqual(
      AstronomicalBrandPalette.resolveNeuralEngineInk(for: darkAppearance),
      AstronomicalBrandPalette.darkAppearanceNeuralEngineInk)
  }

  func test_should_present_pipelined_vision_during_gpu_prompt_prefill_as_parallel_instead_of_free_gpu()
    throws
  {
    let pipelinedStatus: [String: Any] = [
      "status": "ready",
      "activity": "prompt_processing",
      "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
      "progress": [
        "phase": "target",
        "processed_tokens": 68_205,
        "total_tokens": 269_656,
        "elapsed_ms": 64_600,
      ],
      "neural_engine_vision": [
        "layer_count": 27,
        "weight_encoding": "fp16",
        "patch_buckets": [1024, 2304, 4096],
        "gpu_memory_saved_bytes": 901_720_481,
        "state": "encoding",
        "active_bucket_patches": 2304,
        "loaded_bucket_count": 2,
        "images_encoded_count": 14,
        "visual_tokens_encoded_count": 8400,
        "total_encode_ms": 11_900,
      ],
    ]
    let encodedData = try JSONSerialization.data(withJSONObject: pipelinedStatus)
    let decodedDoc = try JSONDecoder().decode(DaemonStatusDocument.self, from: encodedData)
    let card = try XCTUnwrap(decodedDoc.neuralEngineCardPresentation)

    XCTAssertEqual(card.statusBadge, "ENCODING · 2.3K")
    XCTAssertEqual(card.siliconRows[0].primaryValue, "Encoding 2,304p image")
    XCTAssertEqual(card.siliconRows[0].secondaryDetail, "Pipelined with GPU · 14 done")
    XCTAssertEqual(card.siliconRows[1].primaryValue, "Parallel with ANE vision")

    // Boundary: upfront non-pipelined encoding (`phase == "encoding_images"`) still reports free GPU.
    var upfrontStatus = pipelinedStatus
    upfrontStatus["progress"] = [
      "phase": "encoding_images",
      "completed_steps": 1,
      "total_steps": 4,
      "elapsed_ms": 900,
    ]
    let upfrontData = try JSONSerialization.data(withJSONObject: upfrontStatus)
    let upfrontDoc = try JSONDecoder().decode(DaemonStatusDocument.self, from: upfrontData)
    let upfrontCard = try XCTUnwrap(upfrontDoc.neuralEngineCardPresentation)
    XCTAssertEqual(upfrontCard.siliconRows[1].primaryValue, "Free during vision pass")
  }
}
