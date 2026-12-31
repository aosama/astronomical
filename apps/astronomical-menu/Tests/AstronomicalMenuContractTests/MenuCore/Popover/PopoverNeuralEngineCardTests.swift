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

  func test_should_present_idle_hybrid_ane_vision_tower_in_everyday_card_and_fit_popover_width()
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
    XCTAssertEqual(card.statusBadge, "27L · 0 MB IDLE")
    XCTAssertFalse(card.isLiveActive)
    XCTAssertEqual(card.siliconChips.count, 3)
    XCTAssertEqual(card.siliconChips[0].primaryValue, "27L Vision")
    XCTAssertEqual(card.siliconChips[0].secondaryDetail, "-0.83 GB GPU")
    XCTAssertEqual(card.siliconChips[1].primaryValue, "92 tok/s")
    XCTAssertEqual(card.siliconChips[2].primaryValue, "Prompt cache")
    XCTAssertEqual(card.bucketIndicators.map(\.shortLabel), ["256", "576", "1K", "2.3K", "4.1K"])
    XCTAssertTrue(card.bucketIndicators.allSatisfy { $0.visualState == .standby })
    XCTAssertEqual(card.detailFootnote, "5 buckets · -0.83 GB GPU · 0 MB idle")

    let view = PopoverNeuralEngineCard(presentation: card)
      .frame(width: PopoverLayout.contentWidth)
    let fittedSize = NSHostingView(rootView: view).fittingSize
    XCTAssertGreaterThan(fittedSize.height, 60)
    XCTAssertLessThan(fittedSize.height, 145)
  }

  func test_should_highlight_active_bucket_and_live_menu_bar_title_while_encoding_on_ane() throws {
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
    XCTAssertEqual(card.statusBadge, "ENCODING · 1,024p")
    XCTAssertTrue(card.isLiveActive)
    XCTAssertEqual(
      card.bucketIndicators.first(where: { $0.patchCount == 1024 })?.visualState,
      .active)
    XCTAssertEqual(card.detailFootnote, "Running 27L ViT on ANE (1,024p) · GPU free")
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
    XCTAssertEqual(card.statusBadge, "27L · 0 MB IDLE")
    XCTAssertEqual(card.siliconChips[0].secondaryDetail, "3 img · 29 ms")
    XCTAssertEqual(
      card.bucketIndicators.first(where: { $0.patchCount == 4096 })?.visualState,
      .lastUsed)
    XCTAssertEqual(card.detailFootnote, "3 images · 3,072 vis tok · last 29 ms · 0 MB idle")
  }

  func test_should_present_pure_ane_and_dual_prefill_models_in_card() throws {
    let pureAne = try decodeStatus(
      #"{"status":"ready","activity":"generating","ready_model_id":"Bonsai-ANE","neural_engine_prefill":{"state":"active"}}"#
    )
    let pureCard = try XCTUnwrap(pureAne.neuralEngineCardPresentation)
    XCTAssertEqual(pureCard.statusBadge, "100% ANE · 0% GPU")
    XCTAssertTrue(pureCard.isLiveActive)
    XCTAssertEqual(pureCard.siliconChips[1].primaryValue, "0% GPU")

    let dualPrefill = try decodeStatus(
      #"{"status":"ready","activity":"idle","ready_model_id":"Qwen-Dense","neural_engine_prefill":{"state":"active","measured_speed_percent":128}}"#
    )
    let dualCard = try XCTUnwrap(dualPrefill.neuralEngineCardPresentation)
    XCTAssertEqual(dualCard.statusBadge, "ENGAGED · 1.28×")
    XCTAssertFalse(dualCard.isLiveActive)
  }

  func test_should_present_combined_ane_vision_and_thermal_offload_and_standalone_thermal_offload()
    throws
  {
    let combinedDoc = try decodeStatus(
      """
      {
        "status": "ready",
        "activity": "idle",
        "ready_model_id": "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        "astro_ssd_prompt_cache": { "active": true },
        "serving_session": { "completed_request_count": 2, "average_generation_tok_per_second": 91.2 },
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
          "offloaded_tokens_count": 4608,
          "total_ane_predict_ms": 158
        }
      }
      """)
    let combinedCard = try XCTUnwrap(combinedDoc.neuralEngineCardPresentation)
    XCTAssertEqual(combinedCard.statusBadge, "27L VIT + 40L OUT")
    XCTAssertEqual(combinedCard.siliconChips[0].primaryValue, "27L ViT + 40L")
    XCTAssertEqual(combinedCard.siliconChips[0].secondaryDetail, "4,608 tok · 158 ms")
    XCTAssertTrue(combinedCard.detailFootnote.contains("4,608 prompt tok offloaded"))
    XCTAssertEqual(combinedCard.thermalOffloadControl?.isEnabled, true)
    XCTAssertEqual(combinedCard.thermalOffloadControl?.title, "Thermal offload (40L)")

    let view = PopoverNeuralEngineCard(presentation: combinedCard)
      .frame(width: PopoverLayout.contentWidth)
    let fittedSize = NSHostingView(rootView: view).fittingSize
    XCTAssertGreaterThan(fittedSize.height, 80)
    XCTAssertLessThan(fittedSize.height, 195)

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
    XCTAssertEqual(disabledCard.statusBadge, "OFF · GPU ONLY")
    XCTAssertEqual(disabledCard.thermalOffloadControl?.isEnabled, false)
    XCTAssertEqual(disabledCard.thermalOffloadControl?.subtitle, "Off · all text prefill on GPU")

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
    XCTAssertEqual(standaloneCard.statusBadge, "THERMAL OFFLOAD · 40L")
    XCTAssertTrue(standaloneCard.isLiveActive)
    XCTAssertEqual(standaloneCard.siliconChips[0].primaryValue, "40L Mixer OUT")
    XCTAssertEqual(standaloneCard.siliconChips[1].secondaryDetail, "Rests on ANE tiles")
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
}
