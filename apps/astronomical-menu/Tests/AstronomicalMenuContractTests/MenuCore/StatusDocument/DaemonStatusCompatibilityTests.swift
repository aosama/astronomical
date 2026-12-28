import Foundation
import XCTest

@testable import AstronomicalMenuCore

final class DaemonStatusCompatibilityTests: XCTestCase {
  func test_should_decode_image_generation_progress_from_the_public_status_contract() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"image_generation","ready_model_id":"fictional/flux-model","progress":{"phase":"denoising","completed_steps":2,"total_steps":4,"elapsed_ms":1000}}"#.utf8
      )
    )

    XCTAssertEqual(statusDocument.readyModelIdentifier, "fictional/flux-model")
    XCTAssertEqual(statusDocument.progress?.completedUnitCount, 2)
    XCTAssertEqual(statusDocument.progress?.totalUnitCount, 4)
    XCTAssertEqual(statusDocument.progress?.unit, .steps)
  }

  func test_should_decode_a_legacy_status_document_without_new_telemetry_fields() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        """
        {"status":"ready","activity":"idle","ready_model_id":null,"progress":null,"expert_memory_mode":null}
        """.utf8)
    )

    XCTAssertNil(statusDocument.mlxMemorySnapshot)
    XCTAssertNil(statusDocument.application)
    XCTAssertEqual(statusDocument.mlxMemoryCeilingBytes, 0)
    XCTAssertEqual(statusDocument.servingSession.completedRequestCount, 0)
  }

  func test_should_decode_path_safe_duplicate_model_feedback_for_the_menu() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"idle","configuration":{"configured_generation":"configured","resolved_generation":"resolved","effective_generation":"effective","is_effective":false,"restart_required":false,"model_discovery_diagnostics":[{"code":"ambiguous_model_identity","model_id":"shared-model","configured_root_numbers":[1,2]}]}}"#.utf8
      )
    )

    let diagnostic = try XCTUnwrap(statusDocument.configuration?.modelDiscoveryDiagnostics?.first)
    XCTAssertEqual(diagnostic.code, "ambiguous_model_identity")
    XCTAssertEqual(
      diagnostic.message,
      "Model shared-model appears in model folders #1, #2 in your settings. Remove one duplicate folder."
    )
    XCTAssertFalse(diagnostic.message.contains("model_directories"))
    XCTAssertFalse(diagnostic.message.contains("private-root-marker"))
  }

  func test_should_decode_unavailable_model_directory_feedback_for_the_menu() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"idle","configuration":{"configured_generation":"configured","resolved_generation":"resolved","effective_generation":"effective","is_effective":true,"restart_required":false,"model_discovery_diagnostics":[{"code":"unavailable_model_directory","model_id":"","configured_root_numbers":[4]}]}}"#.utf8
      )
    )

    let diagnostic = try XCTUnwrap(statusDocument.configuration?.modelDiscoveryDiagnostics?.first)
    XCTAssertEqual(diagnostic.code, "unavailable_model_directory")
    XCTAssertEqual(diagnostic.configuredRootNumbers, [4])
    XCTAssertEqual(
      diagnostic.message,
      "Model folder #4 in your settings is missing or unreadable. Other models remain available."
    )
    XCTAssertFalse(diagnostic.message.contains("model_directories"))
    XCTAssertFalse(diagnostic.message.contains("private-root-marker"))
  }

  func test_should_pluralize_multiple_unavailable_model_folders_in_menu_feedback() {
    let diagnostic = ModelDiscoveryDiagnosticDocument(
      code: "unavailable_model_directory",
      modelID: "",
      configuredRootNumbers: [1, 3]
    )

    XCTAssertEqual(
      diagnostic.message,
      "Model folders #1, #3 in your settings are missing or unreadable. Other models remain available."
    )
    XCTAssertFalse(diagnostic.message.contains("model_directories"))
  }

  func test_should_fallback_cleanly_when_diagnostic_omits_folder_numbers() {
    let unavailableDiagnostic = ModelDiscoveryDiagnosticDocument(
      code: "unavailable_model_directory",
      modelID: "",
      configuredRootNumbers: []
    )
    let duplicateDiagnostic = ModelDiscoveryDiagnosticDocument(
      code: "ambiguous_model_identity",
      modelID: "shared-model",
      configuredRootNumbers: []
    )

    XCTAssertEqual(
      unavailableDiagnostic.message,
      "A model folder in your settings is missing or unreadable. Other models remain available."
    )
    XCTAssertEqual(
      duplicateDiagnostic.message,
      "Model shared-model appears in multiple model folders in your settings. Remove one duplicate folder."
    )
  }

  func test_should_decode_a_status_document_without_a_predictor_section() throws {
    // The predictor serving surface is retired (#594): a live status document
    // no longer carries a predictor section, and decoding must ignore one if
    // an older worker still publishes it.
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"ready","activity":"idle","predictor":{"runtime":"cpu","training_active":false,"top_k_accuracy_percent":24.7,"pages_avoided_percent":0.0}}"#
          .utf8)
    )
    XCTAssertEqual(statusDocument.status, "ready")
    XCTAssertNil(statusDocument.progress)
  }
}
