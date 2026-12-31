import XCTest

@testable import AstronomicalMenuCore

final class ModelLoadInFlightPresentationTests: XCTestCase {
  private func statusDocument(
    status: String = "ready", activity: String = "idle", modelLoadInFlightJSON: String
  ) throws -> DaemonStatusDocument {
    try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"{"status":"\#(status)","activity":"\#(activity)","model_load_in_flight":\#(modelLoadInFlightJSON)}"#
          .utf8)
    )
  }

  private let namedLoadJSON = #"{"model_id":"second-model"}"#
  private let unnamedLoadJSON = #"{"model_id":null}"#

  // A model swap keeps reporting "ready" with "idle" activity, which used to render as nothing at
  // all: the reported silence this presentation exists to end.
  func test_should_describe_a_load_while_the_status_still_reads_ready() throws {
    let statusDocument = try statusDocument(modelLoadInFlightJSON: namedLoadJSON)

    XCTAssertEqual(statusDocument.menuBarActivityTitle, "Loading model")
    XCTAssertEqual(statusDocument.phaseTitle, "Loading")
    XCTAssertEqual(statusDocument.flightTitle, "Loading the model")
    XCTAssertEqual(statusDocument.progressTitle, "Loading the model")
    XCTAssertEqual(statusDocument.elapsedTimeMetricTitle, "Elapsed")
    XCTAssertEqual(statusDocument.elapsedTimeTitle, "In progress")
    XCTAssertFalse(statusDocument.showsProgressBar)
  }

  // During a swap the daemon still names the model the worker has already dropped.
  func test_should_stop_describing_the_previous_model_during_a_swap() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"""
        {"status":"ready","activity":"idle","ready_model_id":"first-model",
        "ready_model_size_bytes":1073741824,"model_load_in_flight":{"model_id":"second-model"}}
        """#.utf8)
    )

    XCTAssertEqual(statusDocument.modelLoadInFlight?.headlineTitle, "Loading second-model")
    XCTAssertEqual(statusDocument.modelFootprintTitle, "Being prepared")
    XCTAssertEqual(statusDocument.modelDiskSizeTitle, "Being prepared")
  }

  func test_should_keep_loaded_size_and_residency_when_preparing_buckets_for_same_model() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self,
      from: Data(
        #"""
        {"status":"ready","activity":"prompt_processing","ready_model_id":"Ternary-Bonsai-2-2B-ANE",
        "ready_model_size_bytes":2770253905,
        "model_load_in_flight":{"model_id":"Ternary-Bonsai-2-2B-ANE","stage":"compiling_neural_engine","completed_units":2,"total_units":4,"elapsed_millis":7000}}
        """#.utf8)
    )

    XCTAssertEqual(statusDocument.modelLoadInFlight?.headlineTitle, "Compiling Ternary-Bonsai-2-2B-ANE")
    XCTAssertEqual(statusDocument.modelFootprintTitle, "All in RAM")
    XCTAssertEqual(statusDocument.modelDiskSizeTitle, "2.58 GB")
  }

  func test_should_name_a_load_generically_when_the_model_is_not_reported() throws {
    let statusDocument = try statusDocument(modelLoadInFlightJSON: unnamedLoadJSON)

    XCTAssertEqual(statusDocument.modelLoadInFlight?.headlineTitle, "Loading a model")
  }

  func test_should_treat_a_document_without_the_field_as_no_load() throws {
    let statusDocument = try JSONDecoder().decode(
      DaemonStatusDocument.self, from: Data(#"{"status":"ready","activity":"idle"}"#.utf8))

    XCTAssertFalse(statusDocument.isLoadingModel)
  }

  func test_should_fall_back_to_the_usual_titles_with_no_load_in_flight() throws {
    let statusDocument = try statusDocument(modelLoadInFlightJSON: "null")

    XCTAssertNil(statusDocument.modelLoadInFlight)
    XCTAssertEqual(statusDocument.menuBarActivityTitle, "")
    XCTAssertEqual(statusDocument.flightTitle, "Standing by")
    XCTAssertEqual(statusDocument.phaseTitle, "Ready")
  }

  func test_should_not_treat_a_load_as_an_active_request() throws {
    let statusDocument = try statusDocument(modelLoadInFlightJSON: namedLoadJSON)

    XCTAssertFalse(statusDocument.isActive)
  }

  func test_should_show_percentage_progress_bar_and_glyph_when_load_reports_units() throws {
    let statusDocument = try statusDocument(
      status: "loading",
      modelLoadInFlightJSON:
        #"{"model_id":"bonsai-ane","completed_units":2,"total_units":4,"elapsed_millis":12400}"#)

    XCTAssertEqual(statusDocument.menuBarActivityTitle, "Loading 50%")
    XCTAssertEqual(statusDocument.flightTitle, "Loading the model · 50%")
    XCTAssertEqual(statusDocument.progressTitle, "50% · 2 / 4")
    XCTAssertEqual(statusDocument.elapsedTimeTitle, "12.4 s")
    XCTAssertTrue(statusDocument.showsProgressBar)
    XCTAssertEqual(statusDocument.progressCompletedUnitCount, 2)
    XCTAssertEqual(statusDocument.progressTotalUnitCount, 4)
    XCTAssertEqual(statusDocument.menuBarGlyph(engineIsDown: false).completedProgressStepCount, 8)
  }

  func test_should_pad_single_digit_load_percentage_and_clamp_overflow_at_boundaries() throws {
    let startDocument = try statusDocument(
      status: "loading",
      modelLoadInFlightJSON:
        #"{"model_id":"bonsai-ane","completed_units":0,"total_units":5,"elapsed_millis":0}"#)

    XCTAssertEqual(startDocument.menuBarActivityTitle, "Loading \u{2007}0%")
    XCTAssertEqual(startDocument.progressTitle, "0% · 0 / 5")
    XCTAssertEqual(startDocument.elapsedTimeTitle, "0.0 s")
    XCTAssertTrue(startDocument.showsProgressBar)
    XCTAssertEqual(startDocument.menuBarGlyph(engineIsDown: false).completedProgressStepCount, 0)

    let overflowDocument = try statusDocument(
      status: "loading",
      modelLoadInFlightJSON:
        #"{"model_id":"bonsai-ane","completed_units":7,"total_units":5,"elapsed_millis":28100}"#)

    XCTAssertEqual(overflowDocument.menuBarActivityTitle, "Loading 100%")
    XCTAssertEqual(overflowDocument.progressTitle, "100% · 5 / 5")
    XCTAssertEqual(
      overflowDocument.menuBarGlyph(engineIsDown: false).completedProgressStepCount,
      menuBarGlyphProgressStepCount)
  }

  func test_should_fall_back_to_indeterminate_load_presentation_when_total_units_is_zero() throws {
    let degenerateDocument = try statusDocument(
      status: "loading",
      modelLoadInFlightJSON:
        #"{"model_id":"bonsai-ane","completed_units":0,"total_units":0}"#)

    XCTAssertEqual(degenerateDocument.menuBarActivityTitle, "Loading model")
    XCTAssertEqual(degenerateDocument.progressTitle, "Loading the model")
    XCTAssertEqual(degenerateDocument.elapsedTimeTitle, "In progress")
    XCTAssertFalse(degenerateDocument.showsProgressBar)
    XCTAssertNil(degenerateDocument.menuBarGlyph(engineIsDown: false).completedProgressStepCount)
  }

  func test_should_name_neural_engine_compilation_stage_instead_of_generic_loading() throws {
    let compilingDocument = try statusDocument(
      status: "ready",
      activity: "prompt_processing",
      modelLoadInFlightJSON:
        #"{"model_id":"Ternary-Bonsai-2-2B-ANE","stage":"compiling_neural_engine","completed_units":3,"total_units":4,"elapsed_millis":18500}"#)

    XCTAssertEqual(compilingDocument.modelLoadInFlight?.headlineTitle, "Compiling Ternary-Bonsai-2-2B-ANE")
    XCTAssertEqual(compilingDocument.menuBarActivityTitle, "Compiling 75%")
    XCTAssertEqual(compilingDocument.phaseTitle, "Compiling")
    XCTAssertEqual(compilingDocument.flightTitle, "Compiling for Neural Engine · 75%")
    XCTAssertEqual(compilingDocument.progressTitle, "75% · 3 / 4")
    XCTAssertEqual(compilingDocument.elapsedTimeTitle, "18.5 s")
    XCTAssertTrue(compilingDocument.showsProgressBar)
    XCTAssertFalse(compilingDocument.showsIndeterminateProgressBar)
    XCTAssertTrue(compilingDocument.usesNeuralEngineProgressTint)

    let indeterminateCompilingDocument = try statusDocument(
      status: "loading",
      modelLoadInFlightJSON:
        #"{"model_id":null,"stage":"compiling_neural_engine"}"#)

    XCTAssertEqual(indeterminateCompilingDocument.modelLoadInFlight?.headlineTitle, "Compiling a model")
    XCTAssertEqual(indeterminateCompilingDocument.menuBarActivityTitle, "Compiling…")
    XCTAssertEqual(indeterminateCompilingDocument.flightTitle, "Compiling for Neural Engine")
    XCTAssertEqual(indeterminateCompilingDocument.progressTitle, "Compiling for Neural Engine")
    XCTAssertFalse(indeterminateCompilingDocument.showsProgressBar)
    XCTAssertTrue(indeterminateCompilingDocument.showsIndeterminateProgressBar)
    XCTAssertTrue(indeterminateCompilingDocument.usesNeuralEngineProgressTint)
  }
}
