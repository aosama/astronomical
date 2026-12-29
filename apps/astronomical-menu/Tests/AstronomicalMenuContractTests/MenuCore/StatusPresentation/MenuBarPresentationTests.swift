import XCTest

@testable import AstronomicalMenuCore

final class MenuBarPresentationTests: XCTestCase {
  private func statusDocument(
    activity: String, progressJSON: String?, showsProgressAndSpeed: Bool = false
  ) throws -> DaemonStatusDocument {
    let servingSession =
      "{\"completed_request_count\":0,\"total_prompt_token_count\":0,\"total_reused_prompt_token_count\":0,\"target_prompt_work_token_count\":0,\"target_reused_prompt_work_token_count\":0,\"average_prefill_tok_per_second\":0,\"average_generation_tok_per_second\":0}"
    let progressField = progressJSON.map { ",\"progress\":\($0)" } ?? ""
    let statusJSON =
      "{\"status\":\"ready\",\"activity\":\"\(activity)\",\"ready_model_id\":\"qwen-35b\",\"menu_bar_shows_progress_and_speed\":\(showsProgressAndSpeed)\(progressField),\"serving_session\":\(servingSession)}"
    return try JSONDecoder().decode(DaemonStatusDocument.self, from: Data(statusJSON.utf8))
  }

  private func generatingPresentation(showsProgressAndSpeed: Bool = false) throws
    -> MenuBarPresentation
  {
    MenuBarPresentation(
      statusDocument: try statusDocument(
        activity: "generating",
        progressJSON:
          "{\"phase\":\"generation\",\"processed_tokens\":688,\"total_tokens\":65535,\"elapsed_ms\":10000}",
        showsProgressAndSpeed: showsProgressAndSpeed),
      engineIsDown: false)
  }

  func test_should_show_only_the_icon_unless_the_person_asked_for_text() throws {
    XCTAssertEqual(
      menuBarTitleToShow(
        presentation: try generatingPresentation(), isDevelopmentChannel: false), "")
  }

  func test_should_show_a_whole_number_speed_when_the_person_asked_for_text() throws {
    XCTAssertEqual(
      menuBarTitleToShow(
        presentation: try generatingPresentation(showsProgressAndSpeed: true),
        isDevelopmentChannel: false), " 69 tok/s")
  }

  func test_should_show_no_text_when_idle_even_with_text_switched_on() throws {
    let idlePresentation = MenuBarPresentation(
      statusDocument: try statusDocument(
        activity: "idle", progressJSON: nil, showsProgressAndSpeed: true), engineIsDown: false)
    XCTAssertEqual(
      menuBarTitleToShow(presentation: idlePresentation, isDevelopmentChannel: false), "")
  }

  func test_should_always_label_the_development_build() throws {
    XCTAssertEqual(
      menuBarTitleToShow(
        presentation: try generatingPresentation(), isDevelopmentChannel: true), " DEV")
    XCTAssertEqual(
      menuBarTitleToShow(
        presentation: try generatingPresentation(showsProgressAndSpeed: true),
        isDevelopmentChannel: true), " DEV · 69 tok/s")
  }

  func test_should_name_a_stopped_engine_although_the_text_switch_is_off() {
    let stoppedPresentation = MenuBarPresentation(statusDocument: .unavailable, engineIsDown: true)
    XCTAssertEqual(
      menuBarTitleToShow(presentation: stoppedPresentation, isDevelopmentChannel: false),
      " Not running")
    XCTAssertEqual(stoppedPresentation.glyph, MenuBarGlyph(state: .engineNotRunning))
    XCTAssertEqual(
      stoppedPresentation.toolTip(buildTitle: "Astronomical 1.0"),
      "The engine is not running. Click, then choose Restart server.\nAstronomical 1.0")
  }

  func test_should_pad_short_counts_to_a_steady_width() {
    XCTAssertEqual(steadyWidthCount(7, minimumDigitCount: 2), "\u{2007}7")
    XCTAssertEqual(steadyWidthCount(68, minimumDigitCount: 2), "68")
    XCTAssertEqual(steadyWidthCount(1076, minimumDigitCount: 3), "1076")
    XCTAssertEqual(steadyWidthCount(0, minimumDigitCount: 0), "0")
  }

  func test_should_say_what_is_happening_in_the_tooltip() throws {
    XCTAssertEqual(
      try statusDocument(activity: "idle", progressJSON: nil)
        .menuBarStateSentence(engineIsDown: false), "qwen-35b · All in RAM")
    XCTAssertEqual(
      try generatingPresentation().stateSentence, "Generating · 68.8 tok/s")
    XCTAssertEqual(
      DaemonStatusDocument.unavailable.menuBarStateSentence(engineIsDown: false), "Starting")
    XCTAssertEqual(MenuBarPresentation.launching.glyph, MenuBarGlyph(state: .idle))
  }

  func test_should_surface_live_ngram_database_activity_even_when_no_chat_model_is_resident() throws {
    let servingSession =
      "{\"completed_request_count\":0,\"total_prompt_token_count\":0,\"total_reused_prompt_token_count\":0,\"target_prompt_work_token_count\":0,\"target_reused_prompt_work_token_count\":0,\"average_prefill_tok_per_second\":0,\"average_generation_tok_per_second\":0}"
    let determinateJSON =
      "{\"status\":\"ready\",\"activity\":\"ngram_database\",\"menu_bar_shows_progress_and_speed\":true,\"progress\":{\"phase\":\"ngram_database\",\"completed_steps\":65,\"total_steps\":100,\"elapsed_ms\":42000,\"model_id\":\"Qwen4-Custom\",\"operation\":\"Refining N-gram facts\",\"detail\":\"[compile 65% 4bit-STE] Step 4/6\"},\"serving_session\":\(servingSession)}"
    let determinateDoc = try JSONDecoder().decode(
      DaemonStatusDocument.self, from: Data(determinateJSON.utf8))
    let determinatePres = MenuBarPresentation(statusDocument: determinateDoc, engineIsDown: false)
    XCTAssertTrue(determinateDoc.isActive)
    XCTAssertEqual(determinatePres.glyph.state, .generating)
    XCTAssertEqual(determinatePres.glyph.completedProgressStepCount, 10)
    XCTAssertEqual(determinateDoc.flightTitle, "Refining N-gram facts · 65%")
    XCTAssertEqual(determinateDoc.modelFootprintTitle, "N-gram GPU job active")
    XCTAssertEqual(determinateDoc.progressTitle, "65% · [compile 65% 4bit-STE] Step 4/6")
    XCTAssertEqual(
      menuBarTitleToShow(presentation: determinatePres, isDevelopmentChannel: true),
      " DEV · N-Gram 65%")

    let indeterminateJSON =
      "{\"status\":\"ready\",\"activity\":\"ngram_database\",\"menu_bar_shows_progress_and_speed\":true,\"progress\":{\"phase\":\"ngram_database\",\"completed_steps\":0,\"total_steps\":0,\"elapsed_ms\":5000,\"model_id\":\"Qwen4-Custom\",\"operation\":\"Teaching N-gram fact\",\"detail\":\"Loading model…\"},\"serving_session\":\(servingSession)}"
    let indeterminateDoc = try JSONDecoder().decode(
      DaemonStatusDocument.self, from: Data(indeterminateJSON.utf8))
    let indeterminatePres = MenuBarPresentation(
      statusDocument: indeterminateDoc, engineIsDown: false)
    XCTAssertEqual(indeterminatePres.glyph, MenuBarGlyph(state: .generating, completedProgressStepCount: nil))
    XCTAssertFalse(indeterminateDoc.showsProgressBar)
    XCTAssertEqual(indeterminateDoc.flightTitle, "Teaching N-gram fact")
    XCTAssertEqual(
      menuBarTitleToShow(presentation: indeterminatePres, isDevelopmentChannel: false),
      " N-Gram…")
  }
}
