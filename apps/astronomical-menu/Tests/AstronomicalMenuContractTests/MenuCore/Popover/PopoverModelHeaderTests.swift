import AppKit
import SwiftUI
import XCTest

@testable import AstronomicalMenuCore

@MainActor
final class PopoverModelHeaderTests: XCTestCase {
  private func statusDocument(
    readyModelIdentifier: String?,
    activity: String = "prompt_processing",
    inFlightModelIdentifier: String? = nil,
    status: String = "ready",
    unloadingModelIdentifier: String? = nil
  ) throws -> DaemonStatusDocument {
    let readyModelField = readyModelIdentifier.map { "\"\($0)\"" } ?? "null"
    let inFlightField =
      inFlightModelIdentifier.map { ",\"model_load_in_flight\":{\"model_id\":\"\($0)\"}" } ?? ""
    let unloadingField =
      unloadingModelIdentifier.map { ",\"unloading_model_id\":\"\($0)\"" } ?? ""
    let statusJSON =
      "{\"status\":\"\(status)\",\"activity\":\"\(activity)\",\"ready_model_id\":\(readyModelField)\(inFlightField)\(unloadingField)}"
    return try JSONDecoder().decode(DaemonStatusDocument.self, from: Data(statusJSON.utf8))
  }

  private func fittedHeaderHeight(_ statusDocument: DaemonStatusDocument) -> CGFloat {
    let header = PopoverModelHeader(
      applicationIdentity: testApplicationIdentity(channel: .development),
      statusDocument: statusDocument
    )
    .font(PopoverTypography.body)
    .frame(width: PopoverLayout.contentWidth)
    return NSHostingView(rootView: header).fittingSize.height
  }

  func test_should_fit_a_45_character_model_name_on_one_full_width_line() throws {
    let shortModelHeaderHeight = fittedHeaderHeight(
      try statusDocument(readyModelIdentifier: "Ornith-9B"))
    // The longest identifier in the catalog is 45 characters. It must fit on
    // one line even while the widest status pill, "Prompt processing", shows,
    // which is why the model name has a row of its own.
    let fullWidthModelHeaderHeight = fittedHeaderHeight(
      try statusDocument(readyModelIdentifier: "Ornith-1.5-122B-MLX-mixed-2bit-vision-DFLASH2"))

    XCTAssertEqual(fullWidthModelHeaderHeight, shortModelHeaderHeight, accuracy: 0.5)
  }

  func test_should_wrap_a_longer_model_name_onto_two_lines_instead_of_truncating_on_one() throws {
    let singleLineHeaderHeight = fittedHeaderHeight(
      try statusDocument(readyModelIdentifier: "Ornith-9B"))
    let twoLineIdentifier =
      "organization/Ornith-1.5-122B-MLX-mixed-2bit-vision-DFLASH2-experimental"
    let wrappedHeaderHeight = fittedHeaderHeight(
      try statusDocument(readyModelIdentifier: twoLineIdentifier))

    XCTAssertGreaterThan(wrappedHeaderHeight, singleLineHeaderHeight + 8)
  }

  func test_should_cap_an_extreme_model_name_at_two_lines() throws {
    let twoLineIdentifier =
      "organization/Ornith-1.5-122B-MLX-mixed-2bit-vision-DFLASH2-experimental"
    let twoLineHeaderHeight = fittedHeaderHeight(
      try statusDocument(readyModelIdentifier: twoLineIdentifier))
    let extremeIdentifier = String(repeating: "Ornith-Long-Segment-", count: 12)
    let extremeHeaderHeight = fittedHeaderHeight(
      try statusDocument(readyModelIdentifier: extremeIdentifier))

    XCTAssertEqual(extremeHeaderHeight, twoLineHeaderHeight, accuracy: 0.5)
  }

  func test_should_prefer_in_flight_load_headline_and_fall_back_when_no_model_is_resident() throws {
    let loadingHeader = PopoverModelHeader(
      applicationIdentity: testApplicationIdentity(channel: .development),
      statusDocument: try statusDocument(
        readyModelIdentifier: "Ornith-9B",
        inFlightModelIdentifier: "Ornith-1.5-35B-A3B-OptiQ-4bit-vision-DFLASH2"))
    let idleHeader = PopoverModelHeader(
      applicationIdentity: testApplicationIdentity(channel: .stable),
      statusDocument: try statusDocument(readyModelIdentifier: nil, activity: "idle"))

    XCTAssertTrue(loadingHeader.modelHeadline.contains("Ornith-1.5-35B-A3B-OptiQ-4bit-vision-DFLASH2"))
    XCTAssertEqual(idleHeader.modelHeadline, "No model resident")
  }

  func test_should_name_the_model_being_freed_while_unloading() throws {
    let unloadingHeader = PopoverModelHeader(
      applicationIdentity: testApplicationIdentity(channel: .development),
      statusDocument: try statusDocument(
        readyModelIdentifier: nil,
        activity: "idle",
        status: "unloading",
        unloadingModelIdentifier: "Ornith-9B"))

    XCTAssertEqual(unloadingHeader.modelHeadline, "Unloading Ornith-9B")
  }

  func test_should_fit_every_phase_status_capsule_within_development_header_width_without_clipping()
    throws
  {
    for activity in [
      "prompt_processing",
      "generation_preparation",
      "generating",
      "speaking",
      "transcribing",
      "image_generation",
      "idle",
    ] {
      let header = PopoverModelHeader(
        applicationIdentity: testApplicationIdentity(channel: .development),
        statusDocument: try statusDocument(readyModelIdentifier: "Ornith-9B", activity: activity)
      )
      let unconstrainedWidth = NSHostingView(rootView: header.topStatusBar).fittingSize.width
      XCTAssertLessThanOrEqual(
        unconstrainedWidth,
        PopoverLayout.contentWidth,
        "Development top header bar overflowed PopoverLayout.contentWidth for activity=\(activity)"
      )
    }
  }
}
