import AppKit
import XCTest

@testable import ThinTalkCanvas

/// The chat window's top strip has to act as a title bar even where the
/// conversation scrolls under it: a double-click there zoomed the window until
/// the web view started taking the clicks and selecting words instead.
final class TitlebarStripTests: XCTestCase {
  func test_should_zoom_on_a_mac_that_never_changed_the_setting() {
    XCTAssertEqual(TitlebarDoubleClickAction.from(actionOnDoubleClick: nil, minimizesOnDoubleClick: false), .zoom)
  }

  func test_should_follow_each_double_click_choice_in_system_settings() {
    for (storedChoice, expectedAction) in [
      ("Maximize", TitlebarDoubleClickAction.zoom), ("Fill", .zoom), ("Minimize", .minimize), ("None", .doNothing),
    ] {
      XCTAssertEqual(
        TitlebarDoubleClickAction.from(actionOnDoubleClick: storedChoice, minimizesOnDoubleClick: false), expectedAction,
        storedChoice)
    }
  }

  func test_should_read_the_older_minimise_switch_only_without_the_newer_choice() {
    XCTAssertEqual(TitlebarDoubleClickAction.from(actionOnDoubleClick: nil, minimizesOnDoubleClick: true), .minimize)
    XCTAssertEqual(
      TitlebarDoubleClickAction.from(actionOnDoubleClick: "Maximize", minimizesOnDoubleClick: true), .zoom,
      "the newer choice wins")
  }

  func test_should_treat_an_unknown_future_choice_as_zoom() {
    XCTAssertEqual(
      TitlebarDoubleClickAction.from(actionOnDoubleClick: "Something New", minimizesOnDoubleClick: false), .zoom)
  }

  func test_should_pin_the_strip_to_the_top_edge_at_the_title_bar_height() {
    let canvasBounds = NSRect(x: 0, y: 0, width: 1080, height: 720)

    XCTAssertEqual(
      ConversationCanvasView.titlebarStripFrame(in: canvasBounds, stripHeight: 52, isFlipped: false),
      NSRect(x: 0, y: 668, width: 1080, height: 52))
    XCTAssertEqual(
      ConversationCanvasView.titlebarStripFrame(in: canvasBounds, stripHeight: 52, isFlipped: true),
      NSRect(x: 0, y: 0, width: 1080, height: 52))
  }

  func test_should_have_no_strip_without_a_title_bar_and_never_exceed_the_canvas() {
    let canvasBounds = NSRect(x: 0, y: 0, width: 1080, height: 40)

    XCTAssertEqual(
      ConversationCanvasView.titlebarStripFrame(in: canvasBounds, stripHeight: 0, isFlipped: false).height, 0)
    XCTAssertEqual(
      ConversationCanvasView.titlebarStripFrame(in: canvasBounds, stripHeight: -5, isFlipped: false).height, 0)
    XCTAssertEqual(
      ConversationCanvasView.titlebarStripFrame(in: canvasBounds, stripHeight: 52, isFlipped: false),
      NSRect(x: 0, y: 0, width: 1080, height: 40))
  }

  @MainActor
  func test_should_take_the_first_click_so_it_never_reaches_the_page() {
    XCTAssertTrue(TitlebarStripView().acceptsFirstMouse(for: nil))
  }

  @MainActor
  func test_should_pass_hits_through_interactive_titlebar_regions_and_keep_empty_gaps_draggable() {
    let hostView = NSView(frame: NSRect(x: 0, y: 0, width: 1080, height: 720))
    let strip = TitlebarStripView(frame: NSRect(x: 0, y: 668, width: 1080, height: 52))
    // Top-down interactive tab pill at x=700..880, y=9..43 inside the 52pt strip.
    strip.interactiveRects = [NSRect(x: 700, y: 9, width: 180, height: 34)]
    hostView.addSubview(strip)

    // In unflipped coordinates, top-down y=26 corresponds to local y=26 -> host y=694.
    XCTAssertNil(strip.hitTest(NSPoint(x: 760, y: 694)), "click on tab pill passes through to WKWebView")
    XCTAssertTrue(strip.hitTest(NSPoint(x: 920, y: 694)) === strip, "empty gap to the right of tabs stays draggable")
    XCTAssertTrue(strip.hitTest(NSPoint(x: 200, y: 694)) === strip, "titlebar above chat stays draggable")
    XCTAssertNil(strip.hitTest(NSPoint(x: 200, y: 500)), "points below the strip never match")

    // Flipped coordinate parity check.
    let stripBounds = NSRect(x: 0, y: 0, width: 1080, height: 52)
    XCTAssertTrue(
      TitlebarStripView.isInteractivePoint(
        NSPoint(x: 760, y: 12), in: stripBounds, interactiveRects: strip.interactiveRects, isFlipped: true))
    XCTAssertFalse(
      TitlebarStripView.isInteractivePoint(
        NSPoint(x: 760, y: 12), in: stripBounds, interactiveRects: [NSRect(x: 700, y: 30, width: 180, height: 15)], isFlipped: true))
  }

  func test_should_parse_and_scale_interactive_rects_while_dropping_malformed_entries() {
    let raw: [[String: Any]] = [
      ["x": 600, "y": 8, "width": 140, "height": 34],
      ["x": 10, "y": 10, "width": 0, "height": 20],
      ["x": 10, "y": 10, "width": 20, "height": -5],
      ["x": Double.nan, "y": 10, "width": 20, "height": 20],
      ["x": "bad", "y": 10, "width": 20, "height": 20],
    ]
    let scaled = TitlebarStripView.parseInteractiveRects(from: raw, pageZoom: 1.5)
    XCTAssertEqual(scaled, [NSRect(x: 900, y: 12, width: 210, height: 51)])
    XCTAssertEqual(TitlebarStripView.parseInteractiveRects(from: "not-an-array"), [])
    // Non-positive zoom falls back to 1.0, and excessive region counts are bounded.
    let oversized = (0..<80).map { index -> [String: Any] in ["x": index * 10, "y": 0, "width": 8, "height": 20] }
    XCTAssertEqual(TitlebarStripView.parseInteractiveRects(from: oversized, pageZoom: 0).count, 64)
  }
}
