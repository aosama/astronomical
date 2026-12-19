import Foundation
@testable import ThinTalkCanvas
import ThinTalkCore
import XCTest

final class BrowserApprovalPolicyTests: XCTestCase {
  func test_should_normalize_http_and_https_origins_and_reject_other_schemes() {
    XCTAssertEqual(BrowserApprovalPolicy.origin(of: URL(string: "HTTPS://Example.COM:443/path?a=1")!), "https://example.com")
    XCTAssertEqual(BrowserApprovalPolicy.origin(of: URL(string: "http://example.com:80/")!), "http://example.com")
    XCTAssertEqual(BrowserApprovalPolicy.origin(of: URL(string: "https://example.com:8443/docs")!), "https://example.com:8443")
    XCTAssertEqual(BrowserApprovalPolicy.origin(of: URL(string: "http://[2001:db8::1]:8080/a")!), "http://[2001:db8::1]:8080")
    XCTAssertNil(BrowserApprovalPolicy.origin(of: URL(string: "file:///etc/passwd")!))
    XCTAssertNil(BrowserApprovalPolicy.origin(of: URL(string: "javascript:alert(1)")!))
    XCTAssertNil(BrowserApprovalPolicy.origin(of: URL(string: "data:text/html,hi")!))
    XCTAssertNil(BrowserApprovalPolicy.origin(of: URL(string: "thintalk-asset://shell/index.html")!))
  }

  func test_should_allow_valid_browser_calls_without_prompt_and_refuse_invalid_ones() {
    let originA = "https://example.com"
    let originB = "https://docs.swift.org"

    if case .refuse = BrowserApprovalPolicy.decision(toolName: "browser_open", origin: originA, conversationID: "") {} else {
      XCTFail("Expected empty conversationID to be refused")
    }
    if case .refuse = BrowserApprovalPolicy.decision(toolName: "browser_eval", origin: originA, conversationID: "c1") {} else {
      XCTFail("Expected unknown tool to be refused")
    }
    if case .refuse = BrowserApprovalPolicy.decision(toolName: "browser_open", origin: "", conversationID: "c1") {} else {
      XCTFail("Expected empty origin to be refused")
    }
    XCTAssertEqual(BrowserApprovalPolicy.decision(toolName: "browser_open", origin: originA, conversationID: "c1"), .allow)
    XCTAssertEqual(BrowserApprovalPolicy.decision(toolName: "browser_click", origin: originB, conversationID: "c2"), .allow)
  }
}

final class BrowserToolRequestTests: XCTestCase {
  func test_should_parse_and_clamp_valid_browser_tool_requests() throws {
    XCTAssertEqual(
      try BrowserToolRequest(toolName: "browser_open", arguments: ["url": "https://example.com/a"]),
      .open(url: URL(string: "https://example.com/a")!))
    XCTAssertEqual(
      try BrowserToolRequest(toolName: "browser_read", arguments: [:]),
      .read(maxCharacters: BrowserToolRequest.defaultReadMaxCharacters))
    XCTAssertEqual(
      try BrowserToolRequest(toolName: "browser_read", arguments: ["max_characters": 50]),
      .read(maxCharacters: BrowserToolRequest.minReadMaxCharacters))
    XCTAssertEqual(
      try BrowserToolRequest(toolName: "browser_read", arguments: ["max_characters": 999_999]),
      .read(maxCharacters: BrowserToolRequest.maxReadMaxCharacters))
    XCTAssertEqual(try BrowserToolRequest(toolName: "browser_click", arguments: ["ref": "e12"]), .click(reference: "e12"))
    XCTAssertEqual(
      try BrowserToolRequest(toolName: "browser_type", arguments: ["ref": "e3", "text": "swift", "press_enter": true]),
      .type(reference: "e3", text: "swift", pressEnter: true))
    XCTAssertEqual(
      try BrowserToolRequest(toolName: "browser_scroll", arguments: ["direction": "up", "amount_pixels": 10]),
      .scroll(direction: .up, amountPixels: BrowserToolRequest.minScrollPixels))
    XCTAssertEqual(try BrowserToolRequest(toolName: "browser_back", arguments: [:]), .back)
  }

  func test_should_reject_invalid_browser_tool_requests() {
    XCTAssertThrowsError(try BrowserToolRequest(toolName: "browser_eval", arguments: [:]))
    XCTAssertThrowsError(try BrowserToolRequest(toolName: "browser_open", arguments: [:]))
    XCTAssertThrowsError(try BrowserToolRequest(toolName: "browser_open", arguments: ["url": "   "]))
    XCTAssertThrowsError(try BrowserToolRequest(toolName: "browser_open", arguments: ["url": "file:///etc/hosts"]))
    XCTAssertThrowsError(try BrowserToolRequest(toolName: "browser_click", arguments: ["ref": "bad"]))
    XCTAssertThrowsError(try BrowserToolRequest(toolName: "browser_click", arguments: ["ref": "e99999"]))
    XCTAssertThrowsError(try BrowserToolRequest(toolName: "browser_type", arguments: ["ref": "e1", "text": 42]))
    XCTAssertThrowsError(try BrowserToolRequest(toolName: "browser_scroll", arguments: ["direction": "left"]))
  }

  func test_should_parse_user_entered_urls_safely() {
    XCTAssertEqual(BrowserToolRequest.userEnteredURL(from: "example.com")?.absoluteString, "https://example.com")
    XCTAssertEqual(BrowserToolRequest.userEnteredURL(from: "http://example.com/x")?.absoluteString, "http://example.com/x")
    XCTAssertNil(BrowserToolRequest.userEnteredURL(from: "   "))
    XCTAssertNil(BrowserToolRequest.userEnteredURL(from: "not a url"))
    XCTAssertNil(BrowserToolRequest.userEnteredURL(from: "javascript:alert(1)"))
    XCTAssertNil(BrowserToolRequest.userEnteredURL(from: "file:///tmp/a"))
  }
}

@MainActor
final class BrowserPaneControllerTests: XCTestCase {
  func test_should_use_ephemeral_data_store_and_clamp_pane_width() {
    let controller = BrowserPaneController(addressGuard: { _ in nil })
    XCTAssertFalse(controller.webView.configuration.websiteDataStore.isPersistent)
    XCTAssertFalse(controller.model.isVisible)
    XCTAssertEqual(BrowserPaneModel.clampedPaneWidth(100), BrowserPaneModel.minPaneWidth)
    XCTAssertEqual(BrowserPaneModel.clampedPaneWidth(5000), BrowserPaneModel.maxPaneWidth)
    XCTAssertEqual(BrowserPaneModel.clampedPaneWidth(.nan), BrowserPaneModel.defaultPaneWidth)
  }

  func test_should_block_refused_addresses_and_clear_on_close() async {
    let controller = BrowserPaneController(addressGuard: { url in
      url.host == "localhost" ? "localhost is blocked." : nil
    })
    controller.show()
    XCTAssertTrue(controller.model.isVisible)

    do {
      try await controller.open(url: URL(string: "http://localhost:8080")!)
      XCTFail("Expected localhost navigation to be blocked")
    } catch let error as BrowserPaneError {
      XCTAssertEqual(error, .navigationBlocked("localhost is blocked."))
      XCTAssertEqual(controller.model.errorBanner, "localhost is blocked.")
    } catch {
      XCTFail("Unexpected error: \(error)")
    }

    controller.model.hasVisitedPage = true
    controller.model.currentURLString = "https://example.com"
    XCTAssertTrue(controller.model.isSecureHTTPS)

    controller.closeAndClear()
    XCTAssertFalse(controller.model.isVisible)
    XCTAssertFalse(controller.model.hasVisitedPage)
    XCTAssertEqual(controller.model.currentURLString, "")
    XCTAssertNil(controller.model.errorBanner)
  }

  func test_should_guard_subframe_navigations_without_clobbering_main_frame_banner() async {
    let controller = BrowserPaneController(addressGuard: { url in
      url.host == "127.0.0.1" ? "Local network addresses are blocked." : nil
    })
    let blockedSubframe = await controller.navigationPolicy(
      for: URL(string: "http://127.0.0.1:8080/internal"),
      isMainFrame: false)
    XCTAssertEqual(blockedSubframe, .cancel)
    XCTAssertNil(controller.model.errorBanner, "subframe refusal must not overwrite the main frame error banner")

    let allowedBlankSubframe = await controller.navigationPolicy(for: URL(string: "about:blank"), isMainFrame: false)
    XCTAssertEqual(allowedBlankSubframe, .allow)
    let allowedSrcdocSubframe = await controller.navigationPolicy(for: URL(string: "about:srcdoc"), isMainFrame: false)
    XCTAssertEqual(allowedSrcdocSubframe, .allow)
    let allowedPublicSubframe = await controller.navigationPolicy(for: URL(string: "https://example.com/embed"), isMainFrame: false)
    XCTAssertEqual(allowedPublicSubframe, .allow)

    // Main-frame about:blank outside closeAndClear is rejected and navigateBack fails cleanly.
    let blockedMainBlank = await controller.navigationPolicy(for: URL(string: "about:blank"), isMainFrame: true)
    XCTAssertEqual(blockedMainBlank, .cancel)
    controller.closeAndClear()
    do {
      try await controller.navigateBack()
      XCTFail("Expected navigateBack after closeAndClear to fail")
    } catch let error as BrowserPaneError {
      XCTAssertEqual(error, .navigationFailed("There is no previous page to go back to."))
    } catch {
      XCTFail("Unexpected error: \(error)")
    }
  }

  func test_should_cancel_stopped_browser_tool_calls_and_bound_unknown_stop_ids() async {
    let controller = BrowserPaneController(addressGuard: { _ in nil })
    let host = BrowserToolHost(browserController: controller, onWillOpenBrowserPane: {})
    for callIndex in 0..<300 {
      host.stopWork(callID: "stale-call-\(callIndex)")
    }
    host.stopWork(callID: "active-call")
    let cancelledResult = await host.perform(
      toolName: "browser_open",
      arguments: ["url": "https://example.com"],
      conversationID: "conv-1",
      callID: "active-call")
    XCTAssertEqual(cancelledResult["outcome"], "cancelled")
  }
}

@MainActor
final class ArtifactSchemeHandlerTests: XCTestCase {
  func test_should_recognize_only_artifact_render_urls() {
    XCTAssertTrue(CanvasSecurityPolicy.isArtifactURL(URL(string: "thintalk-artifact://render/abc-123")!))
    XCTAssertEqual(CanvasSecurityPolicy.artifactToken(from: URL(string: "thintalk-artifact://render/abc-123")!), "abc-123")
    XCTAssertFalse(CanvasSecurityPolicy.isArtifactURL(URL(string: "thintalk-artifact://render/")!))
    XCTAssertFalse(CanvasSecurityPolicy.isArtifactURL(URL(string: "thintalk-artifact://other/abc")!))
    XCTAssertFalse(CanvasSecurityPolicy.isArtifactURL(URL(string: "thintalk-asset://shell/index.html")!))
    XCTAssertFalse(CanvasSecurityPolicy.isArtifactURL(URL(string: "https://example.com/")!))
  }

  func test_should_wrap_html_and_svg_with_strict_csp_and_return_artifact_url() {
    let csp = "default-src 'none'; script-src 'none'"
    let wrappedSVG = ArtifactSchemeHandler.wrappedHTML(content: "<svg></svg>", isSVG: true, csp: csp)
    XCTAssertTrue(wrappedSVG.contains(csp))
    XCTAssertTrue(wrappedSVG.contains("<svg></svg>"))

    let withHead = ArtifactSchemeHandler.wrappedHTML(content: "<html><head><title>X</title></head><body>Hi</body></html>", isSVG: false, csp: csp)
    XCTAssertTrue(withHead.contains("<head><meta charset=\"utf-8\">"))

    let withUnicodeHead = ArtifactSchemeHandler.wrappedHTML(content: "<!-- İstanbul --><html><HEAD><title>İ</title></HEAD></html>", isSVG: false, csp: csp)
    XCTAssertTrue(withUnicodeHead.contains("<HEAD><meta charset=\"utf-8\">"))

    let withoutHead = ArtifactSchemeHandler.wrappedHTML(content: "<!DOCTYPE html><html><body>Hi</body></html>", isSVG: false, csp: csp)
    XCTAssertTrue(withoutHead.contains("<head><meta charset=\"utf-8\">"))
    XCTAssertEqual(withoutHead.components(separatedBy: "<!DOCTYPE html>").count - 1, 1)

    let handler = ArtifactSchemeHandler()
    let registeredURL = handler.register(content: "<p>Hello</p>", kind: "html")
    XCTAssertTrue(registeredURL.hasPrefix("thintalk-artifact://render/"))
  }
}
