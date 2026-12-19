import AppKit
import Foundation
import ThinTalkCanvas
import ThinTalkCore
import WebKit
import XCTest

@MainActor
final class CanvasOpenPanelTests: XCTestCase {
  func test_should_reject_subframe_open_panel_requests_without_presenting_panel() {
    var didInvokePresenter = false
    let selectedURLs = CanvasOpenPanelPresenter.resolveSelection(
      isMainFrame: false,
      options: CanvasOpenPanelOptions(allowsMultipleSelection: true, allowsDirectories: false)
    ) { _ in
      didInvokePresenter = true
      return [URL(fileURLWithPath: "/tmp/should-never-be-returned.png")]
    }

    XCTAssertNil(selectedURLs)
    XCTAssertFalse(didInvokePresenter, "sandboxed subframes must never open a native NSOpenPanel")
  }

  func test_should_return_nil_when_panel_is_cancelled_or_returns_no_urls() {
    let cancelledURLs = CanvasOpenPanelPresenter.resolveSelection(
      isMainFrame: true,
      options: CanvasOpenPanelOptions(allowsMultipleSelection: true, allowsDirectories: false)
    ) { _ in nil }
    XCTAssertNil(cancelledURLs)

    let emptySelectionURLs = CanvasOpenPanelPresenter.resolveSelection(
      isMainFrame: true,
      options: CanvasOpenPanelOptions(allowsMultipleSelection: false, allowsDirectories: false)
    ) { _ in [] }
    XCTAssertNil(emptySelectionURLs)
  }

  func test_should_return_selected_urls_and_configure_open_panel_options_for_main_frame() {
    let expectedURLs = [
      URL(fileURLWithPath: "/tmp/screenshot.png"),
      URL(fileURLWithPath: "/tmp/notes.md"),
    ]
    let multiFileOptions = CanvasOpenPanelOptions(allowsMultipleSelection: true, allowsDirectories: false)
    let returnedURLs = CanvasOpenPanelPresenter.resolveSelection(
      isMainFrame: true,
      options: multiFileOptions
    ) { receivedOptions in
      XCTAssertEqual(receivedOptions, multiFileOptions)
      return expectedURLs
    }
    XCTAssertEqual(returnedURLs, expectedURLs)

    let openPanel = NSOpenPanel()
    CanvasOpenPanelPresenter.configureOpenPanel(openPanel, options: multiFileOptions)
    XCTAssertTrue(openPanel.canChooseFiles)
    XCTAssertFalse(openPanel.canChooseDirectories)
    XCTAssertTrue(openPanel.allowsMultipleSelection)
    XCTAssertFalse(openPanel.canCreateDirectories)
    XCTAssertEqual(openPanel.prompt, "Attach")

    let directoryOptions = CanvasOpenPanelOptions(allowsMultipleSelection: false, allowsDirectories: true)
    CanvasOpenPanelPresenter.configureOpenPanel(openPanel, options: directoryOptions)
    XCTAssertTrue(openPanel.canChooseDirectories)
    XCTAssertFalse(openPanel.allowsMultipleSelection)
  }

  func test_should_wire_ui_delegate_with_open_panel_handler_on_installed_canvas_web_view() throws {
    let temporaryDirectory = FileManager.default.temporaryDirectory
      .appendingPathComponent("canvas-open-panel-test-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: temporaryDirectory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temporaryDirectory) }

    let canvasView = ConversationCanvasView(
      webDirectory: temporaryDirectory,
      assetRegistry: TranscriptAssetRegistry(),
      sessionFileStore: SessionFileStore(directory: temporaryDirectory),
      runtimeConfig: CanvasRuntimeConfig(
        daemonBaseURL: "http://127.0.0.1:6734",
        expectedChannel: "development",
        expectedStateDirectory: ".astronomical-dev"))

    let hostWindow = NSWindow(
      contentRect: NSRect(x: 0, y: 0, width: 800, height: 600),
      styleMask: [.titled],
      backing: .buffered,
      defer: false)
    hostWindow.isReleasedWhenClosed = false
    hostWindow.contentView = canvasView

    let installedWebView: WKWebView = try XCTUnwrap(
      canvasView.subviews.compactMap { $0 as? WKWebView }.first,
      "ConversationCanvasView should install its WKWebView when moved into a window")
    let uiDelegate: any WKUIDelegate = try XCTUnwrap(
      installedWebView.uiDelegate,
      "WKWebView must have a uiDelegate so HTML <input type=\"file\"> can present NSOpenPanel")
    let openPanelSelector = #selector(
      WKUIDelegate.webView(_:runOpenPanelWith:initiatedByFrame:completionHandler:))
    XCTAssertTrue(
      uiDelegate.responds(to: openPanelSelector),
      "WKUIDelegate must implement runOpenPanelWith so the composer paperclip button works on macOS")
  }

  func test_should_invoke_run_open_panel_and_deliver_file_to_hidden_input_in_real_wkwebview() async throws {
    let temporaryDirectory = FileManager.default.temporaryDirectory
      .appendingPathComponent("wkwebview-open-panel-e2e-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: temporaryDirectory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temporaryDirectory) }
    let sampleFileURL = temporaryDirectory.appendingPathComponent("probe.png")
    try Data([0x89, 0x50, 0x4E, 0x47]).write(to: sampleFileURL)

    let stubDelegate = StubOpenPanelUIDelegate(urlsToReturn: [sampleFileURL])
    let webView = WKWebView(frame: NSRect(x: 0, y: 0, width: 400, height: 300))
    webView.uiDelegate = stubDelegate
    webView.navigationDelegate = stubDelegate

    let html = """
    <!doctype html>
    <html><body>
      <button id="attach" type="button">Attach</button>
      <input id="picker" type="file" multiple hidden />
      <div id="picked"></div>
      <script>
        const attach = document.getElementById("attach");
        const picker = document.getElementById("picker");
        attach.addEventListener("click", () => { picker.value = ""; picker.click(); });
        picker.addEventListener("change", () => {
          const names = Array.from(picker.files || []).map((file) => file.name).join(",");
          document.getElementById("picked").textContent = names;
        });
      </script>
    </body></html>
    """
    webView.loadHTMLString(html, baseURL: nil)
    try await stubDelegate.waitForLoad()

    _ = try await webView.evaluateJavaScript("document.getElementById('attach').click(); true;")
    try await stubDelegate.waitForOpenPanel()

    XCTAssertTrue(stubDelegate.observedIsMainFrame)
    XCTAssertTrue(stubDelegate.observedAllowsMultipleSelection)

    var pickedText = ""
    for _ in 0..<20 {
      pickedText = (try? await webView.evaluateJavaScript("document.getElementById('picked').textContent") as? String) ?? ""
      if pickedText == "probe.png" { break }
      try await Task.sleep(nanoseconds: 50_000_000)
    }
    XCTAssertEqual(pickedText, "probe.png", "selected file URL from WKUIDelegate must reach hidden input change event")
  }
}

@MainActor
private final class StubOpenPanelUIDelegate: NSObject, WKUIDelegate, WKNavigationDelegate {
  let urlsToReturn: [URL]?
  private(set) var observedIsMainFrame = false
  private(set) var observedAllowsMultipleSelection = false
  private var didLoad = false
  private var didRunOpenPanel = false
  private var loadContinuation: CheckedContinuation<Void, Error>?
  private var openPanelContinuation: CheckedContinuation<Void, Error>?

  init(urlsToReturn: [URL]?) {
    self.urlsToReturn = urlsToReturn
  }

  func waitForLoad() async throws {
    if didLoad { return }
    try await withCheckedThrowingContinuation { continuation in
      loadContinuation = continuation
    }
  }

  func waitForOpenPanel() async throws {
    if didRunOpenPanel { return }
    try await withCheckedThrowingContinuation { continuation in
      openPanelContinuation = continuation
    }
  }

  func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
    didLoad = true
    loadContinuation?.resume()
    loadContinuation = nil
  }

  func webView(
    _ webView: WKWebView,
    runOpenPanelWith parameters: WKOpenPanelParameters,
    initiatedByFrame frame: WKFrameInfo,
    completionHandler: @escaping @MainActor ([URL]?) -> Void
  ) {
    observedIsMainFrame = frame.isMainFrame
    observedAllowsMultipleSelection = parameters.allowsMultipleSelection
    didRunOpenPanel = true
    completionHandler(urlsToReturn)
    openPanelContinuation?.resume()
    openPanelContinuation = nil
  }
}
