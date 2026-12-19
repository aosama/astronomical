import AppKit
import Foundation
import ThinTalkCore
import WebKit

/// Errors produced when driving the embedded browser pane.
public enum BrowserPaneError: Error, LocalizedError, Equatable, Sendable {
  case navigationBlocked(String)
  case navigationFailed(String)
  case navigationTimedOut
  case cancelled
  case scriptFailed(String)

  public var errorDescription: String? {
    switch self {
    case .navigationBlocked(let reason): return reason
    case .navigationFailed(let reason): return reason
    case .navigationTimedOut: return "The page took too long to finish loading."
    case .cancelled: return "The browser action was stopped."
    case .scriptFailed(let reason): return reason
    }
  }
}

/// Owns the isolated native `WKWebView` used for the embedded browser side pane.
///
/// The web view runs with an ephemeral `.nonPersistent()` data store, zero
/// `WKScriptMessageHandler`s, and zero access to `thintalk-asset://`, so
/// untrusted web content can never reach the chat shell or `SessionFileStore`.
/// Every main-frame navigation and redirect is checked by `addressGuard`
/// (`WebPageAddressGuard.reasonNotToOpen` in production).
@MainActor
public final class BrowserPaneController: NSObject {
  public static let navigationTimeoutNanoseconds: UInt64 = 25_000_000_000
  private static let postActionSettleNanoseconds: UInt64 = 350_000_000

  public let model: BrowserPaneModel
  public let webView: WKWebView
  /// Invoked when the person clicks the Stop button in the browser pane header.
  public var onStopAgent: (@MainActor () -> Void)?
  private let addressGuard: @Sendable (URL) -> String?
  private var pendingNavigation: CheckedContinuation<Void, Error>?
  private var navigationTimeoutTask: Task<Void, Never>?
  private var navigationGeneration: UInt64 = 0
  private var clearToBlankNavigation: WKNavigation?
  private var isClearingToBlank = false

  public init(
    model: BrowserPaneModel = BrowserPaneModel(),
    addressGuard: @escaping @Sendable (URL) -> String? = WebPageAddressGuard.reasonNotToOpen
  ) {
    self.model = model
    self.addressGuard = addressGuard
    let configuration = WKWebViewConfiguration()
    configuration.websiteDataStore = .nonPersistent()
    let preferences = WKWebpagePreferences()
    preferences.allowsContentJavaScript = true
    configuration.defaultWebpagePreferences = preferences
    let browserWebView = WKWebView(frame: .zero, configuration: configuration)
    browserWebView.allowsBackForwardNavigationGestures = true
    browserWebView.setAccessibilityIdentifier("embedded-browser-canvas")
    self.webView = browserWebView
    super.init()
    browserWebView.navigationDelegate = self
    browserWebView.uiDelegate = self
  }

  public func show() {
    model.isVisible = true
  }

  public func hide() {
    model.isVisible = false
  }

  public func toggle() {
    if model.isVisible {
      hide()
    } else {
      show()
    }
  }

  /// Hides the pane, stops any active load/agent call, and wipes the ephemeral
  /// website data store so cookies and storage do not linger once closed.
  public func closeAndClear() {
    navigationGeneration &+= 1
    onStopAgent?()
    cancelNavigation()
    model.isVisible = false
    model.hasVisitedPage = false
    model.currentURLString = ""
    model.pageTitle = ""
    model.errorBanner = nil
    model.isLoading = false
    model.canGoBack = false
    model.canGoForward = false
    isClearingToBlank = true
    if let blankURL = URL(string: "about:blank") {
      clearToBlankNavigation = webView.load(URLRequest(url: blankURL))
    } else {
      clearToBlankNavigation = nil
      isClearingToBlank = false
    }
    let store = webView.configuration.websiteDataStore
    store.removeData(ofTypes: WKWebsiteDataStore.allWebsiteDataTypes(), modifiedSince: .distantPast) {}
  }

  nonisolated func validateAddress(_ url: URL) -> String? {
    addressGuard(url)
  }

  public func currentURL() -> URL? {
    guard let url = webView.url, url.absoluteString != "about:blank" else { return nil }
    return url
  }

  public func currentOrigin() -> String? {
    currentURL().flatMap(BrowserApprovalPolicy.origin(of:))
  }

  public func navigateFromUserBar(rawInput: String) {
    guard let url = BrowserToolRequest.userEnteredURL(from: rawInput) else {
      model.errorBanner = "Enter a valid http:// or https:// web address."
      return
    }
    model.errorBanner = nil
    Task { @MainActor [weak self] in
      guard let self else { return }
      do {
        try await self.open(url: url)
      } catch {
        self.model.errorBanner = error.localizedDescription
      }
    }
  }

  public func goBack() {
    model.errorBanner = nil
    webView.goBack()
  }

  public func goForward() {
    model.errorBanner = nil
    webView.goForward()
  }

  public func reloadOrStop() {
    if webView.isLoading {
      cancelNavigation()
    } else {
      model.errorBanner = nil
      webView.reload()
    }
  }

  public func openInDefaultBrowser() {
    guard let url = currentURL(), CanvasSecurityPolicy.externalURL(fromRawValue: url.absoluteString) != nil else { return }
    NSWorkspace.shared.open(url)
  }

  public func cancelNavigation() {
    navigationGeneration &+= 1
    if webView.isLoading {
      webView.stopLoading()
    }
    model.isLoading = false
    resumePendingNavigation(with: .failure(BrowserPaneError.cancelled))
  }

  public func open(url: URL) async throws {
    navigationGeneration &+= 1
    let expectedGeneration = navigationGeneration
    let addressValidator = addressGuard
    let refusal = await Task.detached(priority: .userInitiated) { addressValidator(url) }.value
    guard navigationGeneration == expectedGeneration else {
      throw BrowserPaneError.cancelled
    }
    if let refusal {
      model.errorBanner = refusal
      throw BrowserPaneError.navigationBlocked(refusal)
    }
    model.errorBanner = nil
    model.hasVisitedPage = true
    model.currentURLString = url.absoluteString
    isClearingToBlank = false
    clearToBlankNavigation = nil
    try await performNavigation { [weak self] in
      self?.webView.load(URLRequest(url: url))
    }
  }

  public func navigateBack() async throws {
    guard model.hasVisitedPage,
          webView.canGoBack,
          let backURL = webView.backForwardList.backItem?.url,
          backURL.absoluteString != "about:blank"
    else {
      throw BrowserPaneError.navigationFailed("There is no previous page to go back to.")
    }
    model.errorBanner = nil
    isClearingToBlank = false
    clearToBlankNavigation = nil
    try await performNavigation { [weak self] in
      self?.webView.goBack()
    }
  }

  public func read(maxCharacters: Int) async throws -> String {
    let rawJSON = try await evaluateJSONString(BrowserPageScripts.readPageBody, arguments: ["maxCharacters": maxCharacters])
    guard let data = rawJSON.data(using: .utf8),
          let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else {
      throw BrowserPaneError.scriptFailed("Could not decode the page snapshot.")
    }
    let title = object["title"] as? String ?? ""
    let url = object["url"] as? String ?? model.currentURLString
    let refs = object["refs"] as? [String] ?? []
    let text = object["text"] as? String ?? ""
    let scrollY = object["scrollY"] as? Int ?? 0
    let scrollHeight = object["scrollHeight"] as? Int ?? 0
    let innerHeight = object["innerHeight"] as? Int ?? 0
    var lines = [
      "Title: \(title.isEmpty ? "(untitled)" : title)",
      "URL: \(url)",
      "Scroll: \(scrollY)px / \(max(0, scrollHeight - innerHeight))px (viewport \(innerHeight)px)",
    ]
    if !refs.isEmpty {
      lines.append("")
      lines.append("Interactive elements:")
      lines.append(contentsOf: refs)
    }
    lines.append("")
    lines.append("Page text:")
    lines.append(text.isEmpty ? "(empty page)" : text)
    return lines.joined(separator: "\n")
  }

  public func click(reference: String) async throws -> String {
    let object = try await evaluateJSONObject(BrowserPageScripts.clickElementBody, arguments: ["ref": reference])
    guard object["ok"] as? Bool == true else {
      throw BrowserPaneError.scriptFailed(object["error"] as? String ?? "Click failed.")
    }
    let label = object["label"] as? String ?? reference
    await settleBriefNavigationIfStarted()
    syncMetadata()
    return "Clicked [\(reference)] \(label). Current URL: \(model.currentURLString)"
  }

  public func type(reference: String, text: String, pressEnter: Bool) async throws -> String {
    let object = try await evaluateJSONObject(
      BrowserPageScripts.typeElementBody,
      arguments: ["ref": reference, "text": text, "pressEnter": pressEnter])
    guard object["ok"] as? Bool == true else {
      throw BrowserPaneError.scriptFailed(object["error"] as? String ?? "Typing failed.")
    }
    if pressEnter {
      await settleBriefNavigationIfStarted()
      syncMetadata()
    }
    return "Typed into [\(reference)]\(pressEnter ? " and pressed Enter" : ""). Current URL: \(model.currentURLString)"
  }

  public func scroll(deltaY: Int) async throws -> String {
    let object = try await evaluateJSONObject(BrowserPageScripts.scrollBody, arguments: ["deltaY": deltaY])
    let scrollY = object["scrollY"] as? Int ?? 0
    let scrollHeight = object["scrollHeight"] as? Int ?? 0
    let innerHeight = object["innerHeight"] as? Int ?? 0
    let maxScroll = max(0, scrollHeight - innerHeight)
    return "Scrolled \(deltaY > 0 ? "down" : "up") by \(abs(deltaY))px. Now at \(scrollY)px / \(maxScroll)px."
  }

  private func performNavigation(_ start: @MainActor () -> Void) async throws {
    resumePendingNavigation(with: .failure(BrowserPaneError.cancelled))
    try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
      self.pendingNavigation = continuation
      self.navigationTimeoutTask?.cancel()
      self.navigationTimeoutTask = Task { @MainActor [weak self] in
        try? await Task.sleep(nanoseconds: Self.navigationTimeoutNanoseconds)
        guard let self, !Task.isCancelled else { return }
        if self.pendingNavigation != nil {
          self.webView.stopLoading()
          self.model.isLoading = false
          self.resumePendingNavigation(with: .failure(BrowserPaneError.navigationTimedOut))
        }
      }
      start()
    }
    syncMetadata()
  }

  private func settleBriefNavigationIfStarted() async {
    try? await Task.sleep(nanoseconds: Self.postActionSettleNanoseconds)
    guard webView.isLoading else { return }
    try? await performNavigation { [weak self] in
      // Re-check inside `performNavigation` so a load that completed right as
      // the continuation was installed settles immediately instead of timing out.
      guard let self, !self.webView.isLoading else { return }
      self.resumePendingNavigation(with: .success(()))
    }
  }

  private func resumePendingNavigation(with result: Result<Void, Error>) {
    navigationTimeoutTask?.cancel()
    navigationTimeoutTask = nil
    guard let continuation = pendingNavigation else { return }
    pendingNavigation = nil
    continuation.resume(with: result)
  }

  private func evaluateJSONObject(_ body: String, arguments: [String: Any]) async throws -> [String: Any] {
    let rawJSON = try await evaluateJSONString(body, arguments: arguments)
    guard let data = rawJSON.data(using: .utf8),
          let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else {
      throw BrowserPaneError.scriptFailed("Browser script returned unexpected output.")
    }
    return object
  }

  private func evaluateJSONString(_ body: String, arguments: [String: Any]) async throws -> String {
    do {
      let result = try await webView.callAsyncJavaScript(body, arguments: arguments, in: nil, contentWorld: .page)
      guard let text = result as? String else {
        throw BrowserPaneError.scriptFailed("Browser script returned no text.")
      }
      return text
    } catch let error as BrowserPaneError {
      throw error
    } catch {
      throw BrowserPaneError.scriptFailed(error.localizedDescription)
    }
  }

  private func syncMetadata() {
    if let url = currentURL() {
      model.currentURLString = url.absoluteString
      model.hasVisitedPage = true
    }
    model.pageTitle = webView.title ?? ""
    model.canGoBack = webView.canGoBack
    model.canGoForward = webView.canGoForward
    model.isLoading = webView.isLoading
  }
}

extension BrowserPaneController: WKNavigationDelegate, WKUIDelegate {
  public func navigationPolicy(for requestURL: URL?, isMainFrame: Bool) async -> WKNavigationActionPolicy {
    guard let requestURL else {
      if isMainFrame {
        model.isLoading = false
        resumePendingNavigation(with: .failure(BrowserPaneError.navigationBlocked("Navigation target URL was missing.")))
      }
      return .cancel
    }
    if !isMainFrame {
      if requestURL.absoluteString == "about:blank" || requestURL.absoluteString == "about:srcdoc" {
        return .allow
      }
      // Enforce the same SSRF/private-network guard on subframes without
      // clobbering the main frame's error banner or pending navigation.
      let addressValidator = addressGuard
      let refusal = await Task.detached(priority: .userInitiated) { addressValidator(requestURL) }.value
      return refusal == nil ? .allow : .cancel
    }
    if requestURL.absoluteString == "about:blank" {
      if isClearingToBlank {
        return .allow
      }
      model.isLoading = false
      resumePendingNavigation(with: .failure(BrowserPaneError.navigationBlocked("Blank page navigation is blocked.")))
      return .cancel
    }
    let addressValidator = addressGuard
    let refusal = await Task.detached(priority: .userInitiated) { addressValidator(requestURL) }.value
    if let refusal {
      model.errorBanner = refusal
      model.isLoading = false
      resumePendingNavigation(with: .failure(BrowserPaneError.navigationBlocked(refusal)))
      return .cancel
    }
    return .allow
  }

  public func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
    await navigationPolicy(
      for: navigationAction.request.url,
      isMainFrame: navigationAction.targetFrame?.isMainFrame == true)
  }

  public func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) {
    if !isClearingToBlank {
      model.isLoading = true
      if let url = webView.url, url.absoluteString != "about:blank" {
        model.currentURLString = url.absoluteString
      }
    }
  }

  public func webView(_ webView: WKWebView, didCommit navigation: WKNavigation!) {
    if !isClearingToBlank {
      syncMetadata()
    }
  }

  public func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
    if isClearingToBlank, navigation === clearToBlankNavigation || clearToBlankNavigation == nil {
      isClearingToBlank = false
      clearToBlankNavigation = nil
      return
    }
    syncMetadata()
    model.isLoading = false
    resumePendingNavigation(with: .success(()))
  }

  public func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
    if navigation === clearToBlankNavigation {
      isClearingToBlank = false
      clearToBlankNavigation = nil
    }
    handleNavigationFailure(error)
  }

  public func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
    if navigation === clearToBlankNavigation {
      isClearingToBlank = false
      clearToBlankNavigation = nil
    }
    handleNavigationFailure(error)
  }

  private func handleNavigationFailure(_ error: Error) {
    model.isLoading = false
    syncMetadata()
    let nsError = error as NSError
    if nsError.domain == NSURLErrorDomain && nsError.code == NSURLErrorCancelled {
      resumePendingNavigation(with: .failure(BrowserPaneError.cancelled))
      return
    }
    if nsError.domain == "WebKitErrorDomain" && nsError.code == 102 {
      // Frame load interrupted by policy change; settle any lingering waiter so
      // a cancelled main-frame navigation can never hang for 25 seconds.
      resumePendingNavigation(with: .failure(BrowserPaneError.cancelled))
      return
    }
    model.errorBanner = error.localizedDescription
    resumePendingNavigation(with: .failure(BrowserPaneError.navigationFailed(error.localizedDescription)))
  }

  /// Open `target="_blank"` / `window.open` links inside the same isolated pane
  /// instead of spawning uncontrolled popup windows.
  public func webView(
    _ webView: WKWebView,
    createWebViewWith configuration: WKWebViewConfiguration,
    for navigationAction: WKNavigationAction,
    windowFeatures: WKWindowFeatures
  ) -> WKWebView? {
    if navigationAction.targetFrame == nil, let url = navigationAction.request.url {
      webView.load(URLRequest(url: url))
    }
    return nil
  }
}
