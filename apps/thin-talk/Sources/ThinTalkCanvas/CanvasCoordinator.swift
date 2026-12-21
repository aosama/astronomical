import Foundation
import ThinTalkCore
import WebKit

/// Weak forwarding proxy so `WKUserContentController` does not strongly retain
/// `CanvasCoordinator`, preventing a retain cycle with `WKWebView`.
@MainActor
final class WeakScriptMessageHandler: NSObject, WKScriptMessageHandler {
  weak var target: (any WKScriptMessageHandler)?

  init(target: any WKScriptMessageHandler) {
    self.target = target
  }

  func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
    target?.userContentController(userContentController, didReceive: message)
  }
}

/// The bridge and navigation policy for the canvas web view.
@MainActor
final class CanvasCoordinator: NSObject, WKScriptMessageHandler, WKNavigationDelegate {
  static let messageHandlerName = "thintalk"

  private let sessionFileStore: SessionFileStore
  let generatedImageStore: GeneratedImageStore
  private let assetRegistry: TranscriptAssetRegistry
  private let isSandboxed: Bool
  let restartEngine: (@MainActor () -> Void)?
  let webViewProvider: () -> WKWebView?
  let browserPaneController: BrowserPaneController?
  let artifactSchemeHandler: ArtifactSchemeHandler?
  private var createdBrowserToolHost: BrowserToolHost?
  var browserToolHost: BrowserToolHost? {
    if let existingHost = createdBrowserToolHost {
      return existingHost
    }
    guard let browserPaneController else { return nil }
    let createdHost = BrowserToolHost(
      browserController: browserPaneController,
      onWillOpenBrowserPane: onWillOpenBrowserPane)
    createdBrowserToolHost = createdHost
    return createdHost
  }
  private let onWillOpenBrowserPane: () -> Void
  let onCommandAvailabilityChanged: (ConversationCommandAvailability) -> Void
  private let onTitlebarInteractiveRegionsChanged: ([NSRect]) -> Void
  /// Hands over, once, the folder a Development export-folder link named.
  let takeFolderForNextExport: () -> URL?
  private let onPageLoaded: () -> Void
  private let storeQueue = DispatchQueue(label: "astronomical.thintalk.canvas.store", qos: .userInitiated)
  /// Session ops that show the user a sheet or a panel. They run on the main
  /// thread and may wait minutes for an answer, unlike file ops.
  private static let hostToolOps: Set<String> = ["useHostTool", "cancelHostToolCall"]
  /// Every sheet and panel the tools show, shared so that stopping a turn
  /// closes whichever is up, and a window shows one at a time.
  let approvalSheets: ApprovalSheets
  let codingToolConnector: CodingToolConnector
  private var createdWorkFolderToolHost: WorkFolderToolHost?
  var workFolderToolHost: WorkFolderToolHost {
    if let existingHost = createdWorkFolderToolHost {
      return existingHost
    }
    let createdHost = WorkFolderToolHost(
      store: WorkFolderStore(directory: sessionFileStore.workFoldersDirectory),
      canReachThePersonsFiles: !isSandboxed,
      approvalSheets: approvalSheets,
      windowProvider: { [weak self] in self?.webViewProvider()?.window })
    createdWorkFolderToolHost = createdHost
    return createdHost
  }
  private lazy var toolHost = ThinTalkToolHost(approvalSheets: approvalSheets, windowProvider: { [weak self] in self?.webViewProvider()?.window })
  private let conversationContextMenu = ConversationContextMenu()
  let microphoneRecorder = MicrophoneRecorder()
  let voiceConversationSession = VoiceConversationSession()

  init(
    sessionFileStore: SessionFileStore,
    generatedImageStore: GeneratedImageStore,
    assetRegistry: TranscriptAssetRegistry,
    isSandboxed: Bool = CanvasRuntimeConfig.isCurrentProcessSandboxed(),
    restartEngine: (@MainActor () -> Void)?,
    approvalSheets: ApprovalSheets,
    codingToolConnector: CodingToolConnector,
    webViewProvider: @escaping () -> WKWebView?,
    browserPaneController: BrowserPaneController? = nil,
    artifactSchemeHandler: ArtifactSchemeHandler? = nil,
    onWillOpenBrowserPane: @escaping () -> Void = {},
    onCommandAvailabilityChanged: @escaping (ConversationCommandAvailability) -> Void = { _ in },
    onTitlebarInteractiveRegionsChanged: @escaping ([NSRect]) -> Void = { _ in },
    takeFolderForNextExport: @escaping () -> URL?,
    onPageLoaded: @escaping () -> Void
  ) {
    self.sessionFileStore = sessionFileStore
    self.generatedImageStore = generatedImageStore
    self.assetRegistry = assetRegistry
    self.isSandboxed = isSandboxed
    self.restartEngine = restartEngine
    self.approvalSheets = approvalSheets
    self.codingToolConnector = codingToolConnector
    self.webViewProvider = webViewProvider
    self.browserPaneController = browserPaneController
    self.artifactSchemeHandler = artifactSchemeHandler
    self.onWillOpenBrowserPane = onWillOpenBrowserPane
    self.onCommandAvailabilityChanged = onCommandAvailabilityChanged
    self.onTitlebarInteractiveRegionsChanged = onTitlebarInteractiveRegionsChanged
    self.takeFolderForNextExport = takeFolderForNextExport
    self.onPageLoaded = onPageLoaded
  }

  /// Stops active microphone recording, commands, web fetches, and sheets
  /// without instantiating hosts that were never used.
  func cancelTransientActivity() {
    microphoneRecorder.cancelRecording()
    voiceConversationSession.stopSession(notification: .silentEnd)
    createdBrowserToolHost?.stopCurrentCall()
    createdWorkFolderToolHost?.stopAllWork()
    approvalSheets.stopAll()
  }

  func teardown() {
    cancelTransientActivity()
    artifactSchemeHandler?.clear()
  }

  // MARK: - WKScriptMessageHandler

  func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
    // Reject messages from any subframe (such as sandboxed artifact iframes).
    guard message.frameInfo.isMainFrame else { return }
    guard let envelope = message.body as? [String: Any], let kind = envelope["kind"] as? String else {
      NSLog("ThinTalk canvas: ignoring message without a kind: \(String(describing: message.body))")
      return
    }
    switch kind {
    case "sessionCall":
      handleSessionCall(envelope)
    case "action":
      handleAction(envelope)
    case "commandAvailability":
      handleCommandAvailability(envelope)
    case "titlebarInteractiveRegions":
      onTitlebarInteractiveRegionsChanged(TitlebarStripView.parseInteractiveRects(from: envelope["rects"]))
    case "error":
      let errorDetail: String
      if let storedDetail = envelope["detail"] as? String {
        errorDetail = storedDetail
      } else {
        errorDetail = "unknown"
      }
      NSLog("ThinTalk canvas page error: \(errorDetail)")
    default:
      NSLog("ThinTalk canvas: ignoring unknown message kind: \(kind)")
    }
  }

  private func handleSessionCall(_ envelope: [String: Any]) {
    guard let callID = envelope["callId"] as? String, let op = envelope["op"] as? String else {
      NSLog("ThinTalk canvas: sessionCall missing callId or op")
      return
    }
    if Self.hostToolOps.contains(op) {
      handleHostToolCall(callID: callID, op: op, payloadObject: envelope["payload"] as? [String: Any])
      return
    }
    if Self.sheetCallOps.contains(op) {
      handleSheetCall(callID: callID, op: op, payloadObject: envelope["payload"] as? [String: Any])
      return
    }
    if Self.browserCallOps.contains(op) {
      handleBrowserCall(callID: callID, op: op, payloadObject: envelope["payload"] as? [String: Any])
      return
    }
    if Self.dictationCallOps.contains(op) {
      handleDictationCall(callID: callID, op: op)
      return
    }
    if Self.voiceCallOps.contains(op) {
      handleVoiceCall(callID: callID, op: op, payloadObject: envelope["payload"] as? [String: Any])
      return
    }
    if Self.documentTextCallOps.contains(op) {
      handleDocumentTextCall(callID: callID, payloadObject: envelope["payload"] as? [String: Any])
      return
    }
    if Self.exportAndSnapshotOps.contains(op) {
      handleExportOrSnapshotCall(callID: callID, op: op, payloadObject: envelope["payload"] as? [String: Any])
      return
    }
    if op == "showConversationMenu" {
      handleConversationMenuCall(callID: callID, payloadObject: envelope["payload"] as? [String: Any])
      return
    }
    // The payload is serialized to JSON on the main thread so only Sendable
    // data crosses into the store queue.
    let payloadData: Data?
    if let payload = envelope["payload"], !(payload is NSNull) {
      do {
        payloadData = try JSONSerialization.data(withJSONObject: payload, options: [.fragmentsAllowed])
      } catch {
        settleSessionCall(
          callID: callID,
          outcome: .failure(.init(message: "\(op) payload is not JSON: \(error)")))
        return
      }
    } else {
      payloadData = nil
    }
    storeQueue.async { [weak self] in
      guard let self else { return }
      let outcome = self.performSessionCall(op: op, payloadData: payloadData)
      DispatchQueue.main.async { [weak self] in
        self?.settleSessionCall(callID: callID, outcome: outcome)
      }
    }
  }

  private nonisolated func performSessionCall(op: String, payloadData: Data?) -> Result<String?, SessionBridgeFailure> {
    let payloadObject: [String: Any]?
    if let payloadData {
      guard let parsed = try? JSONSerialization.jsonObject(with: payloadData) as? [String: Any] else {
        return .failure(.init(message: "\(op) payload is not an object"))
      }
      payloadObject = parsed
    } else {
      payloadObject = nil
    }
    do {
      switch op {
      case "list":
        let summaries = try sessionFileStore.list()
        struct SessionListEntry: Encodable {
          let id: String
          let title: String
          let updatedAt: String
          let skill: String?
          let pinned: Bool?
          let archived: Bool?
        }
        let payloadJSON = summaries.map { summary in
          SessionListEntry(
            id: summary.id,
            title: summary.title,
            updatedAt: summary.updatedAt,
            skill: summary.skill,
            pinned: summary.pinned ? true : nil,
            archived: summary.archived ? true : nil)
        }
        return .success(try encodedJSONString(payloadJSON))
      case "load":
        guard let documentID = payloadObject?["id"] as? String else {
          return .failure(.init(message: "load requires an id"))
        }
        guard let documentData = try sessionFileStore.load(id: documentID) else { return .success("null") }
        return .success(String(decoding: documentData, as: UTF8.self))
      case "save":
        guard let document = payloadObject, let documentID = document["id"] as? String else {
          return .failure(.init(message: "save requires a document with an id"))
        }
        let documentData = try JSONSerialization.data(withJSONObject: document)
        try sessionFileStore.save(id: documentID, documentData: documentData)
        return .success("null")
      case "delete":
        guard let documentID = payloadObject?["id"] as? String else {
          return .failure(.init(message: "delete requires an id"))
        }
        try sessionFileStore.delete(id: documentID)
        return .success("null")
      case "rename":
        guard let renameRequest = payloadObject, let documentID = renameRequest["id"] as? String,
              let newTitle = renameRequest["title"] as? String
        else {
          return .failure(.init(message: "rename requires an id and a title"))
        }
        try sessionFileStore.rename(id: documentID, title: newTitle)
        return .success("null")
      case "loadPrefs":
        guard let preferencesData = try sessionFileStore.loadPreferences() else { return .success("null") }
        return .success(String(decoding: preferencesData, as: UTF8.self))
      case "savePrefs":
        guard let preferences = payloadObject else {
          return .failure(.init(message: "savePrefs requires a preferences object"))
        }
        try sessionFileStore.savePreferences(JSONSerialization.data(withJSONObject: preferences))
        return .success("null")
      case "loadAstroProfile":
        guard let astroProfileData = try sessionFileStore.loadAstroProfile() else { return .success("null") }
        return .success(String(decoding: astroProfileData, as: UTF8.self))
      case "saveAstroProfile":
        guard let astroProfile = payloadObject else {
          return .failure(.init(message: "saveAstroProfile requires a profile object"))
        }
        try sessionFileStore.saveAstroProfile(JSONSerialization.data(withJSONObject: astroProfile))
        return .success("null")
      case "storeGeneratedImage", "deleteGeneratedImages", "loadGeneratedImage":
        return try performGeneratedImageCall(op: op, payloadObject: payloadObject)
      default:
        return .failure(.init(message: "unknown session op: \(op)"))
      }
    } catch {
      return .failure(.init(message: "\(op) failed: \(error)"))
    }
  }

  /// The generated-image ops, kept apart from the session ops: the store
  /// checks every image and every name, so the page never chooses a path.
  private nonisolated func performGeneratedImageCall(op: String, payloadObject: [String: Any]?) throws -> Result<String?, SessionBridgeFailure> {
    if op == "deleteGeneratedImages" {
      guard let imageNames = payloadObject?["imageNames"] as? [String] else {
        return .failure(.init(message: "deleteGeneratedImages requires a list of image names"))
      }
      try generatedImageStore.delete(imageNames: imageNames)
      return .success("null")
    }
    if op == "loadGeneratedImage" {
      guard let imageName = payloadObject?["imageName"] as? String else {
        return .failure(.init(message: "loadGeneratedImage requires an image name"))
      }
      guard let storedImage = try generatedImageStore.base64Image(named: imageName) else { return .success("null") }
      return .success(try encodedJSONString(["base64": storedImage.base64, "mimeType": storedImage.mimeType]))
    }
    guard let encodedImage = payloadObject?["base64"] as? String else {
      return .failure(.init(message: "storeGeneratedImage requires base64 image data"))
    }
    let imageName = try generatedImageStore.save(base64Image: encodedImage)
    var reply: [String: String] = ["imageName": imageName]
    if !isSandboxed,
      let filePath = generatedImageStore.fileURL(forImageName: imageName)?.path
    {
      reply["filePath"] = filePath
    }
    return .success(try encodedJSONString(reply))
  }

  /// `useHostTool` waits for the user, so it settles when they answer;
  /// `cancelHostToolCall` closes the named use's sheet or panel and settles at
  /// once. Encoding the outcome is the tool host's; this only routes.
  private func handleHostToolCall(callID: String, op: String, payloadObject: [String: Any]?) {
    let conversationID = payloadObject?["conversationID"] as? String ?? ""
    let toolName = payloadObject?["toolName"] as? String ?? ""
    if op == "cancelHostToolCall" {
      if let cancelledCallID = payloadObject?["callId"] as? String {
        approvalSheets.stop(callID: cancelledCallID)
        createdWorkFolderToolHost?.stopWork(callID: cancelledCallID)
        createdBrowserToolHost?.stopWork(callID: cancelledCallID)
      }
      settleSessionCall(callID: callID, outcome: .success("null"))
      return
    }
    Task { @MainActor [weak self] in
      guard let self else { return }
      let toolOutcome = await self.toolHost.use(toolName: toolName, conversationID: conversationID, callID: callID)
      self.settleEncodableCall(toolOutcome.bridgePayload, callID: callID, failurePrefix: "useHostTool could not encode its outcome")
    }
  }

  /// The sidebar's right-click menu runs on the main thread like the host
  /// tools, and settles when the user picks, dismisses, or answers the delete
  /// sheet.
  private func handleConversationMenuCall(callID: String, payloadObject: [String: Any]?) {
    guard let webView = webViewProvider() else {
      settleSessionCall(callID: callID, outcome: .success(#"{"choice":"dismissed"}"#))
      return
    }
    let pinned = (payloadObject?["pinned"] as? Bool) ?? false
    let archived = (payloadObject?["archived"] as? Bool) ?? false
    Task { @MainActor [weak self] in
      guard let self else { return }
      let menuChoice = await self.conversationContextMenu.choose(in: webView, pinned: pinned, archived: archived)
      self.settleEncodableCall(["choice": menuChoice.rawValue], callID: callID, failurePrefix: "showConversationMenu could not encode its choice")
    }
  }

  /// Encodes an `Encodable` bridge payload to JSON and settles the pending JS
  /// promise, mapping encoding errors to a structured bridge failure.
  func settleEncodableCall(_ payload: some Encodable, callID: String, failurePrefix: String) {
    let encodedPayload = Result { try encodedJSONString(payload) }
      .mapError { SessionBridgeFailure(message: "\(failurePrefix): \($0)") }
    settleSessionCall(callID: callID, outcome: encodedPayload.map { Optional($0) })
  }

  func settleSessionCall(callID: String, outcome: Result<String?, SessionBridgeFailure>) {
    guard let webView = webViewProvider() else { return }
    let script: String
    switch outcome {
    case .success(let payloadJSON):
      let resolvedPayloadJSON = payloadJSON ?? "null"
      script = "window.__thintalkBridge.resolve(\(javaScriptString(callID)), \(resolvedPayloadJSON));"
    case .failure(let failure):
      script = "window.__thintalkBridge.reject(\(javaScriptString(callID)), \(javaScriptString(failure.message)));"
    }
    webView.evaluateJavaScript(script, completionHandler: nil)
  }

  // MARK: - WKNavigationDelegate

  /// The shell's scripts have run by the time the load finishes, so its
  /// command router is installed and held commands can be delivered.
  func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
    onPageLoaded()
  }

  func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
    guard let requestURL = navigationAction.request.url else { return .cancel }
    if navigationAction.targetFrame?.isMainFrame == false {
      return CanvasSecurityPolicy.isArtifactURL(requestURL) ? .allow : .cancel
    }
    if CanvasSecurityPolicy.isShellDocument(requestURL) || CanvasSecurityPolicy.isInternalAsset(requestURL) {
      return .allow
    }
    NSLog("ThinTalk canvas: blocking navigation to \(requestURL.absoluteString)")
    return .cancel
  }

  // MARK: - JSON helpers

  nonisolated func encodedJSONString(_ encodablePayload: some Encodable) throws -> String {
    let encodedBytes = try JSONEncoder().encode(encodablePayload)
    return String(decoding: encodedBytes, as: UTF8.self)
  }

  /// A JSON string literal for embedding in generated JavaScript. JSON escaping
  /// is also valid JavaScript string escaping for every character this bridge
  /// can produce.
  func javaScriptString(_ rawText: String) -> String {
    guard let encodedBytes = try? JSONSerialization.data(withJSONObject: rawText, options: [.fragmentsAllowed]),
          let literal = String(data: encodedBytes, encoding: .utf8)
    else {
      return "\"\""
    }
    return literal
  }
}

/// A bridge call the host could not complete.
struct SessionBridgeFailure: Error {
  let message: String
}
