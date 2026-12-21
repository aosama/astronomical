import Foundation
import ThinTalkCore
import WebKit

/// The conversation canvas: one web view rendering the bundled HTML client.
///
/// This is a dumb host, deliberately. The page owns the conversation state, the
/// transcript rendering, and the daemon conversation; Swift owns only what a
/// web page cannot do for itself: reading and writing session files, keeping
/// generated images, asking the user's approval for tools and letting them pick
/// a file, saving exported files, the system pasteboard, opening external
/// links, asking its host to
/// restart the local engine, and injecting the runtime configuration.
/// Everything else crosses the bridge as data.
///
/// The bridge contract lives in the web client (`SessionBridge.ts`): the page
/// posts `{kind: "sessionCall", callId, op, payload}` envelopes and Swift answers
/// through `window.__thintalkBridge.resolve/reject`. A call the host fails to
/// answer rejects on the page after its own timeout, so the page never hangs on
/// a silent host.
@MainActor
public final class ConversationCanvasView: NSView {
  /// The accessibility identifier of the hosted web view, so automation and
  /// assistive technology can anchor on the canvas itself before locating the
  /// controls inside the web shell (issue 752).
  nonisolated public static let canvasAccessibilityIdentifier = "conversation-canvas"

  private let webDirectory: URL
  private let assetRegistry: TranscriptAssetRegistry
  private let sessionFileStore: SessionFileStore
  private let generatedImageStore: GeneratedImageStore
  private let runtimeConfig: CanvasRuntimeConfig
  private let browserPaneController: BrowserPaneController?
  /// Restarts the local engine when the page asks; nil where the host cannot.
  private let restartEngine: (@MainActor () -> Void)?
  private var webView: WKWebView?
  /// Takes the clicks in the title bar strip, which the page would otherwise get.
  private let titlebarStrip = TitlebarStripView()
  /// Commands sent before the page finished loading. A command for a page
  /// that has not booted is otherwise lost (the page's command router does
  /// not exist yet), which matters when a host opens the window and asks for
  /// Settings in the same breath.
  private var commandsAwaitingPageLoad: [CanvasPageCommand] = []
  /// A draft sent before the page finished loading; only the latest is kept.
  private var draftAwaitingPageLoad: String?
  /// A chat model asked for before the page loaded; the latest request wins.
  private var chatModelAwaitingPageLoad: String?
  /// Where the next export goes without a save panel, when a Development
  /// export-folder link set one. Cleared as soon as an export takes it.
  private var folderForNextExport: URL?
  private var isPageLoaded = false
  /// The native title bar's reach into the page, in points; nil for a plain
  /// title bar. Kept so every zoom change can re-send it in CSS pixels.
  private var titlebarInsetPoints: Int?
  /// Width in points reserved on the trailing edge of the title bar for native
  /// toolbar controls; nil for hosts without a trailing toolbar pill.
  private var toolbarTrailingInsetPoints: Int?
  /// True while the native side browser sits to the right of this canvas, so
  /// the trailing toolbar pill sits above the browser instead of the canvas.
  private var isBrowserPaneVisible = false
  /// Page-reported interactive regions in CSS pixels, scaled by `pageZoom`
  /// whenever zoom or regions change.
  private var titlebarInteractiveCSSRects: [NSRect] = []
  // WebKit does not retain scheme handlers, so the view owns this one for as
  // long as the web view lives.
  private var assetSchemeHandler: CanvasAssetSchemeHandler?
  private var artifactSchemeHandler: ArtifactSchemeHandler?
  private var coordinator: CanvasCoordinator?
  /// Receives the View menu's zoom intents. Set by the hosting view layer; the
  /// canvas registers itself on assignment so the commands reach the live web
  /// view once it exists.
  public var zoomController: CanvasZoomController? {
    didSet { zoomController?.attach(self) }
  }
  /// Receives the menu bar's and toolbar's conversation commands, registered
  /// the same way as the zoom controller.
  public var commandController: CanvasCommandController? {
    didSet { commandController?.attach(self) }
  }

  public init(
    webDirectory: URL,
    assetRegistry: TranscriptAssetRegistry,
    sessionFileStore: SessionFileStore,
    runtimeConfig: CanvasRuntimeConfig,
    restartEngine: (@MainActor () -> Void)? = nil,
    browserPaneController: BrowserPaneController? = nil
  ) {
    self.webDirectory = webDirectory
    self.assetRegistry = assetRegistry
    self.sessionFileStore = sessionFileStore
    self.generatedImageStore = GeneratedImageStore(directory: sessionFileStore.generatedImagesDirectory)
    self.runtimeConfig = runtimeConfig
    self.restartEngine = restartEngine
    self.browserPaneController = browserPaneController
    self.titlebarInsetPoints = runtimeConfig.titlebarInset
    self.toolbarTrailingInsetPoints = runtimeConfig.toolbarTrailingInset
    super.init(frame: NSRect(x: 0, y: 0, width: 1080, height: 720))
  }

  @available(*, unavailable)
  required init?(coder: NSCoder) {
    fatalError("ConversationCanvasView is created in code, not from a nib.")
  }

  public override var acceptsFirstResponder: Bool { true }

  public override func viewWillMove(toWindow newWindow: NSWindow?) {
    if newWindow == nil {
      teardownWebView()
    }
    super.viewWillMove(toWindow: newWindow)
  }

  public override func viewDidMoveToWindow() {
    super.viewDidMoveToWindow()
    guard window != nil, webView == nil else { return }
    installWebView()
  }

  /// Cancels transient host work (dictation capture, active browser/folder
  /// calls, sheets) when a reusable window closes without detaching its view.
  public func cancelTransientActivity() {
    coordinator?.cancelTransientActivity()
  }

  /// Releases the hosted web view, script handler, recorder, and browser tools
  /// so closing or detaching a canvas never leaks `WKWebView` or live hardware.
  public func teardownWebView() {
    guard let existingWebView = webView else { return }
    existingWebView.configuration.userContentController.removeScriptMessageHandler(
      forName: CanvasCoordinator.messageHandlerName)
    existingWebView.navigationDelegate = nil
    existingWebView.uiDelegate = nil
    existingWebView.removeFromSuperview()
    coordinator?.teardown()
    artifactSchemeHandler?.clear()
    webView = nil
    coordinator = nil
    assetSchemeHandler = nil
    artifactSchemeHandler = nil
    isPageLoaded = false
    titlebarInteractiveCSSRects = []
    titlebarStrip.interactiveRects = []
  }

  private func installWebView() {
    let configuration = WKWebViewConfiguration()
    // The page persists nothing itself: sessions and preferences cross the
    // bridge into SessionFileStore, so an ephemeral data store keeps the web
    // view from writing a second, divergent copy of the same state.
    configuration.websiteDataStore = .nonPersistent()
    // The shell loads from the private scheme; the handler serves it straight
    // from the bundled web directory. `loadFileURL` cannot be used here
    // because it throws on any URL that is not a `file://` URL.
    let assetSchemeHandler = CanvasAssetSchemeHandler(
      webDirectory: webDirectory, assetRegistry: assetRegistry, generatedImageStore: generatedImageStore)
    let artifactSchemeHandler = ArtifactSchemeHandler()
    configuration.setURLSchemeHandler(
      assetSchemeHandler, forURLScheme: CanvasSecurityPolicy.shellScheme)
    configuration.setURLSchemeHandler(
      artifactSchemeHandler, forURLScheme: CanvasSecurityPolicy.artifactScheme)
    let approvalSheets = ApprovalSheets()
    let coordinator = CanvasCoordinator(
      sessionFileStore: sessionFileStore,
      generatedImageStore: generatedImageStore,
      assetRegistry: assetRegistry,
      isSandboxed: runtimeConfig.isSandboxed,
      restartEngine: restartEngine,
      approvalSheets: approvalSheets,
      codingToolConnector: CodingToolConnector(
        runtimeConfig: runtimeConfig, backupsDirectory: sessionFileStore.codingToolBackupsDirectory,
        approvalSheets: approvalSheets, windowProvider: { [weak self] in self?.window }),
      webViewProvider: { [weak self] in self?.webView },
      browserPaneController: browserPaneController,
      artifactSchemeHandler: artifactSchemeHandler,
      onWillOpenBrowserPane: { [weak self] in self?.runPageCommand(.closeDocumentPane) },
      onCommandAvailabilityChanged: { [weak self] availability in self?.commandController?.updateAvailability(availability) },
      onTitlebarInteractiveRegionsChanged: { [weak self] cssRects in self?.applyTitlebarInteractiveCSSRects(cssRects) },
      takeFolderForNextExport: { [weak self] in self?.takeFolderForNextExport() },
      onPageLoaded: { [weak self] in self?.pageDidLoad() }
    )
    // Weak proxy breaks the WKWebView -> WKUserContentController -> Coordinator cycle.
    configuration.userContentController.add(
      WeakScriptMessageHandler(target: coordinator),
      name: CanvasCoordinator.messageHandlerName)
    do {
      let configScript = try runtimeConfig.userScriptSource()
      configuration.userContentController.addUserScript(
        WKUserScript(source: configScript, injectionTime: .atDocumentStart, forMainFrameOnly: true))
    } catch {
      // Without the configuration the page refuses to boot by design; surface
      // the reason instead of a silent blank window.
      NSLog("ThinTalk canvas: runtime configuration could not be encoded: \(error)")
    }
    let pagePreferences = WKWebpagePreferences()
    pagePreferences.allowsContentJavaScript = true
    configuration.defaultWebpagePreferences = pagePreferences

    let webview = WKWebView(frame: bounds, configuration: configuration)
    webview.navigationDelegate = coordinator
    webview.uiDelegate = coordinator
    webview.autoresizingMask = [.width, .height]
    // Trackpad pinch zooms the canvas; the View menu's Cmd +/-/0 commands carry
    // the keyboard half of the same behaviour.
    webview.allowsMagnification = true
    webview.setAccessibilityIdentifier(Self.canvasAccessibilityIdentifier)
    addSubview(webview)
    webView = webview
    // Above the web view, so clicks in the strip reach it first.
    addSubview(titlebarStrip, positioned: .above, relativeTo: webview)
    layoutTitlebarStrip()

    let shellURL = CanvasSecurityPolicy.shellDocumentURL()
    guard let shellURL else {
      NSLog("ThinTalk canvas: the bundled shell document could not be located")
      return
    }
    self.assetSchemeHandler = assetSchemeHandler
    self.artifactSchemeHandler = artifactSchemeHandler
    self.coordinator = coordinator
    _ = webview.load(URLRequest(url: shellURL))
  }
  // MARK: - Zoom

  public func adjustPageZoom(by factor: CGFloat) {
    guard let webView else { return }
    webView.pageZoom = CanvasZoomController.clampedPageZoom(current: webView.pageZoom, factor: factor)
    resendTitlebarInset()
  }

  public func resetPageZoom() {
    webView?.pageZoom = CanvasZoomController.defaultPageZoom
    resendTitlebarInset()
  }

  // MARK: - Title bar inset

  /// Records a new title bar height (and optional trailing toolbar width) and
  /// passes both to the page.
  public func applyTitlebarInset(points insetPoints: Int, trailingPoints: Int? = nil) {
    titlebarInsetPoints = insetPoints
    if let trailingPoints {
      toolbarTrailingInsetPoints = trailingPoints
    }
    layoutTitlebarStrip()
    resendTitlebarInset()
  }

  /// Updates whether the side browser sits to the right of this canvas, freeing
  /// the canvas tab strip from reserving trailing toolbar space while it does.
  public func setBrowserPaneVisible(_ isVisible: Bool) {
    guard isBrowserPaneVisible != isVisible else { return }
    isBrowserPaneVisible = isVisible
    resendTitlebarInset()
  }

  private var effectiveTrailingToolbarInsetPoints: Int? {
    guard let toolbarTrailingInsetPoints else { return nil }
    if isBrowserPaneVisible || (titlebarInsetPoints ?? 0) <= 0 {
      return 0
    }
    return toolbarTrailingInsetPoints
  }

  private func applyTitlebarInteractiveCSSRects(_ cssRects: [NSRect]) {
    titlebarInteractiveCSSRects = cssRects
    syncTitlebarInteractiveRects()
  }

  private func syncTitlebarInteractiveRects() {
    let pageZoom = webView?.pageZoom ?? 1
    let effectiveZoom = pageZoom > 0 ? pageZoom : 1
    titlebarStrip.interactiveRects = titlebarInteractiveCSSRects.map { cssRect in
      NSRect(
        x: cssRect.origin.x * effectiveZoom,
        y: cssRect.origin.y * effectiveZoom,
        width: cssRect.size.width * effectiveZoom,
        height: cssRect.size.height * effectiveZoom)
    }
  }

  /// Pins the strip to the top edge at the title bar's height in points: the
  /// native strip is not scaled by page zoom, so neither is this. A plain
  /// title bar, or full screen without one, leaves it zero high.
  private func layoutTitlebarStrip() {
    let stripHeight = CGFloat(titlebarInsetPoints ?? 0)
    titlebarStrip.frame = Self.titlebarStripFrame(in: bounds, stripHeight: stripHeight, isFlipped: isFlipped)
    titlebarStrip.autoresizingMask = isFlipped ? [.width, .maxYMargin] : [.width, .minYMargin]
  }

  nonisolated static func titlebarStripFrame(in canvasBounds: NSRect, stripHeight: CGFloat, isFlipped: Bool) -> NSRect {
    let clampedHeight = min(max(0, stripHeight), canvasBounds.height)
    let originY = isFlipped ? canvasBounds.minY : canvasBounds.maxY - clampedHeight
    return NSRect(x: canvasBounds.minX, y: originY, width: canvasBounds.width, height: clampedHeight)
  }

  /// Zoom scales the page's CSS pixels but not the native strip, so the page's
  /// inset is restated at the new zoom; a plain title bar has nothing to send.
  private func resendTitlebarInset() {
    syncTitlebarInteractiveRects()
    guard let webView, let titlebarInsetPoints else { return }
    webView.evaluateJavaScript(
      CanvasPageCommand.titlebarInsetScript(
        insetPoints: titlebarInsetPoints, pageZoom: webView.pageZoom,
        trailingPoints: effectiveTrailingToolbarInsetPoints),
      completionHandler: nil)
  }

  // MARK: - Page commands

  /// Delivers one menu or toolbar command to the page, holding it until the
  /// page has loaded when it has not yet.
  public func runPageCommand(_ pageCommand: CanvasPageCommand) {
    guard isPageLoaded else {
      commandsAwaitingPageLoad.append(pageCommand)
      return
    }
    webView?.evaluateJavaScript(pageCommand.scriptSource, completionHandler: nil)
  }

  /// Puts a draft in the page's message field. Kept until the page has loaded
  /// when it has not yet, so a link that launches the app still fills it.
  /// Switches the page's chat to `modelID`, once the page has loaded.
  public func selectChatModel(_ modelID: String) {
    guard isPageLoaded else {
      chatModelAwaitingPageLoad = modelID
      return
    }
    guard let chatModelScript = CanvasPageCommand.chatModelScript(modelID: modelID) else { return }
    webView?.evaluateJavaScript(chatModelScript, completionHandler: nil)
  }

  public func fillDraft(_ draftText: String) {
    guard isPageLoaded else {
      draftAwaitingPageLoad = draftText
      return
    }
    guard let draftScript = CanvasPageCommand.draftScript(text: draftText) else { return }
    webView?.evaluateJavaScript(draftScript, completionHandler: nil)
  }

  /// Has the next export written into `exportFolder` under its suggested
  /// name, with no save panel. It holds for one export only, so a later one
  /// asks again as usual.
  public func saveNextExportWithoutAsking(into exportFolder: URL) {
    folderForNextExport = exportFolder
  }

  private func takeFolderForNextExport() -> URL? {
    let unaskedFolder = folderForNextExport
    folderForNextExport = nil
    return unaskedFolder
  }

  private func pageDidLoad() {
    isPageLoaded = true
    let heldCommands = commandsAwaitingPageLoad
    commandsAwaitingPageLoad = []
    for heldCommand in heldCommands {
      runPageCommand(heldCommand)
    }
    if let heldDraft = draftAwaitingPageLoad {
      draftAwaitingPageLoad = nil
      fillDraft(heldDraft)
    }
    if let heldChatModel = chatModelAwaitingPageLoad {
      chatModelAwaitingPageLoad = nil
      selectChatModel(heldChatModel)
    }
  }

  /// Answers the zoom keys (⌘= and ⌘+, ⌘-, ⌘0) before the menu lookup, so each
  /// keystroke zooms exactly one step: the View menu never sees a key answered
  /// here. AppKit matches menu key equivalents against the unshifted character,
  /// so the View menu's "=" item can never answer ⌘+ itself; the canvas does.
  /// Every other key equivalent falls through so the web view and the menu keep
  /// their shortcuts.
  public override func performKeyEquivalent(with event: NSEvent) -> Bool {
    if let zoomController,
      zoomController.performZoomKey(
        keyCharacters: event.characters,
        modifierFlags: event.modifierFlags)
    {
      return true
    }
    return super.performKeyEquivalent(with: event)
  }
}
