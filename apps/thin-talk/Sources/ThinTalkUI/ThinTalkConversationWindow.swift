import AppKit
import SwiftUI
import ThinTalkCanvas
import ThinTalkCore

/// The one conversation window both hosts open: the Astronomical main app's chat
/// window and the standalone development app. Building it in one place keeps
/// the shipped window and the one developers look at from drifting apart, which
/// is how the standalone app came to have a hidden title bar the shipped one
/// never had.
///
/// The frame follows Apple's own chat apps: the content runs under a
/// transparent title bar, the title text is hidden (the window keeps its title
/// for the Window menu, Mission Control and VoiceOver), and a unified toolbar
/// holds the sidebar toggle and New Chat. Window tabs are disabled because a
/// conversation window has nothing to tab.
/// Holds `NotificationCenter` tokens and removes them automatically on `deinit`
/// without requiring `@MainActor` isolation during deallocation.
private final class WindowNotificationObserverBag: @unchecked Sendable {
  private var tokens: [NSObjectProtocol] = []

  func append(_ token: NSObjectProtocol) {
    tokens.append(token)
  }

  deinit {
    for token in tokens {
      NotificationCenter.default.removeObserver(token)
    }
  }
}

@MainActor
public final class ThinTalkConversationWindow {
  public static let defaultContentSize = NSSize(width: 1080, height: 720)
  /// Below this the sidebar and the composer pills start overlapping.
  public static let minimumContentSize = NSSize(width: 640, height: 420)

  public let window: NSWindow
  public let conversationActions: ThinTalkConversationActions
  // NSToolbar holds its delegate weakly, so the window object owns it.
  private let toolbarController: ThinTalkToolbarController
  private let commandController: CanvasCommandController
  private let browserController: BrowserPaneController
  private let windowObservers = WindowNotificationObserverBag()

  /// `restartEngine` is the host's way to restart the local engine, offered
  /// by Astro's welcome when the engine never answers; nil where the host
  /// has none (the standalone development app).
  public init(applicationIdentity: ThinTalkApplicationIdentity, restartEngine: (@MainActor () -> Void)? = nil) {
    let zoomController = CanvasZoomController()
    let commandController = CanvasCommandController()
    let browserController = BrowserPaneController()
    self.commandController = commandController
    self.browserController = browserController
    conversationActions = ThinTalkConversationActions(
      commandController: commandController, zoomController: zoomController, browserController: browserController)
    toolbarController = ThinTalkToolbarController(conversationActions: conversationActions)
    window = Self.makeFramedWindow(
      title: applicationIdentity.windowTitle, toolbar: toolbarController.makeToolbar())
    conversationActions.hostWindow = window
    window.contentView = NSHostingView(
      rootView: RootView(
        applicationIdentity: applicationIdentity,
        zoomController: zoomController,
        commandController: commandController,
        titlebarInset: Self.titlebarInset(of: window),
        toolbarTrailingInset: Self.trailingToolbarInset(of: window),
        restartEngine: restartEngine,
        browserController: browserController))
    window.center()
    observeWindowLifecycle()
  }

  /// Tracks full-screen titlebar inset changes and clears ephemeral browser
  /// pane state whenever the conversation window closes.
  private func observeWindowLifecycle() {
    for titlebarChange in [NSWindow.didEnterFullScreenNotification, NSWindow.didExitFullScreenNotification] {
      let observer = NotificationCenter.default.addObserver(
        forName: titlebarChange, object: window, queue: .main
      ) { [weak self] _ in
        MainActor.assumeIsolated { self?.remeasureTitlebarInset() }
      }
      windowObservers.append(observer)
    }
    let closeObserver = NotificationCenter.default.addObserver(
      forName: NSWindow.willCloseNotification, object: window, queue: .main
    ) { [weak self] _ in
      MainActor.assumeIsolated {
        self?.browserController.closeAndClear()
        self?.commandController.cancelTransientActivity()
      }
    }
    windowObservers.append(closeObserver)
  }

  private func remeasureTitlebarInset() {
    commandController.applyTitlebarInset(
      points: Self.titlebarInset(of: window), trailingPoints: Self.trailingToolbarInset(of: window))
  }

  static func makeFramedWindow(title: String, toolbar: NSToolbar) -> NSWindow {
    let window = NSWindow(
      contentRect: NSRect(origin: .zero, size: defaultContentSize),
      styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
      backing: .buffered,
      defer: false)
    window.title = title
    window.titleVisibility = .hidden
    window.titlebarAppearsTransparent = true
    window.tabbingMode = .disallowed
    window.isReleasedWhenClosed = false
    window.contentMinSize = minimumContentSize
    window.toolbar = toolbar
    window.toolbarStyle = .unified
    return window
  }

  /// How far the title bar and toolbar reach into the content, in points. The
  /// page starts below this strip because the strip, not the page, receives the
  /// clicks there; that is what lets the window be dragged by its top edge.
  static func titlebarInset(of window: NSWindow) -> Int {
    let titlebarHeight = window.frame.height - window.contentLayoutRect.height
    return max(0, Int(titlebarHeight.rounded(.up)))
  }

  /// Width in points reserved on the right of the unified title bar for the
  /// trailing toolbar controls after `.flexibleSpace`, so unified canvas tabs
  /// align cleanly beside them without overlapping.
  static func trailingToolbarInset(of window: NSWindow) -> Int {
    guard titlebarInset(of: window) > 0, let items = window.toolbar?.items else { return 0 }
    guard let flexibleSpaceIndex = items.lastIndex(where: { $0.itemIdentifier == .flexibleSpace }) else { return 0 }
    let trailingControlCount = items[(flexibleSpaceIndex + 1)...].count
    guard trailingControlCount > 0 else { return 0 }
    return min(320, 24 + trailingControlCount * 40)
  }
}
