import AppKit
import Foundation
import WebKit

/// Options translated from WebKit's `WKOpenPanelParameters` into an `NSOpenPanel`.
public struct CanvasOpenPanelOptions: Equatable, Sendable {
  public let allowsMultipleSelection: Bool
  public let allowsDirectories: Bool

  public init(allowsMultipleSelection: Bool, allowsDirectories: Bool) {
    self.allowsMultipleSelection = allowsMultipleSelection
    self.allowsDirectories = allowsDirectories
  }
}

/// Configures and presents macOS's native `NSOpenPanel` when the canvas shell's
/// `<input type="file">` requests files (such as the composer paperclip button).
@MainActor
public enum CanvasOpenPanelPresenter {
  /// Applies WebKit's open-panel options onto `NSOpenPanel`.
  public static func configureOpenPanel(_ openPanel: NSOpenPanel, options: CanvasOpenPanelOptions) {
    openPanel.canChooseFiles = true
    openPanel.canChooseDirectories = options.allowsDirectories
    openPanel.allowsMultipleSelection = options.allowsMultipleSelection
    openPanel.canCreateDirectories = false
    openPanel.resolvesAliases = true
    openPanel.prompt = "Attach"
  }

  /// Enforces the main-frame boundary so sandboxed artifact iframes can never
  /// prompt for host files, then delegates presentation to `presentPanel`.
  public static func resolveSelection(
    isMainFrame: Bool,
    options: CanvasOpenPanelOptions,
    presentPanel: (CanvasOpenPanelOptions) -> [URL]?
  ) -> [URL]? {
    guard isMainFrame else { return nil }
    guard let selectedURLs = presentPanel(options), !selectedURLs.isEmpty else { return nil }
    return selectedURLs
  }

  /// Presents a native `NSOpenPanel` attached as a sheet on `hostWindow` when
  /// visible, falling back to an application-modal panel otherwise.
  public static func presentNativePanel(
    options: CanvasOpenPanelOptions,
    hostWindow: NSWindow?,
    completionHandler: @escaping @MainActor ([URL]?) -> Void
  ) {
    let openPanel = NSOpenPanel()
    configureOpenPanel(openPanel, options: options)
    if let hostWindow, hostWindow.isVisible {
      openPanel.beginSheetModal(for: hostWindow) { modalResponse in
        let chosenURLs = modalResponse == .OK && !openPanel.urls.isEmpty ? openPanel.urls : nil
        completionHandler(chosenURLs)
      }
      return
    }
    let modalResponse = openPanel.runModal()
    let chosenURLs = modalResponse == .OK && !openPanel.urls.isEmpty ? openPanel.urls : nil
    completionHandler(chosenURLs)
  }
}

/// Bridges HTML `<input type="file">` requests from the main Thin Talk shell
/// document into macOS's native `NSOpenPanel`. Without `WKUIDelegate`, AppKit
/// `WKWebView` silently cancels every file-input click.
extension CanvasCoordinator: WKUIDelegate {
  func webView(
    _ webView: WKWebView,
    runOpenPanelWith parameters: WKOpenPanelParameters,
    initiatedByFrame frame: WKFrameInfo,
    completionHandler: @escaping @MainActor ([URL]?) -> Void
  ) {
    // Reject file-picker requests originating from sandboxed artifact subframes.
    guard frame.isMainFrame else {
      completionHandler(nil)
      return
    }
    let panelOptions = CanvasOpenPanelOptions(
      allowsMultipleSelection: parameters.allowsMultipleSelection,
      allowsDirectories: parameters.allowsDirectories)
    CanvasOpenPanelPresenter.presentNativePanel(
      options: panelOptions,
      hostWindow: webView.window,
      completionHandler: completionHandler)
  }
}
