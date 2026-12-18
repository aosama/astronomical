import Foundation

/// Observable UI state for the native embedded browser side pane. Kept apart
/// from `BrowserPaneController` so SwiftUI views only render published values.
@MainActor
public final class BrowserPaneModel: ObservableObject {
  public static let defaultPaneWidth: CGFloat = 520
  public static let minPaneWidth: CGFloat = 360
  public static let maxPaneWidth: CGFloat = 900

  @Published public var isVisible = false
  @Published public var currentURLString = ""
  @Published public var pageTitle = ""
  @Published public var isLoading = false
  @Published public var canGoBack = false
  @Published public var canGoForward = false
  @Published public var isAgentRunning = false
  @Published public var errorBanner: String?
  @Published public var hasVisitedPage = false
  @Published public var paneWidth: CGFloat = defaultPaneWidth

  public init() {}

  public var isSecureHTTPS: Bool {
    currentURLString.lowercased().hasPrefix("https://")
  }

  public static func clampedPaneWidth(_ requested: CGFloat) -> CGFloat {
    guard requested.isFinite else { return defaultPaneWidth }
    return min(maxPaneWidth, max(minPaneWidth, requested.rounded()))
  }
}
