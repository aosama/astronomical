import AppKit

/// What a double-click on a title bar does, as the person set it in System
/// Settings ▸ Desktop & Dock ("Double-click a window's title bar to").
public enum TitlebarDoubleClickAction: Equatable, Sendable {
  case zoom
  case minimize
  case doNothing

  /// The action for the stored settings, read the way AppKit's own title bars
  /// do. The newer key holds "Minimize", "None", or a zoom choice
  /// ("Maximize", or "Fill" since macOS 15); without it, the older yes-or-no
  /// minimise key decides, and a Mac that never changed either zooms, which is
  /// the system default.
  public static func from(actionOnDoubleClick: String?, minimizesOnDoubleClick: Bool) -> TitlebarDoubleClickAction {
    switch actionOnDoubleClick {
    case "Minimize": return .minimize
    case "None": return .doNothing
    case .some: return .zoom
    case nil: return minimizesOnDoubleClick ? .minimize : .zoom
    }
  }

  /// The person's current choice.
  public static func current() -> TitlebarDoubleClickAction {
    let defaults = UserDefaults.standard
    return from(
      actionOnDoubleClick: defaults.string(forKey: "AppleActionOnDoubleClick"),
      minimizesOnDoubleClick: defaults.bool(forKey: "AppleMiniaturizeOnDoubleClick"))
  }
}

/// The window's title bar strip, laid over the top of the conversation page.
///
/// The window draws its content under a transparent title bar, and the
/// conversation scrolls up under the strip on purpose. Over the page, the web
/// view received the clicks in that strip: a double-click selected a word
/// instead of zooming the window, and a drag selected text instead of moving
/// it. This view sits above the web view and does what a title bar does, while
/// letting clicks inside reported interactive tab controls pass straight
/// through to the web view. The toolbar's own buttons live above the content
/// view entirely and are unaffected.
final class TitlebarStripView: NSView {
  /// Caps page-reported regions so malformed messages cannot bog down hit-testing.
  nonisolated private static let maximumInteractiveRectCount = 64

  /// Top-down rectangles (in AppKit points relative to the top-left of the
  /// canvas) where clicks and scrolls pass through to the web view underneath.
  var interactiveRects: [NSRect] = []

  override func hitTest(_ point: NSPoint) -> NSView? {
    let localPoint = convert(point, from: superview)
    guard bounds.contains(localPoint) else { return nil }
    if Self.isInteractivePoint(localPoint, in: bounds, interactiveRects: interactiveRects, isFlipped: isFlipped) {
      return nil
    }
    return super.hitTest(point)
  }

  override func mouseDown(with event: NSEvent) {
    guard let window else { return }
    if event.clickCount >= 2 {
      // Read on every double-click, so a change in System Settings applies at once.
      switch TitlebarDoubleClickAction.current() {
      case .zoom: window.performZoom(nil)
      case .minimize: window.performMiniaturize(nil)
      case .doNothing: break
      }
      return
    }
    window.performDrag(with: event)
  }

  /// A press here never starts a text selection or a page gesture underneath.
  override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

  /// Returns true when `localPoint` falls inside any top-down interactive
  /// region reported by the web page for unified titlebar controls.
  nonisolated static func isInteractivePoint(
    _ localPoint: NSPoint, in stripBounds: NSRect, interactiveRects: [NSRect], isFlipped: Bool
  ) -> Bool {
    guard !interactiveRects.isEmpty else { return false }
    let topDownY = isFlipped ? localPoint.y : stripBounds.height - localPoint.y
    let topDownPoint = NSPoint(x: localPoint.x, y: topDownY)
    return interactiveRects.contains { $0.contains(topDownPoint) }
  }

  /// Decodes page-reported `{x, y, width, height}` CSS rects into finite,
  /// positive-area AppKit point rects scaled by `pageZoom`.
  nonisolated static func parseInteractiveRects(from rawRects: Any?, pageZoom: CGFloat = 1) -> [NSRect] {
    guard let rectEntries = rawRects as? [[String: Any]] else { return [] }
    let effectiveZoom = pageZoom > 0 ? Double(pageZoom) : 1.0
    var parsedRects: [NSRect] = []
    parsedRects.reserveCapacity(min(rectEntries.count, maximumInteractiveRectCount))
    for entry in rectEntries.prefix(maximumInteractiveRectCount) {
      guard
        let rawX = (entry["x"] as? NSNumber)?.doubleValue,
        let rawY = (entry["y"] as? NSNumber)?.doubleValue,
        let rawWidth = (entry["width"] as? NSNumber)?.doubleValue,
        let rawHeight = (entry["height"] as? NSNumber)?.doubleValue,
        rawX.isFinite, rawY.isFinite, rawWidth.isFinite, rawHeight.isFinite,
        rawWidth > 0, rawHeight > 0
      else { continue }
      parsedRects.append(
        NSRect(
          x: rawX * effectiveZoom,
          y: rawY * effectiveZoom,
          width: rawWidth * effectiveZoom,
          height: rawHeight * effectiveZoom))
    }
    return parsedRects
  }
}
