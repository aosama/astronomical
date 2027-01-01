import AppKit
import SwiftUI

/// Vertical budget policy for `OrbitalTelemetryPopover` so expanded technical
/// details never push the footer (`Chat`, `Observatory`, and the `⋯` overflow
/// menu that toggles technical details back off) past the bottom edge of the
/// active display (#3789).
enum PopoverViewportPolicy {
  /// Reserves room for the NSPopover arrow, menu-bar clearance, and breathing
  /// space above the Dock or bottom edge of `NSScreen.visibleFrame`.
  static let screenVerticalMargin: CGFloat = 48
  /// Floor so the popover stays usable even on unusually short scaled displays.
  static let minimumMaximumHeight: CGFloat = 360
  /// Conservative ceiling used when AppKit cannot identify an active display.
  static let fallbackMaximumHeight: CGFloat = 760
  /// Minimum height reserved for the scrollable telemetry region between the
  /// pinned header and pinned footer.
  static let minimumScrollableBodyHeight: CGFloat = 140
  /// Initial frame-0 chrome estimates used only until `GeometryReader` reports
  /// the true rendered header and footer heights.
  static let estimatedPinnedHeaderHeight: CGFloat = 68
  static let estimatedPinnedFooterHeight: CGFloat = 56
}

/// Computes the maximum popover height that stays completely inside the active
/// display's visible frame.
func popoverMaximumHeight(visibleScreenHeight: CGFloat?) -> CGFloat {
  guard let visibleScreenHeight, visibleScreenHeight.isFinite, visibleScreenHeight > 0 else {
    return PopoverViewportPolicy.fallbackMaximumHeight
  }
  return max(
    PopoverViewportPolicy.minimumMaximumHeight,
    floor(visibleScreenHeight - PopoverViewportPolicy.screenVerticalMargin)
  )
}

/// Pure vertical allocation between the pinned chrome (header + footer) and the
/// scrollable telemetry body.
struct PopoverScrollableBodyAllocation: Equatable {
  /// Exact height to assign to the `ScrollView` once the natural body height
  /// has been measured; `nil` before the first measurement pass.
  let resolvedHeight: CGFloat?
  /// Hard upper bound for the `ScrollView` so even the unmeasured first pass
  /// cannot overflow the active screen.
  let maximumHeight: CGFloat
  /// True when the natural telemetry content exceeds the available vertical
  /// budget and requires scrolling.
  let isScrollable: Bool
}

func popoverScrollableBodyAllocation(
  naturalBodyHeight: CGFloat,
  pinnedHeaderHeight: CGFloat,
  pinnedFooterHeight: CGFloat,
  maximumPopoverHeight: CGFloat
) -> PopoverScrollableBodyAllocation {
  let effectiveHeaderHeight =
    pinnedHeaderHeight > 0
    ? pinnedHeaderHeight : PopoverViewportPolicy.estimatedPinnedHeaderHeight
  let effectiveFooterHeight =
    pinnedFooterHeight > 0
    ? pinnedFooterHeight : PopoverViewportPolicy.estimatedPinnedFooterHeight
  let remainingHeight = max(
    PopoverViewportPolicy.minimumScrollableBodyHeight,
    floor(maximumPopoverHeight - effectiveHeaderHeight - effectiveFooterHeight)
  )

  guard naturalBodyHeight.isFinite, naturalBodyHeight > 0 else {
    return PopoverScrollableBodyAllocation(
      resolvedHeight: nil,
      maximumHeight: remainingHeight,
      isScrollable: false
    )
  }

  let roundedNaturalHeight = ceil(naturalBodyHeight)
  let isScrollable = roundedNaturalHeight > remainingHeight + 0.5
  return PopoverScrollableBodyAllocation(
    resolvedHeight: min(roundedNaturalHeight, remainingHeight),
    maximumHeight: remainingHeight,
    isScrollable: isScrollable
  )
}

/// Observable vertical budget shared between `AstronomicalMenuApplication`
/// (which knows which `NSScreen` hosts the clicked status item) and
/// `OrbitalTelemetryPopover`.
@MainActor
final class PopoverViewportBudget: ObservableObject {
  @Published private(set) var maximumHeight: CGFloat

  init(visibleScreenHeight: CGFloat? = nil) {
    self.maximumHeight = popoverMaximumHeight(visibleScreenHeight: visibleScreenHeight)
  }

  func update(visibleScreenHeight: CGFloat?) {
    let updatedMaximumHeight = popoverMaximumHeight(visibleScreenHeight: visibleScreenHeight)
    if abs(updatedMaximumHeight - maximumHeight) > 0.5 {
      maximumHeight = updatedMaximumHeight
    }
  }
}

/// Preference keys used to measure the rendered heights of the popover's three
/// vertical zones without altering child view identity.
struct PopoverPinnedHeaderHeightKey: PreferenceKey {
  static let defaultValue: CGFloat = 0
  static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
    value = max(value, nextValue())
  }
}

struct PopoverScrollableBodyHeightKey: PreferenceKey {
  static let defaultValue: CGFloat = 0
  static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
    value = max(value, nextValue())
  }
}

struct PopoverPinnedFooterHeightKey: PreferenceKey {
  static let defaultValue: CGFloat = 0
  static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
    value = max(value, nextValue())
  }
}

struct PopoverHeightReporter<Key: PreferenceKey>: View where Key.Value == CGFloat {
  var body: some View {
    GeometryReader { geometry in
      Color.clear.preference(key: Key.self, value: geometry.size.height)
    }
  }
}
