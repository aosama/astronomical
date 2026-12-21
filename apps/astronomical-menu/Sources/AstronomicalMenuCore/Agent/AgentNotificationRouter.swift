// The agent's one notification delegate.
//
// macOS allows a process a single delegate for its notifications, and the
// agent posts two kinds (Neural Engine status, and an available update), so
// the delegate role lives here rather than in either presenter.

import Foundation
import UserNotifications

@MainActor
final class AgentNotificationRouter: NSObject, UNUserNotificationCenterDelegate {
  /// Runs when someone clicks the app "update available" notification.
  var onUpdateNoticeOpened: (@MainActor () -> Void)?
  /// Runs when someone clicks the Hugging Face model update notification.
  var onModelUpdateNoticeOpened: (@MainActor () -> Void)?

  init(registerWithNotificationCenter: Bool = true) {
    super.init()
    // The center requires a real .app bundle proxy and throws under xctest or
    // bare executables even when Bundle.main.bundleIdentifier is populated.
    guard registerWithNotificationCenter,
      Bundle.main.bundleIdentifier != nil,
      Bundle.main.bundleURL.pathExtension == "app"
    else { return }
    UNUserNotificationCenter.current().delegate = self
  }

  // macOS hides a banner from the frontmost app by default, and the agent is
  // frontmost whenever its popover is open, which is also when its news is
  // most likely to arrive.
  nonisolated func userNotificationCenter(
    _ center: UNUserNotificationCenter, willPresent notification: UNNotification
  ) async -> UNNotificationPresentationOptions {
    [.banner]
  }

  nonisolated func userNotificationCenter(
    _ center: UNUserNotificationCenter, didReceive response: UNNotificationResponse
  ) async {
    let openedNotificationIdentifier = response.notification.request.identifier
    await routeOpenedNotification(identifier: openedNotificationIdentifier)
  }

  func routeOpenedNotification(identifier: String) {
    switch identifier {
    case UpdateNoticePresenter.notificationIdentifier:
      onUpdateNoticeOpened?()
    case ModelUpdateNoticePresenter.notificationIdentifier:
      onModelUpdateNoticeOpened?()
    default:
      break
    }
  }
}
