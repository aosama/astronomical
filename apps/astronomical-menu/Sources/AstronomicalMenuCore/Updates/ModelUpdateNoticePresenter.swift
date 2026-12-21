// Announces verified Hugging Face model updates via a macOS notification when
// the main chat window is not running, respecting temporary "Not now" reminder
// cooldowns and reminding again once the cooldown passes.

import Foundation
import UserNotifications

@MainActor
protocol ModelUpdateNoticePresenting {
  /// Returns whether macOS accepted the notification request.
  func present(_ updates: [DaemonStatusDocument.AvailableModelUpdateSummary]) async -> Bool
}

@MainActor
struct ModelUpdateNoticePresenter: ModelUpdateNoticePresenting {
  /// Router identifier so clicking the notification opens `model-updates` in
  /// the main app, and a newer notification replaces any earlier unclicked one.
  nonisolated static let notificationIdentifier = "model-update-available"

  func present(_ updates: [DaemonStatusDocument.AvailableModelUpdateSummary]) async -> Bool {
    guard !updates.isEmpty,
      Bundle.main.bundleIdentifier != nil,
      Bundle.main.bundleURL.pathExtension == "app"
    else { return false }
    let notificationCenter = UNUserNotificationCenter.current()
    do {
      guard try await notificationCenter.requestAuthorization(options: [.alert]) else { return false }
      let content = UNMutableNotificationContent()
      content.title = Self.notificationTitle(for: updates)
      content.body =
        "A newer version is on Hugging Face — usually better than your current copy. Click to review and download."
      try await notificationCenter.add(
        UNNotificationRequest(
          identifier: Self.notificationIdentifier, content: content, trigger: nil))
      return true
    } catch {
      NSLog("Could not post the model update notice: \(error.localizedDescription)")
      return false
    }
  }

  nonisolated static func notificationTitle(
    for updates: [DaemonStatusDocument.AvailableModelUpdateSummary]
  ) -> String {
    guard let firstUpdate = updates.first else { return "Model update available" }
    if updates.count == 1 {
      return "Update available for \(firstUpdate.modelIdentifier)"
    }
    return "\(updates.count) model updates available"
  }
}

/// Persists when each `(huggingface_id -> revision)` update was last announced
/// as a macOS notification so notifications stay quiet during the reminder
/// cooldown and then remind again later (never permanently skipped).
struct ModelUpdateAnnouncementRecord {
  static let defaultReminderCooldownMillis: UInt64 = 4 * 60 * 60 * 1_000
  private static let storageKey = "AstronomicalModelUpdateReminderRecords"
  private let userDefaults: UserDefaults
  private let reminderCooldownMillis: UInt64

  struct StoredAnnouncement: Codable, Equatable {
    let revision: String
    let announcedAtUnixMillis: UInt64
  }

  init(
    userDefaults: UserDefaults = .standard,
    reminderCooldownMillis: UInt64 = defaultReminderCooldownMillis
  ) {
    self.userDefaults = userDefaults
    self.reminderCooldownMillis = reminderCooldownMillis
  }

  func dueUpdates(
    from updates: [DaemonStatusDocument.AvailableModelUpdateSummary],
    nowUnixMillis: UInt64
  ) -> [DaemonStatusDocument.AvailableModelUpdateSummary] {
    let announcedByRepo = storedRecords()
    return updates.filter { update in
      if let deferredUntil = update.reminderDeferredUntilUnixMillis, nowUnixMillis < deferredUntil {
        return false
      }
      guard let record = announcedByRepo[update.huggingfaceIdentifier],
        record.revision == update.availableRevision
      else {
        return true
      }
      return nowUnixMillis >= record.announcedAtUnixMillis &+ reminderCooldownMillis
    }
  }

  func recordAnnouncements(
    for updates: [DaemonStatusDocument.AvailableModelUpdateSummary],
    nowUnixMillis: UInt64
  ) {
    guard !updates.isEmpty else { return }
    var announcedByRepo = storedRecords()
    for update in updates {
      announcedByRepo[update.huggingfaceIdentifier] = StoredAnnouncement(
        revision: update.availableRevision,
        announcedAtUnixMillis: nowUnixMillis)
    }
    if let encoded = try? JSONEncoder().encode(announcedByRepo) {
      userDefaults.set(encoded, forKey: Self.storageKey)
    }
  }

  private func storedRecords() -> [String: StoredAnnouncement] {
    guard let raw = userDefaults.data(forKey: Self.storageKey),
      let decoded = try? JSONDecoder().decode([String: StoredAnnouncement].self, from: raw)
    else {
      return [:]
    }
    return decoded
  }
}

/// Coordinates macOS notifications for verified model updates when the main
/// chat app is not open (when it is open, the chat app shows its own modal
/// Download / Not now dialog directly).
@MainActor
final class ModelUpdateNoticeCoordinator {
  private let presenter: any ModelUpdateNoticePresenting
  private let announcementRecord: ModelUpdateAnnouncementRecord
  private let mainApplicationPresence: any MainApplicationPresenceChecking
  private let nowUnixMillis: () -> UInt64
  private var isPresenting = false

  init(
    presenter: any ModelUpdateNoticePresenting,
    announcementRecord: ModelUpdateAnnouncementRecord,
    mainApplicationPresence: any MainApplicationPresenceChecking,
    nowUnixMillis: @escaping () -> UInt64 = { UInt64(Date().timeIntervalSince1970 * 1_000) }
  ) {
    self.presenter = presenter
    self.announcementRecord = announcementRecord
    self.mainApplicationPresence = mainApplicationPresence
    self.nowUnixMillis = nowUnixMillis
  }

  func handleAvailableModelUpdates(
    _ updates: [DaemonStatusDocument.AvailableModelUpdateSummary]
  ) async {
    guard !isPresenting, !updates.isEmpty else { return }
    guard !mainApplicationPresence.isMainApplicationRunning else { return }
    let now = nowUnixMillis()
    let due = announcementRecord.dueUpdates(from: updates, nowUnixMillis: now)
    guard !due.isEmpty else { return }
    isPresenting = true
    defer { isPresenting = false }
    if await presenter.present(due) {
      announcementRecord.recordAnnouncements(for: due, nowUnixMillis: now)
    }
  }
}
