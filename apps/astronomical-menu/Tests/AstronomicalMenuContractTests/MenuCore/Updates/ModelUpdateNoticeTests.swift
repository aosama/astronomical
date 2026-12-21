import Foundation
import XCTest

@testable import AstronomicalMenuCore

@MainActor
private final class RecordingModelUpdateNoticePresenter: ModelUpdateNoticePresenting {
  var shouldAccept = true
  var presentedBatches: [[DaemonStatusDocument.AvailableModelUpdateSummary]] = []

  func present(_ updates: [DaemonStatusDocument.AvailableModelUpdateSummary]) async -> Bool {
    presentedBatches.append(updates)
    return shouldAccept
  }
}

private struct FixedMainApplicationPresence: MainApplicationPresenceChecking {
  var isMainApplicationRunning: Bool
}

final class ModelUpdateNoticeTests: XCTestCase {
  private func sampleUpdate(
    huggingfaceIdentifier: String = "ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
    modelIdentifier: String = "Ternary-Bonsai-2-2B-ANE",
    revision: String = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    reminderDeferredUntilUnixMillis: UInt64? = nil
  ) -> DaemonStatusDocument.AvailableModelUpdateSummary {
    DaemonStatusDocument.AvailableModelUpdateSummary(
      huggingfaceIdentifier: huggingfaceIdentifier,
      modelIdentifier: modelIdentifier,
      availableRevision: revision,
      source: "hugging_face",
      approximateSizeBytes: 2_813_203_579,
      reminderDeferredUntilUnixMillis: reminderDeferredUntilUnixMillis
    )
  }

  private func isolatedUserDefaults() -> UserDefaults {
    let suiteName = "dev.astronomical.tests.model-updates.\(UUID().uuidString)"
    let defaults = UserDefaults(suiteName: suiteName)!
    defaults.removePersistentDomain(forName: suiteName)
    return defaults
  }

  func test_should_decode_available_model_updates_and_default_to_empty_when_absent() throws {
    let statusWithUpdateJSON = Data(
      """
      {
        "status": "ready",
        "activity": "idle",
        "available_model_updates": [
          {
            "huggingface_id": "ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
            "model_id": "Ternary-Bonsai-2-2B-ANE",
            "available_revision": "1111111111111111111111111111111111111111",
            "source": "hugging_face",
            "approximate_size_bytes": 2813203579,
            "reminder_deferred_until_unix_millis": 1700014400000
          }
        ]
      }
      """.utf8)
    let decodedWithUpdate = try JSONDecoder().decode(
      DaemonStatusDocument.self, from: statusWithUpdateJSON)
    XCTAssertEqual(decodedWithUpdate.availableModelUpdates.count, 1)
    XCTAssertEqual(
      decodedWithUpdate.availableModelUpdates[0].modelIdentifier, "Ternary-Bonsai-2-2B-ANE")
    XCTAssertEqual(
      decodedWithUpdate.availableModelUpdates[0].reminderDeferredUntilUnixMillis, 1_700_014_400_000)

    let legacyStatusJSON = Data(#"{"status": "ready", "activity": "idle"}"#.utf8)
    let decodedLegacy = try JSONDecoder().decode(DaemonStatusDocument.self, from: legacyStatusJSON)
    XCTAssertTrue(decodedLegacy.availableModelUpdates.isEmpty)
  }

  func test_should_format_popover_row_and_notification_titles_for_empty_single_and_multiple_updates() {
    XCTAssertEqual(ModelUpdateAvailableRow.title(for: []), "Models are up to date")
    let oneUpdate = [sampleUpdate()]
    XCTAssertEqual(ModelUpdateAvailableRow.title(for: oneUpdate), "Update for Ternary-Bonsai-2-2B-ANE")
    XCTAssertEqual(
      ModelUpdateNoticePresenter.notificationTitle(for: oneUpdate),
      "Update available for Ternary-Bonsai-2-2B-ANE")

    let twoUpdates = [
      sampleUpdate(),
      sampleUpdate(
        huggingfaceIdentifier: "acme/second-model",
        modelIdentifier: "second-model",
        revision: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
    ]
    XCTAssertEqual(ModelUpdateAvailableRow.title(for: twoUpdates), "2 model updates available")
    XCTAssertEqual(
      ModelUpdateNoticePresenter.notificationTitle(for: twoUpdates), "2 model updates available")
  }

  @MainActor
  func test_should_remind_again_after_cooldown_respect_not_now_deferral_and_reannounce_newer_revision() async {
    let presenter = RecordingModelUpdateNoticePresenter()
    let cooldown: UInt64 = 4 * 60 * 60 * 1_000
    let record = ModelUpdateAnnouncementRecord(
      userDefaults: isolatedUserDefaults(),
      reminderCooldownMillis: cooldown)
    var nowMillis: UInt64 = 1_700_000_000_000

    let openAppCoordinator = ModelUpdateNoticeCoordinator(
      presenter: presenter,
      announcementRecord: record,
      mainApplicationPresence: FixedMainApplicationPresence(isMainApplicationRunning: true),
      nowUnixMillis: { nowMillis })

    let firstRevision = sampleUpdate(revision: "1111111111111111111111111111111111111111")
    await openAppCoordinator.handleAvailableModelUpdates([firstRevision])
    XCTAssertTrue(
      presenter.presentedBatches.isEmpty,
      "main chat window already prompts directly when open")

    let closedAppCoordinator = ModelUpdateNoticeCoordinator(
      presenter: presenter,
      announcementRecord: record,
      mainApplicationPresence: FixedMainApplicationPresence(isMainApplicationRunning: false),
      nowUnixMillis: { nowMillis })

    // Deferred ("Not now") update stays quiet until its deadline passes.
    let deferredUpdate = sampleUpdate(
      revision: "1111111111111111111111111111111111111111",
      reminderDeferredUntilUnixMillis: nowMillis + 60_000)
    await closedAppCoordinator.handleAvailableModelUpdates([deferredUpdate])
    XCTAssertTrue(presenter.presentedBatches.isEmpty)

    // Once due, a declined notification is not recorded so the next attempt retries.
    nowMillis += 60_000
    presenter.shouldAccept = false
    await closedAppCoordinator.handleAvailableModelUpdates([firstRevision])
    XCTAssertEqual(presenter.presentedBatches.count, 1)

    presenter.shouldAccept = true
    await closedAppCoordinator.handleAvailableModelUpdates([firstRevision])
    XCTAssertEqual(presenter.presentedBatches.count, 2)

    // Quiet during cooldown window.
    nowMillis += cooldown / 2
    await closedAppCoordinator.handleAvailableModelUpdates([firstRevision])
    XCTAssertEqual(presenter.presentedBatches.count, 2)

    // After cooldown elapses, reminds again for the same revision.
    nowMillis += cooldown / 2
    await closedAppCoordinator.handleAvailableModelUpdates([firstRevision])
    XCTAssertEqual(presenter.presentedBatches.count, 3)

    // A newer commit SHA triggers immediately even inside cooldown.
    let secondRevision = sampleUpdate(revision: "2222222222222222222222222222222222222222")
    await closedAppCoordinator.handleAvailableModelUpdates([secondRevision])
    XCTAssertEqual(presenter.presentedBatches.count, 4)
    XCTAssertEqual(presenter.presentedBatches.last, [secondRevision])
  }

  @MainActor
  func test_should_route_app_and_model_update_notifications_to_separate_handlers() {
    let router = AgentNotificationRouter()
    var openedTargets: [String] = []
    router.onUpdateNoticeOpened = { openedTargets.append("app-update") }
    router.onModelUpdateNoticeOpened = { openedTargets.append("model-update") }

    router.routeOpenedNotification(identifier: UpdateNoticePresenter.notificationIdentifier)
    router.routeOpenedNotification(identifier: ModelUpdateNoticePresenter.notificationIdentifier)
    router.routeOpenedNotification(identifier: "unrelated-notification")

    XCTAssertEqual(openedTargets, ["app-update", "model-update"])
  }
}
