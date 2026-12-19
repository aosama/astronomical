import AppKit

/// Every question the chat window puts to the person on a sheet, and every
/// panel a tool opens, shown one way and stopped one way.
///
/// Three hosts ask: today's file and search tools, the coding tool
/// connector and the work folder tools. Each decides what to ask; this
/// shows it. It also owns what all three need around a sheet: knowing which
/// call a sheet belongs to, so stopping a turn closes it, and remembering a
/// stop that arrives before the sheet appears, so a stopped call never
/// shows one late. The window has one of these, shared by all three, since
/// it can show only one sheet at a time anyway.
@MainActor
final class ApprovalSheets {
  /// One question.
  struct Question {
    let title: String
    let explanation: String
    /// The exact command, path, address or change the question is about,
    /// shown in a fixed-width face so every character can be read.
    let subject: String?
    /// The first is the default; the last answers Escape, as "no" does on
    /// other Mac sheets.
    let buttonTitles: [String]
    let checkbox: Checkbox?

    init(title: String, explanation: String, subject: String? = nil, buttonTitles: [String], checkbox: Checkbox? = nil) {
      self.title = title
      self.explanation = explanation
      self.subject = subject
      self.buttonTitles = buttonTitles
      self.checkbox = checkbox
    }
  }

  struct Checkbox {
    let title: String
    let isOn: Bool
  }

  enum Answer: Equatable {
    /// The person pressed the button at this position.
    case button(index: Int, checkboxIsOn: Bool)
    /// The turn was stopped: the sheet closed, or never opened.
    case stoppedByPage
  }

  private var activeCallIDs = Set<String>()
  private var stoppedCallIDs = Set<String>()
  /// How to close each call's sheet or panel while it shows. Kept per call,
  /// so a stop always closes the right one.
  private var closeActionsByCallID: [String: () -> Void] = [:]
  /// One sheet shows at a time; the others wait their turn here. A window
  /// can show only one sheet, and a second one AppKit queued by itself
  /// could not be closed by a stop.
  private var isShowingASheet = false
  private var callsWaitingToShow: [CheckedContinuation<Void, Never>] = []

  /// Runs one call's whole life. While it runs, a stop for it is
  /// remembered even before any sheet appears; afterwards it is forgotten,
  /// so a late stop for a finished call changes nothing.
  func during<Outcome>(callID: String, _ work: () async -> Outcome) async -> Outcome {
    activeCallIDs.insert(callID)
    defer {
      activeCallIDs.remove(callID)
      stoppedCallIDs.remove(callID)
    }
    return await work()
  }

  /// Stops a call: closes its sheet or panel if one is showing, and
  /// otherwise makes sure it never shows one.
  func stop(callID: String) {
    guard activeCallIDs.contains(callID) else { return }
    stoppedCallIDs.insert(callID)
    closeActionsByCallID[callID]?()
  }

  /// Stops every active call and dismisses any open sheet or panel.
  func stopAll() {
    for activeCallID in Array(activeCallIDs) {
      stop(callID: activeCallID)
    }
  }

  func wasStopped(callID: String) -> Bool {
    stoppedCallIDs.contains(callID)
  }

  func ask(_ question: Question, in window: NSWindow, callID: String) async -> Answer {
    let alert = NSAlert()
    alert.messageText = question.title
    alert.informativeText = question.explanation
    if let subject = question.subject {
      alert.accessoryView = Self.subjectView(showing: subject)
    }
    for (buttonIndex, buttonTitle) in question.buttonTitles.enumerated() {
      let button = alert.addButton(withTitle: buttonTitle)
      if buttonIndex == question.buttonTitles.count - 1, buttonIndex > 0 {
        button.keyEquivalent = "\u{1b}"
      }
    }
    if let checkbox = question.checkbox {
      alert.showsSuppressionButton = true
      alert.suppressionButton?.title = checkbox.title
      alert.suppressionButton?.state = checkbox.isOn ? .on : .off
    }
    let response = await present(callID: callID, close: { [weak window] in window?.endSheet(alert.window, returnCode: .abort) }) {
      await alert.beginSheetModal(for: window)
    }
    let buttonIndex = response.rawValue - NSApplication.ModalResponse.alertFirstButtonReturn.rawValue
    // Checked again after the sheet: a stop that came while the person was
    // reading it must win over a yes pressed a moment later.
    guard response != .abort, !wasStopped(callID: callID), question.buttonTitles.indices.contains(buttonIndex) else {
      return .stoppedByPage
    }
    return .button(index: buttonIndex, checkboxIsOn: alert.suppressionButton?.state == .on)
  }

  /// Shows an open or save panel for a call; nil when it was cancelled or
  /// the turn stopped.
  func choose(with panel: NSSavePanel, in window: NSWindow, callID: String) async -> URL? {
    let response = await present(callID: callID, close: { [weak panel] in panel?.cancel(nil) }) {
      await panel.beginSheetModal(for: window)
    }
    return response == .OK && !wasStopped(callID: callID) ? panel.url : nil
  }

  /// Shows a sheet or panel when its turn comes, unless its call was
  /// stopped while it waited, in which case it is never shown.
  private func present(
    callID: String, close: @escaping () -> Void, _ show: () async -> NSApplication.ModalResponse
  ) async -> NSApplication.ModalResponse {
    await waitForTurnToShow()
    defer { endTurnToShow() }
    guard !wasStopped(callID: callID) else { return .abort }
    closeActionsByCallID[callID] = close
    defer { closeActionsByCallID[callID] = nil }
    return await show()
  }

  private func waitForTurnToShow() async {
    guard isShowingASheet else {
      isShowingASheet = true
      return
    }
    await withCheckedContinuation { callsWaitingToShow.append($0) }
  }

  private func endTurnToShow() {
    if callsWaitingToShow.isEmpty {
      isShowingASheet = false
    } else {
      callsWaitingToShow.removeFirst().resume()
    }
  }

  /// Tall enough for a short command to show whole and a long change to
  /// scroll, so the sheet never grows taller than the screen.
  private static func subjectView(showing subject: String) -> NSView {
    let lineCount = subject.split(separator: "\n", omittingEmptySubsequences: false).count
    let viewHeight = CGFloat(min(max(lineCount * 16 + 16, 48), 180))
    let scrollView = NSScrollView(frame: NSRect(x: 0, y: 0, width: 460, height: viewHeight))
    scrollView.hasVerticalScroller = true
    scrollView.borderType = .bezelBorder
    let textView = NSTextView(frame: scrollView.contentView.bounds)
    textView.isEditable = false
    textView.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
    textView.string = subject
    textView.autoresizingMask = [.width]
    textView.isVerticallyResizable = true
    textView.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
    textView.textContainerInset = NSSize(width: 4, height: 6)
    scrollView.documentView = textView
    // The person reads from the first line. The sheet lays its views out
    // after this returns, so the scroll back to the top has to wait for it.
    DispatchQueue.main.async { textView.scrollRangeToVisible(NSRange(location: 0, length: 0)) }
    return scrollView
  }
}
