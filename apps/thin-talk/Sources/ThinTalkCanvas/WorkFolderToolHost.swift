import AppKit
import ThinTalkCore
import UniformTypeIdentifiers

/// Answers the page's work folder calls: one tool use, or the folder
/// button's menu.
///
/// The page names a tool and passes the model's arguments. Everything that
/// matters is decided here: where a path really is, whether the person is
/// asked, and what a command may reach. A page that renders model output
/// can therefore ask for a tool, but it cannot grant one, answer a sheet,
/// or reach a file the rules do not allow.
@MainActor
final class WorkFolderToolHost {
  private let store: WorkFolderStore
  private let homeDirectory: URL
  /// False in a sandboxed build, whose "home folder" is a private one no
  /// other app sees: tools there would work on files the person never finds.
  private let canReachThePersonsFiles: Bool
  private let windowProvider: () -> NSWindow?
  private let fileTools = WorkFolderFileTools(documentText: { DocumentTextReader.text(of: $0) })
  /// Built once, off the main thread, because finding the person's search
  /// path starts a login shell.
  private let commandRunner: Task<CommandRunner, Never>
  private var commandStopsByCallID: [String: CommandStop] = [:]
  /// The conversation the window shows, as the folder button last asked
  /// about it when the window moved to it.
  private var shownConversationID: String?
  /// Each web page being fetched, so a stop ends its download.
  private var pageFetchesByCallID: [String: Task<String, Error>] = [:]
  private let approvalSheets: ApprovalSheets

  init(
    store: WorkFolderStore,
    homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
    // macOS sets this for every sandboxed process and for no other.
    canReachThePersonsFiles: Bool = ProcessInfo.processInfo.environment["APP_SANDBOX_CONTAINER_ID"] == nil,
    approvalSheets: ApprovalSheets = ApprovalSheets(),
    windowProvider: @escaping () -> NSWindow?
  ) {
    self.approvalSheets = approvalSheets
    self.store = store
    self.homeDirectory = homeDirectory
    self.canReachThePersonsFiles = canReachThePersonsFiles
    self.windowProvider = windowProvider
    commandRunner = Task.detached { CommandRunner(homeDirectory: homeDirectory, searchPath: CommandRunner.loginShellSearchPath()) }
  }

  /// Ends the named call's command or web page fetch, if it has one. Its
  /// sheet, if any, is closed by the shared `ApprovalSheets`.
  func stopWork(callID: String) {
    commandStopsByCallID[callID]?.request()
    pageFetchesByCallID[callID]?.cancel()
  }

  // MARK: - The folder

  /// The conversation's folder as the page shows it.
  func folderState(conversationID: String) -> [String: String] {
    guard canReachThePersonsFiles, !conversationID.isEmpty else { return ["available": "false"] }
    shownConversationID = conversationID
    let chosenFolderPath = store.setting(for: conversationID).chosenFolderPath
    return ["available": "true", "name": chosenFolderPath.map { URL(fileURLWithPath: $0).lastPathComponent } ?? ""]
  }

  /// The folder button's menu: choose a folder, or show the current one.
  func showFolderMenu(conversationID: String, in view: NSView) async -> [String: String] {
    guard canReachThePersonsFiles, !conversationID.isEmpty, let window = windowProvider() else {
      return folderState(conversationID: conversationID)
    }
    let folderMenu = NSMenu()
    let chooseItem = folderMenu.addItem(withTitle: "Work in a Folder…", action: nil, keyEquivalent: "")
    let revealItem = folderMenu.addItem(withTitle: "Show Work Folder in Finder", action: nil, keyEquivalent: "")
    folderMenu.addItem(.separator())
    // Checked while the app asks. This is where "Stop Asking" is undone.
    let askItem = folderMenu.addItem(withTitle: "Ask Before Astro Acts", action: nil, keyEquivalent: "")
    askItem.state = store.setting(for: conversationID).actsWithoutAsking ? .off : .on
    let pickedItem = MenuChoice.pick(from: folderMenu, in: view)
    if pickedItem === askItem {
      try? store.update(conversationID) { $0.actsWithoutAsking.toggle() }
    }
    if pickedItem === chooseItem {
      await chooseFolder(conversationID: conversationID, window: window)
    } else if pickedItem === revealItem, let workFolder = try? store.workFolder(for: conversationID) {
      NSWorkspace.shared.activateFileViewerSelecting([workFolder.rootURL])
    }
    return folderState(conversationID: conversationID)
  }

  private func chooseFolder(conversationID: String, window: NSWindow) async {
    let folderPanel = NSOpenPanel()
    folderPanel.canChooseDirectories = true
    folderPanel.canChooseFiles = false
    folderPanel.canCreateDirectories = true
    folderPanel.allowsMultipleSelection = false
    folderPanel.prompt = "Work Here"
    folderPanel.message = "Choose the folder Astro works in for this conversation. It can read and change files there without asking."
    // The menu belongs to no tool call, so it has a call id of its own.
    let menuCallID = "work-folder-menu-\(UUID().uuidString)"
    guard let chosenURL = await approvalSheets.choose(with: folderPanel, in: window, callID: menuCallID) else { return }
    if let refusalReason = WorkFolder.reasonNotToWork(in: chosenURL, homeDirectory: homeDirectory) {
      _ = await approvalSheets.ask(
        ApprovalSheets.Question(title: "Choose a folder for this piece of work", explanation: refusalReason, buttonTitles: ["OK"]),
        in: window, callID: menuCallID)
      return
    }
    try? store.update(conversationID) { $0.chosenFolderPath = chosenURL.path }
  }

  // MARK: - Handing a file over

  /// The paper and eye buttons: the open panel at once, then the picked
  /// file is handed over to the conversation, so Astro may read it where it
  /// is without a sheet (the pick is the permission). The answer is
  /// `chosen` with the file's place as the person reads it, `nothingChosen`
  /// when the person cancelled the panel, `cancelled` when the page stopped,
  /// or `unavailable` with why.
  func chooseFileToHandOver(picturesOnly: Bool, conversationID: String, callID: String) async -> [String: String] {
    await approvalSheets.during(callID: callID) {
      await handOverStoppable(picturesOnly: picturesOnly, conversationID: conversationID, callID: callID)
    }
  }

  /// A stop from the page (the turn of `choose_file` ending) closes the
  /// panel and answers `cancelled`.
  ///
  /// It works in a sandboxed build too: there the open panel itself gives
  /// the app the picked file, which is how the Mac App Store version reads a
  /// document the person chooses.
  private func handOverStoppable(picturesOnly: Bool, conversationID: String, callID: String) async -> [String: String] {
    guard !conversationID.isEmpty else { return ["outcome": "unavailable", "reason": "no conversation is open"] }
    guard let window = windowProvider(), window.isVisible else {
      return ["outcome": "unavailable", "reason": "the conversation window is closed"]
    }
    let openPanel = NSOpenPanel()
    // Any file for the paper button: `read` decides what it can read, and a
    // type filter would grey out text files without a known extension.
    openPanel.allowedContentTypes = picturesOnly ? [.png, .jpeg] : [.data]
    openPanel.allowsMultipleSelection = false
    openPanel.canChooseDirectories = false
    openPanel.message = picturesOnly
      ? "Choose a photo for Astro to look at. It stays where it is."
      : "Choose a file for Astro to read. It stays where it is, and Astro asks before changing it."
    guard let pickedURL = await approvalSheets.choose(with: openPanel, in: window, callID: callID) else {
      return ["outcome": approvalSheets.wasStopped(callID: callID) ? "cancelled" : "nothingChosen"]
    }
    let resolvedPath = WorkFolder.resolvedPath(of: pickedURL)
    do {
      try store.handOver(resolvedFilePath: resolvedPath, to: conversationID)
    } catch {
      return ["outcome": "failed", "reason": "the choice could not be remembered: \(error.localizedDescription)"]
    }
    return ["outcome": "chosen", "path": WorkFolder.homeShortenedPath(of: resolvedPath, homeDirectory: homeDirectory)]
  }

  // MARK: - One tool use

  /// Runs one tool for the model, start to finish, as the payload the page
  /// reads: `done` with text (and a picture when one was read), or why not.
  func perform(toolName: String, arguments: [String: Any], conversationID: String, callID: String) async -> [String: String] {
    await approvalSheets.during(callID: callID) {
      await performStoppable(toolName: toolName, arguments: arguments, conversationID: conversationID, callID: callID)
    }
  }

  private func performStoppable(toolName: String, arguments: [String: Any], conversationID: String, callID: String) async -> [String: String] {
    guard !conversationID.isEmpty else { return ["outcome": "unavailable", "reason": "no conversation is open"] }
    guard canReachThePersonsFiles else {
      return await readHandedOverFileOnly(toolName: toolName, arguments: arguments, conversationID: conversationID, callID: callID)
    }
    do {
      let workFolder = try store.workFolder(for: conversationID)
      let request = try WorkFolderToolRequest(toolName: toolName, arguments: arguments, workFolder: workFolder, homeDirectory: homeDirectory)
      if case .ask(let reason, let subject) = decision(for: request, conversationID: conversationID) {
        guard let window = windowProvider(), window.isVisible else {
          return ["outcome": "unavailable", "reason": "the conversation window is closed"]
        }
        switch await ask(reason: reason, subject: subject, request: request, conversationID: conversationID, window: window, callID: callID) {
        case .allowedOnce: break
        case .stoppedAsking: try? store.update(conversationID) { $0.actsWithoutAsking = true }
        case .declined: return ["outcome": "refused"]
        case .stoppedByPage: return ["outcome": "cancelled"]
        }
      }
      // Settled again after the person answered: a link swapped in while
      // they read the sheet would otherwise send the change somewhere they
      // never saw.
      let settledAgain = try WorkFolderToolRequest(
        toolName: toolName, arguments: arguments, workFolder: workFolder, homeDirectory: homeDirectory)
      guard settledAgain.approvalSubject == request.approvalSubject else {
        throw WorkFolderToolError("The place changed while the person was being asked, so nothing was done. Try again.")
      }
      return try await carryOut(settledAgain, in: workFolder, conversationID: conversationID, callID: callID)
    } catch let toolError as WorkFolderToolError {
      return ["outcome": "failed", "reason": toolError.message]
    } catch {
      return ["outcome": "failed", "reason": error.localizedDescription]
    }
  }

  /// The policy's answer, given the conversation's "Stop Asking" choice.
  /// That choice is kept on disk, so a project worked on over many days is
  /// not asked about again each time the app is opened. It counts only for
  /// the conversation on screen: the page names the conversation a call is
  /// for, and a call naming another conversation must not borrow that
  /// conversation's "Stop Asking". It is asked about instead.
  /// Files the person picked belong to the conversation they were picked
  /// in, and are read only for calls naming that conversation.
  private func decision(for request: WorkFolderToolRequest, conversationID: String) -> WorkFolderToolPolicy.Decision {
    let conversationSetting = store.setting(for: conversationID)
    let stoppedAsking = conversationID == shownConversationID && conversationSetting.actsWithoutAsking
    return WorkFolderToolPolicy.decision(
      for: request.approvalSubject, stoppedAsking: stoppedAsking,
      handedOverFilePaths: Set(conversationSetting.handedOverFilePaths))
  }

  /// A sandboxed build has no work folder and runs no commands: its only
  /// file tool is reading a file the person handed over in the open panel,
  /// which the panel lets the app open. Paths are resolved against the
  /// app's own home folder only to find where they lead; nothing is read
  /// unless that place is a handed-over file.
  private func readHandedOverFileOnly(
    toolName: String, arguments: [String: Any], conversationID: String, callID: String
  ) async -> [String: String] {
    let unreachable = ["outcome": "unavailable", "reason": "this version of Astronomical can read only a file the person picks through choose_file"]
    guard toolName == "read" else { return unreachable }
    do {
      let placeResolver = WorkFolder(rootURL: homeDirectory)
      let request = try WorkFolderToolRequest(toolName: toolName, arguments: arguments, workFolder: placeResolver, homeDirectory: homeDirectory)
      let handedOverFilePaths = store.setting(for: conversationID).handedOverFilePaths
      guard case .look(let location) = request.approvalSubject, handedOverFilePaths.contains(location.fileURL.path) else {
        return unreachable
      }
      return try await carryOut(request, in: placeResolver, conversationID: conversationID, callID: callID)
    } catch let toolError as WorkFolderToolError {
      return ["outcome": "failed", "reason": toolError.message]
    } catch {
      return ["outcome": "failed", "reason": error.localizedDescription]
    }
  }

  private func carryOut(
    _ request: WorkFolderToolRequest, in workFolder: WorkFolder, conversationID: String, callID: String
  ) async throws -> [String: String] {
    switch request {
    case .runCommand(let command, let timeoutSeconds):
      let stop = CommandStop()
      commandStopsByCallID[callID] = stop
      defer { commandStopsByCallID[callID] = nil }
      let runner = await commandRunner.value
      let allowsInternet = store.setting(for: conversationID).commandsMayUseInternet
      // A command blocks its thread until it ends, so it is kept off the
      // main one, where the window lives.
      let commandResult = await Task.detached {
        runner.run(command, in: workFolder, timeoutSeconds: timeoutSeconds, allowsInternet: allowsInternet, stop: stop)
      }.value
      var commandAnswer = ["outcome": "done", "text": commandResult.report]
      if !commandResult.didSucceed {
        commandAnswer["ranUnsuccessfully"] = "true"
      }
      return commandAnswer
    case .openWebPage(let pageURL):
      // Fetched and reduced off the main thread, so a large or strange
      // page never freezes the window.
      let pageFetch = Task.detached { try await WebPageFetcher().readableText(ofPageAt: pageURL) }
      pageFetchesByCallID[callID] = pageFetch
      defer { pageFetchesByCallID[callID] = nil }
      return ["outcome": "done", "text": try await pageFetch.value]
    case .read, .write, .edit, .list, .search:
      let fileTools = fileTools
      switch try await Task.detached(operation: { try fileTools.carryOut(request) }).value {
      case .text(let resultText):
        return ["outcome": "done", "text": resultText]
      case .image(let base64, let mimeType):
        return ["outcome": "done", "text": "The picture is attached.", "imageBase64": base64, "imageMimeType": mimeType]
      case nil:
        return ["outcome": "failed", "reason": "That tool does not work on files."]
      }
    }
  }

  // MARK: - Asking

  private enum SheetAnswer {
    case allowedOnce
    case stoppedAsking
    case declined
    case stoppedByPage
  }

  private func ask(
    reason: WorkFolderApprovalReason, subject: String, request: WorkFolderToolRequest, conversationID: String, window: NSWindow,
    callID: String
  ) async -> SheetAnswer {
    // What is always asked about gets no way to stop the asking.
    let offersToStopAsking = !WorkFolderToolPolicy.alwaysAsks(request.approvalSubject)
    var explanation = WorkFolderSheetWording.consequence(for: reason)
    if offersToStopAsking {
      explanation += " " + WorkFolderSheetWording.stopAskingExplanation
    }
    var checkbox: ApprovalSheets.Checkbox?
    if case .runCommand = request {
      // Offered where it is needed: a command that installs or downloads
      // something fails without it, and the person is reading the command.
      checkbox = ApprovalSheets.Checkbox(
        title: WorkFolderSheetWording.internetCheckboxTitle, isOn: store.setting(for: conversationID).commandsMayUseInternet)
    }
    let buttonTitles =
      offersToStopAsking
      ? [WorkFolderSheetWording.allowTitle, WorkFolderSheetWording.stopAskingTitle, WorkFolderSheetWording.declineTitle]
      : [WorkFolderSheetWording.allowTitle, WorkFolderSheetWording.declineTitle]
    let sheetQuestion = ApprovalSheets.Question(
      title: WorkFolderSheetWording.question(for: reason), explanation: explanation, subject: subject, buttonTitles: buttonTitles,
      checkbox: checkbox)
    guard case .button(let buttonIndex, let checkboxIsOn) = await approvalSheets.ask(sheetQuestion, in: window, callID: callID) else {
      return .stoppedByPage
    }
    let isStopAsking = offersToStopAsking && buttonIndex == 1
    guard buttonIndex == 0 || isStopAsking else { return .declined }
    if checkbox != nil {
      try? store.update(conversationID) { $0.commandsMayUseInternet = checkboxIsOn }
    }
    return isStopAsking ? .stoppedAsking : .allowedOnce
  }

}

/// Shows a menu at the pointer and reports the pick.
@MainActor
private final class MenuChoice: NSObject {
  private var pickedItem: NSMenuItem?

  static func pick(from menu: NSMenu, in view: NSView) -> NSMenuItem? {
    let choice = MenuChoice()
    for menuItem in menu.items {
      menuItem.target = choice
      menuItem.action = #selector(remember(_:))
    }
    // Popping up a menu runs its own event loop and returns when it closes.
    let pointerLocation = view.convert(view.window?.mouseLocationOutsideOfEventStream ?? .zero, from: nil)
    menu.popUp(positioning: nil, at: pointerLocation, in: view)
    return choice.pickedItem
  }

  @objc private func remember(_ menuItem: NSMenuItem) {
    pickedItem = menuItem
  }
}
