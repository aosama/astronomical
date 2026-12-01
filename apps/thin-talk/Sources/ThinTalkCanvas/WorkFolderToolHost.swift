import AppKit
import ThinTalkCore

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
  private var policy = WorkFolderToolPolicy()
  /// Built once, off the main thread, because finding the person's search
  /// path starts a login shell.
  private let commandRunner: Task<CommandRunner, Never>
  private var commandStopsByCallID: [String: CommandStop] = [:]
  private var presentedCallID: String?
  private var dismissPresentedSheet: (() -> Void)?

  /// The most of a page that is read; a larger answer is not text to read.
  private static let maximumWebPageBytes = 2 * 1024 * 1024
  private static let webPageTimeoutSeconds: TimeInterval = 20

  init(
    store: WorkFolderStore,
    homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
    // macOS sets this for every sandboxed process and for no other.
    canReachThePersonsFiles: Bool = ProcessInfo.processInfo.environment["APP_SANDBOX_CONTAINER_ID"] == nil,
    windowProvider: @escaping () -> NSWindow?
  ) {
    self.store = store
    self.homeDirectory = homeDirectory
    self.canReachThePersonsFiles = canReachThePersonsFiles
    self.windowProvider = windowProvider
    commandRunner = Task.detached { CommandRunner(homeDirectory: homeDirectory, searchPath: CommandRunner.loginShellSearchPath()) }
  }

  /// Closes the named call's sheet and ends its command, if it has either.
  func cancel(callID: String) {
    if presentedCallID == callID {
      dismissPresentedSheet?()
    }
    commandStopsByCallID[callID]?.request()
  }

  // MARK: - The folder

  /// The conversation's folder as the page shows it.
  func folderState(conversationID: String) -> [String: String] {
    guard canReachThePersonsFiles, !conversationID.isEmpty else { return ["available": "false"] }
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
    // Checked while the app asks. This is where "always allow" is undone.
    let askItem = folderMenu.addItem(withTitle: "Ask Before Running Commands", action: nil, keyEquivalent: "")
    askItem.state = store.setting(for: conversationID).commandsRunWithoutAsking ? .off : .on
    let pickedItem = MenuChoice.pick(from: folderMenu, in: view)
    if pickedItem === askItem {
      try? store.update(conversationID) { $0.commandsRunWithoutAsking.toggle() }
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
    guard await folderPanel.beginSheetModal(for: window) == .OK, let chosenURL = folderPanel.url else { return }
    if let refusalReason = WorkFolder.reasonNotToWork(in: chosenURL, homeDirectory: homeDirectory) {
      let refusalAlert = NSAlert()
      refusalAlert.messageText = "Choose a folder for this piece of work"
      refusalAlert.informativeText = refusalReason
      await refusalAlert.beginSheetModal(for: window)
      return
    }
    try? store.update(conversationID) { $0.chosenFolderPath = chosenURL.path }
  }

  // MARK: - One tool use

  /// Runs one tool for the model, start to finish, as the payload the page
  /// reads: `done` with text (and a picture when one was read), or why not.
  func perform(toolName: String, arguments: [String: Any], conversationID: String, callID: String) async -> [String: String] {
    guard canReachThePersonsFiles else {
      return ["outcome": "unavailable", "reason": "this version of Astronomical cannot reach files or run commands on this Mac"]
    }
    guard !conversationID.isEmpty else { return ["outcome": "unavailable", "reason": "no conversation is open"] }
    do {
      let workFolder = try store.workFolder(for: conversationID)
      let request = try WorkFolderToolRequest(toolName: toolName, arguments: arguments, workFolder: workFolder, homeDirectory: homeDirectory)
      if case .ask(let question, let subject) = decision(for: request, conversationID: conversationID) {
        guard let window = windowProvider(), window.isVisible else {
          return ["outcome": "unavailable", "reason": "the conversation window is closed"]
        }
        switch await ask(question: question, subject: subject, request: request, conversationID: conversationID, window: window, callID: callID) {
        case .allowedOnce: break
        case .allowedInConversation: rememberAllowance(for: request, conversationID: conversationID)
        case .declined: return ["outcome": "refused"]
        case .stoppedByPage: return ["outcome": "cancelled"]
        }
      }
      return try await carryOut(request, in: workFolder, conversationID: conversationID, callID: callID)
    } catch let toolError as WorkFolderToolError {
      return ["outcome": "failed", "reason": toolError.message]
    } catch {
      return ["outcome": "failed", "reason": error.localizedDescription]
    }
  }

  /// The policy's answer, after the one allowance that is kept on disk: a
  /// conversation where the person chose not to be asked before commands
  /// stays that way after the app is quit, since a project is worked on
  /// over many days.
  private func decision(for request: WorkFolderToolRequest, conversationID: String) -> WorkFolderToolPolicy.Decision {
    if case .runCommand = request, store.setting(for: conversationID).commandsRunWithoutAsking {
      return .goAhead
    }
    return policy.decision(for: request.approvalCall, conversationID: conversationID)
  }

  private func rememberAllowance(for request: WorkFolderToolRequest, conversationID: String) {
    if case .runCommand = request {
      try? store.update(conversationID) { $0.commandsRunWithoutAsking = true }
    } else {
      policy.allowInConversation(request.approvalCall, conversationID: conversationID)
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
      return ["outcome": "done", "text": commandResult.report]
    case .openWebPage(let pageURL):
      return ["outcome": "done", "text": try await Self.readableText(ofPageAt: pageURL)]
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

  private static func readableText(ofPageAt pageURL: URL) async throws -> String {
    var pageRequest = URLRequest(url: pageURL)
    pageRequest.timeoutInterval = webPageTimeoutSeconds
    // No cookies or stored state: a page is read as a stranger would see it.
    let (pageData, response) = try await URLSession(configuration: .ephemeral).data(for: pageRequest)
    let statusCode = (response as? HTTPURLResponse)?.statusCode ?? 0
    guard (200..<300).contains(statusCode) else {
      throw WorkFolderToolError("The page answered with status \(statusCode), so there is nothing to read.")
    }
    let contentType = (response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Type")?.lowercased() ?? ""
    let pageText = String(decoding: pageData.prefix(maximumWebPageBytes), as: UTF8.self)
    if contentType.contains("html") || pageText.range(of: "<html", options: .caseInsensitive) != nil {
      return WebPageText.readableText(fromHTML: pageText)
    }
    guard contentType.hasPrefix("text/") || contentType.contains("json") || contentType.contains("xml") else {
      throw WorkFolderToolError("That address holds \(contentType.isEmpty ? "something that is not text" : contentType), which cannot be read as a page.")
    }
    return WebPageText.cut(pageText)
  }

  // MARK: - Asking

  private enum SheetAnswer {
    case allowedOnce
    case allowedInConversation
    case declined
    case stoppedByPage
  }

  private func ask(
    question: String, subject: String, request: WorkFolderToolRequest, conversationID: String, window: NSWindow, callID: String
  ) async -> SheetAnswer {
    let approvalAlert = NSAlert()
    approvalAlert.messageText = question
    approvalAlert.informativeText = request.consequence
    approvalAlert.accessoryView = Self.subjectView(showing: subject)
    approvalAlert.addButton(withTitle: "Allow")
    approvalAlert.addButton(withTitle: request.rememberedChoiceTitle)
    // Escape answers no, as it does on other Mac sheets.
    approvalAlert.addButton(withTitle: "Don’t Allow").keyEquivalent = "\u{1b}"
    var internetCheckbox: NSButton?
    if case .runCommand = request {
      // Offered where it is needed: a command that installs or downloads
      // something fails without it, and the person is reading the command.
      approvalAlert.showsSuppressionButton = true
      approvalAlert.suppressionButton?.title = "Let commands in this conversation use the internet"
      approvalAlert.suppressionButton?.state = store.setting(for: conversationID).commandsMayUseInternet ? .on : .off
      internetCheckbox = approvalAlert.suppressionButton
    }
    presentedCallID = callID
    dismissPresentedSheet = { [weak window] in window?.endSheet(approvalAlert.window, returnCode: .abort) }
    let chosenButton = await approvalAlert.beginSheetModal(for: window)
    presentedCallID = nil
    dismissPresentedSheet = nil
    guard chosenButton != .abort else { return .stoppedByPage }
    guard chosenButton == .alertFirstButtonReturn || chosenButton == .alertSecondButtonReturn else { return .declined }
    if let internetCheckbox {
      try? store.update(conversationID) { $0.commandsMayUseInternet = internetCheckbox.state == .on }
    }
    return chosenButton == .alertFirstButtonReturn ? .allowedOnce : .allowedInConversation
  }

  /// The exact command, path or address, in a fixed-width face the person
  /// can read every character of.
  private static func subjectView(showing subject: String) -> NSView {
    let scrollView = NSScrollView(frame: NSRect(x: 0, y: 0, width: 440, height: 64))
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
    return scrollView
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
