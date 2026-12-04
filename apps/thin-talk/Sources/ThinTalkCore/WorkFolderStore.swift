import Foundation

/// Which folder each conversation works in, whether its commands may use
/// the internet, and which files the person handed over to it.
///
/// A conversation that was never given a folder gets one in
/// Documents/Astronomical the first time a tool needs it, so a plain
/// question puts nothing there, and what Astro makes can be found. Choices are kept in one small file beside the
/// conversations.
public final class WorkFolderStore: @unchecked Sendable {
  /// What is kept for one conversation.
  public struct Setting: Equatable, Sendable, Codable {
    /// The folder the person chose, or nil for the conversation's own.
    public var chosenFolderPath: String?
    public var commandsMayUseInternet: Bool
    /// True once the person chose "Stop Asking" for this conversation:
    /// commands, files outside the work folder and web pages then go ahead
    /// without a sheet. Places that hold secrets and files that run by
    /// themselves are still asked about.
    public var actsWithoutAsking: Bool
    /// Files the person picked in the open panel for this conversation,
    /// oldest first, each as its path with links resolved. The pick is the
    /// person's permission for Astro to read that one file where it is;
    /// changing it still asks as any file outside the work folder does.
    public var handedOverFilePaths: [String]

    public init(
      chosenFolderPath: String? = nil, commandsMayUseInternet: Bool = false, actsWithoutAsking: Bool = false,
      handedOverFilePaths: [String] = []
    ) {
      self.chosenFolderPath = chosenFolderPath
      self.commandsMayUseInternet = commandsMayUseInternet
      self.actsWithoutAsking = actsWithoutAsking
      self.handedOverFilePaths = handedOverFilePaths
    }

    /// Read field by field so a file written before a field existed still
    /// loads, with that field at its default.
    public init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      chosenFolderPath = try fields.decodeIfPresent(String.self, forKey: .chosenFolderPath)
      commandsMayUseInternet = try fields.decodeIfPresent(Bool.self, forKey: .commandsMayUseInternet) ?? false
      actsWithoutAsking = try fields.decodeIfPresent(Bool.self, forKey: .actsWithoutAsking) ?? false
      handedOverFilePaths = try fields.decodeIfPresent([String].self, forKey: .handedOverFilePaths) ?? []
    }
  }

  /// How many picked files a conversation remembers. A long conversation
  /// keeps the files it is working on without the settings file growing
  /// without end; the oldest pick is forgotten first, and picking it again
  /// brings it back.
  public static let maximumHandedOverFiles = 50

  private let settingsFileURL: URL
  /// Where a conversation that was never given a folder gets one: a place
  /// the person can find in the Finder and open again later.
  private let newFoldersDirectory: URL
  private let fileManager: FileManager
  private let lock = NSLock()

  public init(
    directory: URL,
    newFoldersDirectory: URL = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Documents/Astronomical", isDirectory: true),
    fileManager: FileManager = .default
  ) {
    settingsFileURL = directory.appendingPathComponent("work-folders.json")
    self.newFoldersDirectory = newFoldersDirectory
    self.fileManager = fileManager
  }

  public func setting(for conversationID: String) -> Setting {
    lock.lock()
    defer { lock.unlock() }
    return storedSettings()[conversationID] ?? Setting()
  }

  public func update(_ conversationID: String, with change: (inout Setting) -> Void) throws {
    lock.lock()
    defer { lock.unlock() }
    var settingsByConversation = storedSettings()
    var setting = settingsByConversation[conversationID] ?? Setting()
    change(&setting)
    settingsByConversation[conversationID] = setting
    try fileManager.createDirectory(at: settingsFileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    try JSONEncoder().encode(settingsByConversation).write(to: settingsFileURL, options: .atomic)
  }

  /// Remembers a file the person picked for this conversation. Picking a
  /// file already handed over makes it the newest, so the cap forgets the
  /// files picked longest ago.
  public func handOver(resolvedFilePath: String, to conversationID: String) throws {
    try update(conversationID) { setting in
      setting.handedOverFilePaths.removeAll { $0 == resolvedFilePath }
      setting.handedOverFilePaths.append(resolvedFilePath)
      let excessCount = setting.handedOverFilePaths.count - Self.maximumHandedOverFiles
      if excessCount > 0 {
        setting.handedOverFilePaths.removeFirst(excessCount)
      }
    }
  }

  /// The folder the conversation works in. A conversation never given a
  /// folder gets one the first time a tool needs it, named by when that
  /// was, and it becomes the conversation's folder from then on, so its
  /// name shows on the folder button and the person can find it in the
  /// Finder. A chosen folder that has since been moved or deleted is not
  /// recreated: the caller is told it is missing.
  public func workFolder(for conversationID: String, now: Date = Date()) throws -> WorkFolder {
    if let chosenFolderPath = setting(for: conversationID).chosenFolderPath {
      var isDirectory: ObjCBool = false
      guard fileManager.fileExists(atPath: chosenFolderPath, isDirectory: &isDirectory), isDirectory.boolValue else {
        throw WorkFolderToolError(
          "The work folder (\(chosenFolderPath)) is no longer there. Tell the person to choose the folder again with the folder button beside the message box.")
      }
      return WorkFolder(rootURL: URL(fileURLWithPath: chosenFolderPath, isDirectory: true))
    }
    let newFolder = try makeNewFolder(named: Self.newFolderName(at: now))
    try update(conversationID) { $0.chosenFolderPath = newFolder.path }
    return WorkFolder(rootURL: newFolder)
  }

  /// A new folder that does not take over an existing one: a second
  /// conversation started in the same minute gets "… 2".
  private func makeNewFolder(named baseName: String) throws -> URL {
    try fileManager.createDirectory(at: newFoldersDirectory, withIntermediateDirectories: true)
    var candidateName = baseName
    var attempt = 1
    while fileManager.fileExists(atPath: newFoldersDirectory.appendingPathComponent(candidateName).path) {
      attempt += 1
      candidateName = "\(baseName) \(attempt)"
    }
    let newFolder = newFoldersDirectory.appendingPathComponent(candidateName, isDirectory: true)
    try fileManager.createDirectory(at: newFolder, withIntermediateDirectories: false)
    return newFolder
  }

  /// Named by date and time so the folders sort in the order the work was
  /// done and a person can tell them apart at a glance. Dots, not colons,
  /// between hours and minutes: the Finder shows a colon as a slash.
  public static func newFolderName(at moment: Date) -> String {
    let nameFormatter = DateFormatter()
    nameFormatter.locale = Locale(identifier: "en_US_POSIX")
    nameFormatter.dateFormat = "yyyy-MM-dd HH.mm"
    return "Astro \(nameFormatter.string(from: moment))"
  }

  /// The saved choices. A file that is there but cannot be read (cut short
  /// by a crash, or edited by hand) is moved aside, not treated as empty:
  /// treating it as empty and then saving one choice wiped every other
  /// conversation's folder. Set aside, it can still be repaired by hand.
  private func storedSettings() -> [String: Setting] {
    guard let settingsData = try? Data(contentsOf: settingsFileURL) else { return [:] }
    if let settingsByConversation = try? JSONDecoder().decode([String: Setting].self, from: settingsData) {
      return settingsByConversation
    }
    let setAsideURL = settingsFileURL.deletingPathExtension()
      .appendingPathExtension("unreadable-\(Int(Date().timeIntervalSince1970)).json")
    try? fileManager.moveItem(at: settingsFileURL, to: setAsideURL)
    return [:]
  }
}
