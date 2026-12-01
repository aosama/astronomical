import Foundation

/// Which folder each conversation works in, and whether its commands may
/// use the internet.
///
/// A conversation that was never given a folder works in one of its own
/// inside the app's folder, so asking a plain question never puts anything
/// in the person's Documents. Choices are kept in one small file beside the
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

    public init(chosenFolderPath: String? = nil, commandsMayUseInternet: Bool = false, actsWithoutAsking: Bool = false) {
      self.chosenFolderPath = chosenFolderPath
      self.commandsMayUseInternet = commandsMayUseInternet
      self.actsWithoutAsking = actsWithoutAsking
    }

    /// Read field by field so a file written before a field existed still
    /// loads, with that field at its default.
    public init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      chosenFolderPath = try fields.decodeIfPresent(String.self, forKey: .chosenFolderPath)
      commandsMayUseInternet = try fields.decodeIfPresent(Bool.self, forKey: .commandsMayUseInternet) ?? false
      actsWithoutAsking = try fields.decodeIfPresent(Bool.self, forKey: .actsWithoutAsking) ?? false
    }
  }

  private let settingsFileURL: URL
  private let ownFoldersDirectory: URL
  private let fileManager: FileManager
  private let lock = NSLock()

  public init(directory: URL, fileManager: FileManager = .default) {
    settingsFileURL = directory.appendingPathComponent("work-folders.json")
    ownFoldersDirectory = directory.appendingPathComponent("work", isDirectory: true)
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

  /// The folder the conversation works in, created if it is its own and
  /// not there yet. A chosen folder that has since been moved or deleted is
  /// not recreated: the caller is told it is missing.
  public func workFolder(for conversationID: String) throws -> WorkFolder {
    if let chosenFolderPath = setting(for: conversationID).chosenFolderPath {
      var isDirectory: ObjCBool = false
      guard fileManager.fileExists(atPath: chosenFolderPath, isDirectory: &isDirectory), isDirectory.boolValue else {
        throw WorkFolderToolError(
          "The work folder (\(chosenFolderPath)) is no longer there. Tell the person to choose the folder again with the folder button beside the message box.")
      }
      return WorkFolder(rootURL: URL(fileURLWithPath: chosenFolderPath, isDirectory: true))
    }
    let ownFolder = ownFoldersDirectory.appendingPathComponent(Self.folderName(for: conversationID), isDirectory: true)
    try fileManager.createDirectory(at: ownFolder, withIntermediateDirectories: true)
    return WorkFolder(rootURL: ownFolder)
  }

  /// A conversation id is the page's, so only its plain characters are used
  /// in a folder name; nothing it holds can step out of the folder.
  static func folderName(for conversationID: String) -> String {
    let plainCharacters = conversationID.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) || $0 == "-" }
    let plainName = String(String.UnicodeScalarView(plainCharacters))
    return plainName.isEmpty ? "conversation" : String(plainName.prefix(64))
  }

  private func storedSettings() -> [String: Setting] {
    guard let settingsData = try? Data(contentsOf: settingsFileURL) else { return [:] }
    return (try? JSONDecoder().decode([String: Setting].self, from: settingsData)) ?? [:]
  }
}
