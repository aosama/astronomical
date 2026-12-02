import Foundation

/// Why a connection could not be undone.
public enum CodingToolUndoError: Error, Equatable, Sendable {
  /// This app has not connected the tool, so there is nothing to put back.
  case nothingToUndo
}

/// Reads and writes coding tools' settings files, keeping a copy of each
/// file as it was before the app changed it so the change can be undone.
///
/// The copies live in the app's own folder, not beside the settings, so a
/// tool that reads every file in its settings folder never meets one of
/// ours. One copy a tool is kept: undo puts back what was there before the
/// most recent connection.
public struct CodingToolConnectionStore: @unchecked Sendable {
  private let homeDirectory: URL
  private let backupsDirectory: URL
  /// A file the app created holds nothing of the person's, but they may have
  /// added to it since, so undo moves it to the Trash where it can still be
  /// found. Tests remove it instead, to leave the Trash alone.
  private let movesCreatedFilesToTrash: Bool
  private let fileManager: FileManager

  public init(homeDirectory: URL, backupsDirectory: URL, movesCreatedFilesToTrash: Bool = true, fileManager: FileManager = .default) {
    self.homeDirectory = homeDirectory
    self.backupsDirectory = backupsDirectory
    self.movesCreatedFilesToTrash = movesCreatedFilesToTrash
    self.fileManager = fileManager
  }

  /// The tool's settings as they are now, or nil when it has no file yet.
  public func currentSettingsText(for tool: CodingTool) throws -> String? {
    let settingsFile = settingsFileURL(for: tool)
    guard fileManager.fileExists(atPath: settingsFile.path) else { return nil }
    return try String(contentsOf: settingsFile, encoding: .utf8)
  }

  public func hasConnection(for tool: CodingTool) -> Bool {
    fileManager.fileExists(atPath: recordURL(for: tool).path)
  }

  /// Keeps a copy of the settings as they are, then writes the plan's text.
  public func apply(_ plan: CodingToolConnectionPlan) throws {
    let settingsFile = settingsFileURL(for: plan.tool)
    let toolBackupDirectory = backupsDirectory.appendingPathComponent(plan.tool.rawValue, isDirectory: true)
    try fileManager.createDirectory(at: toolBackupDirectory, withIntermediateDirectories: true)
    let originalCopy = originalCopyURL(for: plan.tool)
    try? fileManager.removeItem(at: originalCopy)
    let hadSettingsFile = fileManager.fileExists(atPath: settingsFile.path)
    var originalPermissions: Any?
    if hadSettingsFile {
      try fileManager.copyItem(at: settingsFile, to: originalCopy)
      originalPermissions = try fileManager.attributesOfItem(atPath: settingsFile.path)[.posixPermissions]
    }
    try JSONSerialization.data(withJSONObject: ["hadSettingsFile": hadSettingsFile]).write(to: recordURL(for: plan.tool), options: .atomic)
    try fileManager.createDirectory(at: settingsFile.deletingLastPathComponent(), withIntermediateDirectories: true)
    try plan.settingsTextAfterConnecting.write(to: settingsFile, atomically: true, encoding: .utf8)
    // An atomic write makes a new file with default permissions. A settings
    // file that holds keys is often readable by its owner only, and must
    // stay that way.
    if let originalPermissions {
      try fileManager.setAttributes([.posixPermissions: originalPermissions], ofItemAtPath: settingsFile.path)
    }
  }

  /// Puts the settings back as they were before the last connection.
  public func undo(for tool: CodingTool) throws {
    guard let recordData = try? Data(contentsOf: recordURL(for: tool)),
      let record = try JSONSerialization.jsonObject(with: recordData) as? [String: Bool],
      let hadSettingsFile = record["hadSettingsFile"]
    else { throw CodingToolUndoError.nothingToUndo }
    let settingsFile = settingsFileURL(for: tool)
    if hadSettingsFile {
      // The file may have been deleted since; then there is nothing to
      // replace and the copy simply goes back where it was.
      if fileManager.fileExists(atPath: settingsFile.path) {
        _ = try fileManager.replaceItemAt(settingsFile, withItemAt: originalCopyURL(for: tool))
      } else {
        try fileManager.createDirectory(at: settingsFile.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fileManager.copyItem(at: originalCopyURL(for: tool), to: settingsFile)
      }
    } else if fileManager.fileExists(atPath: settingsFile.path) {
      if movesCreatedFilesToTrash {
        try fileManager.trashItem(at: settingsFile, resultingItemURL: nil)
      } else {
        try fileManager.removeItem(at: settingsFile)
      }
    }
    try fileManager.removeItem(at: backupsDirectory.appendingPathComponent(tool.rawValue, isDirectory: true))
  }

  /// People who keep their settings in a dotfiles folder link to them from
  /// here. Writing through the link changes the real file and leaves the
  /// link in place; writing to the link itself would replace it.
  private func settingsFileURL(for tool: CodingTool) -> URL {
    homeDirectory.appendingPathComponent(settingsFilePath(for: tool)).resolvingSymlinksInPath()
  }

  /// The settings file this tool has, or the one to create when it has none.
  private func settingsFilePath(for tool: CodingTool) -> String {
    let existingPath = tool.settingsFilePaths.first { fileManager.fileExists(atPath: homeDirectory.appendingPathComponent($0).path) }
    return existingPath ?? tool.settingsFilePaths[0]
  }

  /// The file as the person would write it, for sheets and replies.
  public func displayedSettingsFilePath(for tool: CodingTool) -> String { "~/\(settingsFilePath(for: tool))" }

  private func originalCopyURL(for tool: CodingTool) -> URL {
    backupsDirectory.appendingPathComponent(tool.rawValue, isDirectory: true).appendingPathComponent("original")
  }

  private func recordURL(for tool: CodingTool) -> URL {
    backupsDirectory.appendingPathComponent(tool.rawValue, isDirectory: true).appendingPathComponent("record.json")
  }
}
