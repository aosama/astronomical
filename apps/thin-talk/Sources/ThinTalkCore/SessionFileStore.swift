import Foundation

/// One entry in the session list the sidebar renders.
public struct SessionFileSummary: Equatable, Sendable {
  public let id: String
  public let title: String
  public let updatedAt: String
  /// The chat's main skill as the page recorded it on save ("pictures",
  /// "look", …), or nil for files saved before skills were recorded. The page
  /// owns the vocabulary; the store only passes it through.
  public let skill: String?
  public let pinned: Bool
  public let archived: Bool

  public init(
    id: String,
    title: String,
    updatedAt: String,
    skill: String? = nil,
    pinned: Bool = false,
    archived: Bool = false
  ) {
    self.id = id
    self.title = title
    self.updatedAt = updatedAt
    self.skill = skill
    self.pinned = pinned
    self.archived = archived
  }
}

/// Errors the session file store reports across the bridge.
public enum SessionFileStoreError: Error, Equatable, Sendable {
  /// The page asked for an id the store refuses to address on disk.
  case invalidIdentifier(String)
  /// The stored file is not the JSON object the bridge contract defines.
  case unreadableDocument(String)
}

/// Durable storage for Thin Talk sessions and preferences.
///
/// The page never touches the filesystem (the web view uses a non-persistent
/// data store), so every durable read and write crosses the session bridge into
/// this store. Documents are stored exactly as the page serialized them: the
/// store moves bytes and never interprets the conversation schema, which keeps
/// one schema owner (the web client) instead of two.
///
/// Writes are atomic (temporary file plus rename) so a crash mid-save leaves the
/// previous document intact rather than a truncated one.
public final class SessionFileStore: @unchecked Sendable {
  /// Characters an identifier may contain. Session ids are UUIDs the page
  /// generates, but they arrive over a bridge from a web context, so they are
  /// treated as untrusted input: the allowlist keeps a crafted id from escaping
  /// the sessions directory.
  private static let allowedIdentifierCharacters = Set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")

  private let rootDirectory: URL
  private let fileManager: FileManager
  private let queue = DispatchQueue(label: "astronomical.thintalk.sessionfilestore", qos: .userInitiated)

  /// - Parameters:
  ///   - directory: The channel's thin-talk state directory. Sessions live in
  ///     `sessions/` beneath it and preferences in `preferences.json`.
  ///   - fileManager: Injected for tests.
  public init(directory: URL, fileManager: FileManager = .default) {
    self.rootDirectory = directory
    self.fileManager = fileManager
  }

  public var sessionsDirectory: URL { rootDirectory.appendingPathComponent("sessions", isDirectory: true) }
  public var preferencesFileURL: URL { rootDirectory.appendingPathComponent("preferences.json") }
  /// Astro's profile (the optional name, whether the get-started journey is done, whether Astro is shown) lives
  /// apart from the chat preferences: the page saves each from a different
  /// component, and one shared file would let either save overwrite the other.
  public var astroProfileFileURL: URL { rootDirectory.appendingPathComponent("astro-profile.json") }
  /// Where the image tool's generated images are kept, beside the sessions
  /// that show them.
  public var generatedImagesDirectory: URL { rootDirectory.appendingPathComponent("generated-images", isDirectory: true) }
  /// Where each conversation's work folder choice is kept, and the folders
  /// of conversations that were never given one.
  public var workFoldersDirectory: URL { rootDirectory }
  /// Where the copy of a coding tool's settings is kept before the app
  /// changes them, so connecting a tool can be undone.
  public var codingToolBackupsDirectory: URL { rootDirectory.appendingPathComponent("coding-tool-backups", isDirectory: true) }

  // MARK: - Sessions

  /// Lists every stored session, newest first. A file whose header cannot be
  /// read is skipped rather than failing the whole list, so one corrupt file
  /// cannot hide the others.
  public func list() throws -> [SessionFileSummary] {
    try queue.sync { try listSynced() }
  }

  /// The raw document bytes for one session, or nil when no file exists under
  /// that id. The bytes are passed to the page unmodified; the page owns the
  /// document schema and validates it.
  public func load(id: String) throws -> Data? {
    try queue.sync {
      guard Self.isValidIdentifier(id) else { throw SessionFileStoreError.invalidIdentifier(id) }
      let fileURL = sessionFileURL(id: id)
      guard fileManager.fileExists(atPath: fileURL.path) else { return nil }
      return try Data(contentsOf: fileURL)
    }
  }

  /// Stores one session document atomically.
  public func save(id: String, documentData: Data) throws {
    try queue.sync {
      guard Self.isValidIdentifier(id) else { throw SessionFileStoreError.invalidIdentifier(id) }
      try createDirectoriesIfNeeded()
      let fileURL = sessionFileURL(id: id)
      try documentData.write(to: fileURL, options: [.atomic])
    }
  }

  public func delete(id: String) throws {
    try queue.sync {
      guard Self.isValidIdentifier(id) else { throw SessionFileStoreError.invalidIdentifier(id) }
      let fileURL = sessionFileURL(id: id)
      guard fileManager.fileExists(atPath: fileURL.path) else { return }
      try fileManager.removeItem(at: fileURL)
    }
  }

  /// Rewrites only the title of one stored session, leaving the rest of the
  /// document bytes untouched.
  public func rename(id: String, title: String) throws {
    try queue.sync {
      guard Self.isValidIdentifier(id) else { throw SessionFileStoreError.invalidIdentifier(id) }
      let fileURL = sessionFileURL(id: id)
      let rawDocument = try JSONSerialization.jsonObject(with: Data(contentsOf: fileURL))
      guard var document = rawDocument as? [String: Any] else {
        throw SessionFileStoreError.unreadableDocument(id)
      }
      document["title"] = title
      let renamedData = try JSONSerialization.data(withJSONObject: document)
      try renamedData.write(to: fileURL, options: [.atomic])
    }
  }

  // MARK: - Preferences

  public func loadPreferences() throws -> Data? {
    try queue.sync {
      guard fileManager.fileExists(atPath: preferencesFileURL.path) else { return nil }
      return try Data(contentsOf: preferencesFileURL)
    }
  }

  public func savePreferences(_ preferencesData: Data) throws {
    try queue.sync {
      try createDirectoriesIfNeeded()
      try preferencesData.write(to: preferencesFileURL, options: [.atomic])
    }
  }

  // MARK: - Astro profile

  public func loadAstroProfile() throws -> Data? {
    try queue.sync {
      guard fileManager.fileExists(atPath: astroProfileFileURL.path) else { return nil }
      return try Data(contentsOf: astroProfileFileURL)
    }
  }

  public func saveAstroProfile(_ astroProfileData: Data) throws {
    try queue.sync {
      try createDirectoriesIfNeeded()
      try astroProfileData.write(to: astroProfileFileURL, options: [.atomic])
    }
  }

  // MARK: - Internals

  private func listSynced() throws -> [SessionFileSummary] {
    try createDirectoriesIfNeeded()
    let contents = try fileManager.contentsOfDirectory(at: sessionsDirectory, includingPropertiesForKeys: [.contentModificationDateKey])
    let sessionFiles = contents.filter { $0.pathExtension == "json" }
    let summaries = sessionFiles.compactMap { fileURL -> SessionFileSummary? in
      guard let header = try? readHeader(of: fileURL) else { return nil }
      return header
    }
    return summaries.sorted { $0.updatedAt > $1.updatedAt }
  }

  /// Reads the fields the sidebar needs without loading the transcript.
  private func readHeader(of fileURL: URL) throws -> SessionFileSummary? {
    let rawDocument = try JSONSerialization.jsonObject(with: Data(contentsOf: fileURL))
    guard let document = rawDocument as? [String: Any] else {
      throw SessionFileStoreError.unreadableDocument(fileURL.lastPathComponent)
    }
    guard let id = document["id"] as? String, !id.isEmpty else { return nil }
    let title: String
    if let storedTitle = document["title"] as? String {
      title = storedTitle
    } else {
      title = ""
    }
    let updatedAt: String
    if let storedUpdatedAt = document["updatedAt"] as? String {
      updatedAt = storedUpdatedAt
    } else {
      updatedAt = ""
    }
    let archived = (document["archived"] as? Bool) ?? false
    // Archiving takes precedence over pinning so one chat never lands in both groups.
    let pinned = archived ? false : ((document["pinned"] as? Bool) ?? false)
    return SessionFileSummary(
      id: id,
      title: title,
      updatedAt: updatedAt,
      skill: document["skill"] as? String,
      pinned: pinned,
      archived: archived)
  }

  private func sessionFileURL(id: String) -> URL {
    sessionsDirectory.appendingPathComponent("\(id).json")
  }

  private func createDirectoriesIfNeeded() throws {
    if !fileManager.fileExists(atPath: sessionsDirectory.path) {
      try fileManager.createDirectory(at: sessionsDirectory, withIntermediateDirectories: true)
    }
  }

  static func isValidIdentifier(_ id: String) -> Bool {
    !id.isEmpty && id.count <= 64 && id.allSatisfy { Self.allowedIdentifierCharacters.contains($0) }
  }
}
