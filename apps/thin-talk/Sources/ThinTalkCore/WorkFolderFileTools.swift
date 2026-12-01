import Foundation

/// Why a file tool could not do what it was asked, in words the model can
/// act on.
public struct WorkFolderToolError: Error, Equatable, Sendable, LocalizedError {
  public let message: String

  public init(_ message: String) {
    self.message = message
  }

  public var errorDescription: String? { message }
}

/// What reading a file gave back.
public enum WorkFolderReadResult: Equatable, Sendable {
  case text(String)
  case image(base64: String, mimeType: String)
}

/// The file tools: read, write, edit, list and search. They take a place
/// already settled by `WorkFolder` and approved by the policy, and do only
/// the work, so each can be tested on a temporary folder.
public struct WorkFolderFileTools: @unchecked Sendable {
  /// The most text one call returns. A model's context is small and shared
  /// with the conversation, so a long file is read in parts.
  public static let maximumReturnedLines = 2000
  public static let maximumReturnedBytes = 15 * 1024
  public static let maximumListedEntries = 500
  public static let maximumMatches = 100
  /// A match line longer than this is cut; minified files otherwise fill
  /// the whole answer with one line.
  private static let maximumMatchLineCharacters = 300
  /// Larger files are skipped by search: they are data, not something a
  /// person wrote.
  private static let maximumSearchedFileBytes = 1024 * 1024
  private static let foldersNeverSearched: Set<String> = [".git", "node_modules", ".venv", "__pycache__", ".build", "target"]
  private static let imageMimeTypesByExtension = ["png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"]

  private let fileManager: FileManager
  /// Turns a document that is not plain text (PDF, Word) into its text, or
  /// nil when it cannot. Supplied by the window layer, which may use AppKit.
  private let documentText: @Sendable (URL) -> String?

  public init(fileManager: FileManager = .default, documentText: @escaping @Sendable (URL) -> String? = { _ in nil }) {
    self.fileManager = fileManager
    self.documentText = documentText
  }

  // MARK: - read

  public func read(_ location: WorkFolder.Location, startingAtLine requestedOffset: Int?, lineLimit requestedLimit: Int?) throws -> WorkFolderReadResult {
    var isDirectory: ObjCBool = false
    guard fileManager.fileExists(atPath: location.fileURL.path, isDirectory: &isDirectory) else {
      throw WorkFolderToolError("There is no file at \(location.displayedPath).")
    }
    guard !isDirectory.boolValue else {
      throw WorkFolderToolError("\(location.displayedPath) is a folder. Use ls to list it.")
    }
    if let imageMimeType = Self.imageMimeTypesByExtension[location.fileURL.pathExtension.lowercased()] {
      return .image(base64: try Data(contentsOf: location.fileURL).base64EncodedString(), mimeType: imageMimeType)
    }
    let fileText: String
    if let plainText = try? String(contentsOf: location.fileURL, encoding: .utf8) {
      fileText = plainText
    } else if let extractedText = documentText(location.fileURL) {
      fileText = extractedText
    } else {
      throw WorkFolderToolError("\(location.displayedPath) is not text, a picture, a PDF or a Word document, so it cannot be read.")
    }
    return .text(Self.requestedPart(of: fileText, startingAtLine: requestedOffset, lineLimit: requestedLimit))
  }

  /// The lines asked for, cut to the limits, with a closing note saying how
  /// to read on whenever something was left out.
  static func requestedPart(of fileText: String, startingAtLine requestedOffset: Int?, lineLimit requestedLimit: Int?) -> String {
    let allLines = fileText.split(separator: "\n", omittingEmptySubsequences: false)
    let firstLineIndex = max((requestedOffset ?? 1) - 1, 0)
    guard firstLineIndex < allLines.count else {
      return "The file has \(allLines.count) lines; line \(firstLineIndex + 1) is past its end."
    }
    let lineCeiling = min(requestedLimit ?? maximumReturnedLines, maximumReturnedLines)
    var returnedLines: [Substring] = []
    var returnedByteCount = 0
    for line in allLines[firstLineIndex...] {
      let lineByteCount = line.utf8.count + 1
      if returnedLines.count >= lineCeiling || (returnedByteCount + lineByteCount > maximumReturnedBytes && !returnedLines.isEmpty) {
        break
      }
      returnedLines.append(line)
      returnedByteCount += lineByteCount
    }
    var returnedText = returnedLines.joined(separator: "\n")
    if returnedText.utf8.count > maximumReturnedBytes {
      returnedText = String(decoding: Array(returnedText.utf8.prefix(maximumReturnedBytes)), as: UTF8.self)
    }
    let lastLineNumber = firstLineIndex + returnedLines.count
    if lastLineNumber < allLines.count {
      returnedText += "\n\n[Showing lines \(firstLineIndex + 1)-\(lastLineNumber) of \(allLines.count). Use offset=\(lastLineNumber + 1) to continue.]"
    }
    return returnedText
  }

  // MARK: - write and edit

  public func write(_ content: String, to location: WorkFolder.Location) throws -> String {
    try fileManager.createDirectory(at: location.fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    try content.write(to: location.fileURL, atomically: true, encoding: .utf8)
    return "Successfully wrote \(content.utf8.count) bytes to \(location.displayedPath)"
  }

  /// One exact replacement.
  public struct Replacement: Equatable, Sendable {
    public let oldText: String
    public let newText: String

    public init(oldText: String, newText: String) {
      self.oldText = oldText
      self.newText = newText
    }
  }

  /// Applies every replacement or none. Each is matched against the file as
  /// it was, not as earlier replacements left it, so their order does not
  /// matter and a model cannot make one depend on another by accident.
  public func edit(_ location: WorkFolder.Location, replacements: [Replacement]) throws -> String {
    guard !replacements.isEmpty else { throw WorkFolderToolError("No edits were given.") }
    guard let originalText = try? String(contentsOf: location.fileURL, encoding: .utf8) else {
      throw WorkFolderToolError("\(location.displayedPath) could not be read as text, so it cannot be edited. Use write to create it.")
    }
    var matchedRanges: [(range: Range<String.Index>, newText: String)] = []
    for (replacementIndex, replacement) in replacements.enumerated() {
      guard !replacement.oldText.isEmpty else { throw WorkFolderToolError("edits[\(replacementIndex)].oldText is empty.") }
      let occurrences = originalText.ranges(of: replacement.oldText)
      guard occurrences.count == 1, let onlyRange = occurrences.first else {
        let problem = occurrences.isEmpty ? "was not found in" : "appears \(occurrences.count) times in"
        throw WorkFolderToolError(
          "edits[\(replacementIndex)].oldText \(problem) \(location.displayedPath). It must match exactly once: copy it exactly from the file, with enough surrounding text to be unique. Nothing was changed.")
      }
      matchedRanges.append((onlyRange, replacement.newText))
    }
    matchedRanges.sort { $0.range.lowerBound < $1.range.lowerBound }
    for (earlier, later) in zip(matchedRanges, matchedRanges.dropFirst()) where earlier.range.upperBound > later.range.lowerBound {
      throw WorkFolderToolError("Two edits overlap. Merge them into one edit. Nothing was changed.")
    }
    var editedText = originalText
    for matchedRange in matchedRanges.reversed() {
      editedText.replaceSubrange(matchedRange.range, with: matchedRange.newText)
    }
    try editedText.write(to: location.fileURL, atomically: true, encoding: .utf8)
    return "Successfully replaced \(replacements.count) block(s) in \(location.displayedPath)."
  }

  // MARK: - ls

  public func list(_ location: WorkFolder.Location, entryLimit requestedLimit: Int?) throws -> String {
    guard let entryNames = try? fileManager.contentsOfDirectory(atPath: location.fileURL.path) else {
      throw WorkFolderToolError("\(location.displayedPath) is not a folder that can be listed.")
    }
    let entryCeiling = min(requestedLimit ?? Self.maximumListedEntries, Self.maximumListedEntries)
    var listedEntries: [String] = []
    for entryName in entryNames.sorted().prefix(entryCeiling) {
      var isDirectory: ObjCBool = false
      fileManager.fileExists(atPath: location.fileURL.appendingPathComponent(entryName).path, isDirectory: &isDirectory)
      listedEntries.append(isDirectory.boolValue ? "\(entryName)/" : entryName)
    }
    if listedEntries.isEmpty { return "(empty folder)" }
    let leftOutCount = entryNames.count - listedEntries.count
    return listedEntries.joined(separator: "\n") + (leftOutCount > 0 ? "\n\n[\(leftOutCount) more entries not shown.]" : "")
  }

  // MARK: - grep

  /// What to search for and how.
  public struct Search: Equatable, Sendable {
    public var pattern: String
    public var fileNameGlob: String?
    public var ignoresCase = false
    public var isLiteral = false
    public var matchLimit: Int?

    public init(pattern: String) {
      self.pattern = pattern
    }
  }

  public func search(_ location: WorkFolder.Location, for search: Search) throws -> String {
    let patternText = search.isLiteral ? NSRegularExpression.escapedPattern(for: search.pattern) : search.pattern
    guard let pattern = try? NSRegularExpression(pattern: patternText, options: search.ignoresCase ? [.caseInsensitive] : []) else {
      throw WorkFolderToolError("\"\(search.pattern)\" is not a valid search pattern. Set literal to true to search for it as plain text.")
    }
    let matchCeiling = min(search.matchLimit ?? Self.maximumMatches, Self.maximumMatches)
    var matchLines: [String] = []
    for searchedFile in searchedFiles(under: location.fileURL, fileNameGlob: search.fileNameGlob) {
      guard let fileText = try? String(contentsOf: searchedFile.fileURL, encoding: .utf8) else { continue }
      for (lineIndex, line) in fileText.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
        let lineText = String(line)
        guard pattern.firstMatch(in: lineText, range: NSRange(lineText.startIndex..., in: lineText)) != nil else { continue }
        matchLines.append("\(searchedFile.relativePath):\(lineIndex + 1): \(lineText.prefix(Self.maximumMatchLineCharacters))")
        if matchLines.count >= matchCeiling {
          return matchLines.joined(separator: "\n") + "\n\n[Stopped at \(matchCeiling) matches. Narrow the pattern or the path to see others.]"
        }
      }
    }
    return matchLines.isEmpty ? "No matches found." : matchLines.joined(separator: "\n")
  }

  private struct SearchedFile {
    let fileURL: URL
    let relativePath: String
  }

  /// The text-sized files under a folder, or the one file when the place is
  /// a file, in a stable order.
  private func searchedFiles(under searchRootURL: URL, fileNameGlob: String?) -> [SearchedFile] {
    var isDirectory: ObjCBool = false
    guard fileManager.fileExists(atPath: searchRootURL.path, isDirectory: &isDirectory) else { return [] }
    guard isDirectory.boolValue else { return [SearchedFile(fileURL: searchRootURL, relativePath: searchRootURL.lastPathComponent)] }
    // Walked by relative path: the system reports the same folder under
    // more than one absolute spelling (/var and /private/var), so cutting a
    // prefix off an absolute path cannot be trusted to give the relative one.
    guard let enumerator = fileManager.enumerator(atPath: searchRootURL.path) else { return [] }
    var foundFiles: [SearchedFile] = []
    while let relativePath = enumerator.nextObject() as? String {
      if Self.foldersNeverSearched.contains((relativePath as NSString).lastPathComponent) {
        enumerator.skipDescendants()
        continue
      }
      let fileAttributes = enumerator.fileAttributes
      let isRegularFile = fileAttributes?[.type] as? FileAttributeType == .typeRegular
      let fileByteCount = (fileAttributes?[.size] as? NSNumber)?.intValue ?? 0
      guard isRegularFile, fileByteCount <= Self.maximumSearchedFileBytes else { continue }
      if let fileNameGlob, !Self.matches(glob: fileNameGlob, relativePath: relativePath) { continue }
      foundFiles.append(SearchedFile(fileURL: searchRootURL.appendingPathComponent(relativePath), relativePath: relativePath))
    }
    return foundFiles.sorted { $0.relativePath < $1.relativePath }
  }

  /// A glob without a slash matches file names at any depth; one with a
  /// slash matches the path from the searched folder.
  static func matches(glob: String, relativePath: String) -> Bool {
    let matchedText = glob.contains("/") ? relativePath : (relativePath as NSString).lastPathComponent
    return fnmatch(glob.replacingOccurrences(of: "**/", with: "*"), matchedText, 0) == 0
  }
}
