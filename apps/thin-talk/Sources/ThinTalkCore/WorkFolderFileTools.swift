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
  /// The most text one call returns. Large enough (60 KB) that a full book or
  /// long report finishes in a handful of read calls instead of exhausting the
  /// turn's tool-round limit, while still fitting comfortably in context.
  public static let maximumReturnedLines = 4000
  public static let maximumReturnedBytes = 60 * 1024
  public static let maximumListedEntries = 500
  public static let maximumMatches = 100
  /// A match line longer than this is cut; minified files otherwise fill
  /// the whole answer with one line.
  private static let maximumMatchLineCharacters = 300
  /// Larger files are skipped by search: they are data, not something a
  /// person wrote.
  public static let maximumSearchedFileBytes = 1024 * 1024
  private static let foldersNeverSearched: Set<String> = [".git", "node_modules", ".venv", "__pycache__", ".build", "target"]
  private static let imageMimeTypesByExtension = ["png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"]
  /// The largest picture sent to a model. It goes through the web view as
  /// text, three bytes becoming four, so a photo straight off a camera is
  /// refused rather than freezing the window.
  public static let maximumImageBytes = 8 * 1024 * 1024
  /// The largest file read as text. Larger ones are data a model cannot
  /// use whole, and reading them would only fill memory.
  public static let maximumTextFileBytes = 20 * 1024 * 1024
  /// A search stops after this many files or this long, and says so: a
  /// search of a large folder must not run for minutes with no way out.
  private static let maximumSearchedFiles = 20_000
  private static let searchTimeBudgetSeconds: TimeInterval = 15

  private let fileManager: FileManager
  private let protectedPlaces: ProtectedPlaces
  /// Turns a document that is not plain text (PDF, Word) into its text, or
  /// nil when it cannot. Supplied by the window layer, which may use AppKit.
  private let documentText: @Sendable (URL) -> String?

  public init(
    fileManager: FileManager = .default,
    homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
    documentText: @escaping @Sendable (URL) -> String? = { _ in nil }
  ) {
    self.fileManager = fileManager
    self.protectedPlaces = ProtectedPlaces(homeDirectory: homeDirectory)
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
    guard let fileByteCount = fileByteSize(at: location.fileURL) else {
      throw WorkFolderToolError("Could not inspect the size of \(location.displayedPath).")
    }
    if let imageMimeType = Self.imageMimeTypesByExtension[location.fileURL.pathExtension.lowercased()] {
      guard fileByteCount <= Self.maximumImageBytes else {
        throw WorkFolderToolError("\(location.displayedPath) is too large a picture to look at (over 8 MB). A smaller copy would work.")
      }
      return .image(base64: try Data(contentsOf: location.fileURL).base64EncodedString(), mimeType: imageMimeType)
    }
    guard fileByteCount <= Self.maximumTextFileBytes else {
      throw WorkFolderToolError("\(location.displayedPath) is over 20 MB, too large to read. Use bash to look at part of it, for example with head or grep.")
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
    // A limit of zero or less would return nothing and tell the model to
    // read on from where it started, forever.
    let lineCeiling = min(max(requestedLimit ?? maximumReturnedLines, 1), maximumReturnedLines)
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
    let lastLineNumber = firstLineIndex + returnedLines.count
    if returnedText.utf8.count > maximumReturnedBytes {
      // Only one line is returned when it alone is too long (minified code,
      // one-line data). Its start is shown, and the note says so, since the
      // rest of that line cannot be reached by line number.
      let limitKilobytes = maximumReturnedBytes / 1024
      return prefix(of: returnedText, fittingIn: maximumReturnedBytes)
        + "\n\n[Line \(firstLineIndex + 1) is longer than \(limitKilobytes) KB; this is its beginning. Use bash, for example cut or grep, to see the rest of it."
        + (lastLineNumber < allLines.count ? " The next line is \(lastLineNumber + 1).]" : "]")
    }
    if lastLineNumber < allLines.count {
      let remainingLines = allLines.count - lastLineNumber
      let percentRead = max(1, min(99, (lastLineNumber * 100) / allLines.count))
      returnedText += "\n\n[Showing lines \(firstLineIndex + 1)-\(lastLineNumber) of \(allLines.count) (\(percentRead)%). \(remainingLines) lines remain — call read with offset=\(lastLineNumber + 1) to continue until line \(allLines.count).]"
    }
    return returnedText
  }

  /// The longest start of a text that fits in a number of bytes without
  /// cutting a character in two.
  static func prefix(of text: String, fittingIn byteLimit: Int) -> String {
    var keptByteCount = 0
    var endIndex = text.startIndex
    for character in text {
      let characterByteCount = String(character).utf8.count
      if keptByteCount + characterByteCount > byteLimit { break }
      keptByteCount += characterByteCount
      endIndex = text.index(after: endIndex)
    }
    return String(text[..<endIndex])
  }

  // MARK: - write and edit

  public func write(_ content: String, to location: WorkFolder.Location) throws -> String {
    try refuseALink(location)
    try fileManager.createDirectory(at: location.fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    try replaceContents(of: location.fileURL, with: content)
    return "Successfully wrote \(content.utf8.count) bytes to \(location.displayedPath)"
  }

  /// A path that ends in a link would change a file somewhere else than it
  /// names: a link in the work folder can point anywhere, even somewhere
  /// that does not exist yet, and the change would land there.
  private func refuseALink(_ location: WorkFolder.Location) throws {
    if location.endsInALink {
      throw WorkFolderToolError("\(location.displayedPath) is a link to another place, so it is not changed through the link. Use the path of the file it points to.")
    }
  }

  /// Writes all at once, so a reader never sees half a file, and keeps the
  /// file's permissions: an atomic write makes a new file, which would
  /// otherwise lose the executable mark a script needs to run.
  private func replaceContents(of fileURL: URL, with content: String) throws {
    let earlierPermissions = try? fileManager.attributesOfItem(atPath: fileURL.path)[.posixPermissions]
    try content.write(to: fileURL, atomically: true, encoding: .utf8)
    if let earlierPermissions {
      try fileManager.setAttributes([.posixPermissions: earlierPermissions], ofItemAtPath: fileURL.path)
    }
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
    try refuseALink(location)
    guard fileManager.fileExists(atPath: location.fileURL.path) else {
      throw WorkFolderToolError("\(location.displayedPath) does not exist. Use write to create it.")
    }
    guard let fileByteCount = fileByteSize(at: location.fileURL) else {
      throw WorkFolderToolError("Could not determine the size of \(location.displayedPath). Nothing was changed.")
    }
    guard fileByteCount <= Self.maximumTextFileBytes else {
      throw WorkFolderToolError("\(location.displayedPath) is larger than 20 MB, so it cannot be edited here. Nothing was changed.")
    }
    // Pointing at write here once led a model to replace a whole binary file
    // with text, so a file that is not text is refused with no way round.
    guard let originalText = try? String(contentsOf: location.fileURL, encoding: .utf8) else {
      throw WorkFolderToolError("\(location.displayedPath) is not a text file, so it cannot be edited. Nothing was changed.")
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
    try replaceContents(of: location.fileURL, with: editedText)
    return "Successfully replaced \(replacements.count) block(s) in \(location.displayedPath)."
  }

  // MARK: - ls

  public func list(_ location: WorkFolder.Location, entryLimit requestedLimit: Int?) throws -> String {
    guard let entryNames = try? fileManager.contentsOfDirectory(atPath: location.fileURL.path) else {
      throw WorkFolderToolError("\(location.displayedPath) is not a folder that can be listed.")
    }
    // Clamp to >= 1 so a negative or zero requested limit never traps in `prefix(_:)`.
    let entryCeiling = min(max(requestedLimit ?? Self.maximumListedEntries, 1), Self.maximumListedEntries)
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
    let matchCeiling = min(max(search.matchLimit ?? Self.maximumMatches, 1), Self.maximumMatches)
    let fileSearch = searchedFiles(under: location.fileURL, fileNameGlob: search.fileNameGlob)
    var matchLines: [String] = []
    for searchedFile in fileSearch.files {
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
    let foundText = matchLines.isEmpty ? "No matches found." : matchLines.joined(separator: "\n")
    return fileSearch.wasCutShort
      ? foundText + "\n\n[The folder is too large to search whole; only part of it was searched. Search a smaller folder inside it.]"
      : foundText
  }

  private struct SearchedFile {
    let fileURL: URL
    let relativePath: String
  }

  private struct FileSearch {
    var files: [SearchedFile] = []
    var wasCutShort = false
  }

  private func fileByteSize(at fileURL: URL) -> Int? {
    guard let fileAttributes = try? fileManager.attributesOfItem(atPath: fileURL.path),
      let fileByteCount = (fileAttributes[.size] as? NSNumber)?.intValue
    else {
      return nil
    }
    return fileByteCount
  }

  /// The text-sized files under a folder, or the one file when the place is
  /// a file, in a stable order, stopping at a file count or a time budget.
  private func searchedFiles(under searchRootURL: URL, fileNameGlob: String?) -> FileSearch {
    var isDirectory: ObjCBool = false
    guard fileManager.fileExists(atPath: searchRootURL.path, isDirectory: &isDirectory) else { return FileSearch() }
    guard isDirectory.boolValue else {
      guard let attributes = try? fileManager.attributesOfItem(atPath: searchRootURL.path),
        attributes[.type] as? FileAttributeType == .typeRegular,
        let fileByteCount = (attributes[.size] as? NSNumber)?.intValue,
        fileByteCount <= Self.maximumSearchedFileBytes
      else {
        return FileSearch()
      }
      return FileSearch(files: [SearchedFile(fileURL: searchRootURL, relativePath: searchRootURL.lastPathComponent)])
    }
    // Walked by relative path: the system reports the same folder under
    // more than one absolute spelling (/var and /private/var), so cutting a
    // prefix off an absolute path cannot be trusted to give the relative one.
    let resolvedRootPath = searchRootURL.resolvingSymlinksInPath().standardizedFileURL.path
    guard let enumerator = fileManager.enumerator(atPath: searchRootURL.path) else { return FileSearch() }
    let startedAt = Date()
    var fileSearch = FileSearch()
    var visitedCount = 0
    while let relativePath = enumerator.nextObject() as? String {
      visitedCount += 1
      if visitedCount > Self.maximumSearchedFiles || Date().timeIntervalSince(startedAt) > Self.searchTimeBudgetSeconds {
        fileSearch.wasCutShort = true
        break
      }
      if Self.foldersNeverSearched.contains((relativePath as NSString).lastPathComponent) {
        enumerator.skipDescendants()
        continue
      }
      let candidateURL = searchRootURL.appendingPathComponent(relativePath)
      let resolvedCandidatePath = candidateURL.resolvingSymlinksInPath().standardizedFileURL.path
      if protectedPlaces.isProtected(resolvedCandidatePath)
        || !ProtectedPlaces.path(resolvedCandidatePath, isAtOrInside: resolvedRootPath)
      {
        enumerator.skipDescendants()
        continue
      }
      let fileAttributes = enumerator.fileAttributes
      let isRegularFile = fileAttributes?[.type] as? FileAttributeType == .typeRegular
      guard isRegularFile,
        let fileByteCount = (fileAttributes?[.size] as? NSNumber)?.intValue,
        fileByteCount <= Self.maximumSearchedFileBytes
      else {
        continue
      }
      if let fileNameGlob, !Self.matches(glob: fileNameGlob, relativePath: relativePath) { continue }
      fileSearch.files.append(SearchedFile(fileURL: candidateURL, relativePath: relativePath))
    }
    fileSearch.files.sort { $0.relativePath < $1.relativePath }
    return fileSearch
  }

  /// A glob without a slash matches file names at any depth; one with a
  /// slash matches the path from the searched folder.
  static func matches(glob: String, relativePath: String) -> Bool {
    let matchedText = glob.contains("/") ? relativePath : (relativePath as NSString).lastPathComponent
    return fnmatch(glob.replacingOccurrences(of: "**/", with: "*"), matchedText, 0) == 0
  }
}
