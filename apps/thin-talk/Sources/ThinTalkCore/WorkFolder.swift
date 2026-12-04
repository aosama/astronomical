import Foundation

/// The one folder a conversation's tools work in.
///
/// Every path a model names is settled here before anything touches the
/// disk: made absolute, and followed through symbolic links, `..` and `~` to
/// where it really is. "Inside the folder" is then a fact about the real
/// path, so a link inside the folder that points elsewhere does not count.
public struct WorkFolder: Equatable, Sendable {
  /// The folder, with its own symbolic links resolved.
  public let rootURL: URL

  public init(rootURL: URL) {
    self.rootURL = rootURL.resolvingSymlinksInPath().standardizedFileURL
  }

  /// Where a path a tool was given really is.
  public struct Location: Equatable, Sendable {
    public let fileURL: URL
    public let isInsideWorkFolder: Bool
    /// True for a file that something else runs without being asked:
    /// writing one is a way to run code later, outside any sandbox.
    public let runsByItself: Bool
    /// True for a place keys, passwords, other apps' private data or the
    /// app's own settings are kept (`ProtectedPlaces`). Nothing there is
    /// touched without asking, whatever the person allowed.
    public let isProtected: Bool
    /// True when the path given ends in a symbolic link. Writing through a
    /// link changes a file somewhere else than the path says, so the file
    /// tools refuse to.
    public let endsInALink: Bool
    /// The path as the person would read it: relative inside the folder,
    /// with `~` for the home folder outside it.
    public let displayedPath: String
  }

  public func location(of givenPath: String, homeDirectory: URL) -> Location {
    let trimmedPath = givenPath.trimmingCharacters(in: .whitespacesAndNewlines)
    let unresolvedURL: URL
    if trimmedPath == "~" || trimmedPath.hasPrefix("~/") {
      unresolvedURL = homeDirectory.appendingPathComponent(String(trimmedPath.dropFirst(2)))
    } else if trimmedPath.hasPrefix("/") {
      unresolvedURL = URL(fileURLWithPath: trimmedPath)
    } else {
      unresolvedURL = rootURL.appendingPathComponent(trimmedPath.isEmpty ? "." : trimmedPath)
    }
    let standardizedURL = unresolvedURL.standardizedFileURL
    let fileURL = Self.reallyResolved(standardizedURL)
    let rootPath = rootURL.path
    let isInsideWorkFolder = fileURL.path == rootPath || fileURL.path.hasPrefix(rootPath + "/")
    let protectedPlaces = ProtectedPlaces(homeDirectory: homeDirectory)
    return Location(
      fileURL: fileURL, isInsideWorkFolder: isInsideWorkFolder, runsByItself: protectedPlaces.runsByItself(fileURL.path),
      isProtected: protectedPlaces.isProtected(fileURL.path), endsInALink: Self.endsInALink(standardizedURL),
      displayedPath: displayedPath(of: fileURL, isInsideWorkFolder: isInsideWorkFolder, homeDirectory: homeDirectory))
  }

  /// Whether the last part of a path is a symbolic link, including one
  /// that points nowhere: the folders above it are resolved first, then
  /// the last part is looked at without following it.
  private static func endsInALink(_ standardizedURL: URL) -> Bool {
    let parentURL = reallyResolved(standardizedURL.deletingLastPathComponent())
    let lastPartPath = parentURL.appendingPathComponent(standardizedURL.lastPathComponent).path
    let lastPartType = try? FileManager.default.attributesOfItem(atPath: lastPartPath)[.type] as? FileAttributeType
    return lastPartType == .typeSymbolicLink
  }

  private func displayedPath(of fileURL: URL, isInsideWorkFolder: Bool, homeDirectory: URL) -> String {
    if isInsideWorkFolder {
      let relativePath = String(fileURL.path.dropFirst(rootURL.path.count)).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
      return relativePath.isEmpty ? "." : relativePath
    }
    return Self.homeShortenedPath(of: fileURL.path, homeDirectory: homeDirectory)
  }

  /// A path with `~` for the home folder, as the person reads it and as the
  /// tools accept it back.
  public static func homeShortenedPath(of resolvedPath: String, homeDirectory: URL) -> String {
    let homePath = homeDirectory.resolvingSymlinksInPath().path
    return resolvedPath.hasPrefix(homePath + "/") ? "~" + resolvedPath.dropFirst(homePath.count) : resolvedPath
  }

  /// A file's path with every link resolved, the form the approval rules
  /// compare, so a file the person picked is recognised however a tool
  /// later names it.
  public static func resolvedPath(of fileURL: URL) -> String {
    reallyResolved(fileURL.standardizedFileURL).path
  }

  /// Follows symbolic links even when the last parts of the path do not
  /// exist yet. A new file inside a linked folder must be judged by where
  /// the link leads, and the system call for this gives up on a path that
  /// is not there, so the deepest part that exists is resolved and the
  /// rest is put back on.
  private static func reallyResolved(_ fileURL: URL) -> URL {
    var existingURL = fileURL
    var missingComponents: [String] = []
    while !FileManager.default.fileExists(atPath: existingURL.path), existingURL.pathComponents.count > 1 {
      missingComponents.insert(existingURL.lastPathComponent, at: 0)
      existingURL.deleteLastPathComponent()
    }
    var resolvedURL = existingURL.resolvingSymlinksInPath()
    for missingComponent in missingComponents {
      resolvedURL.appendPathComponent(missingComponent)
    }
    return resolvedURL.standardizedFileURL
  }

  /// Why a folder may not be chosen to work in, or nil when it may. The
  /// tools go ahead without asking inside the work folder, so it must be a
  /// place for one piece of work and never the person's whole Mac.
  public static func reasonNotToWork(in chosenURL: URL, homeDirectory: URL) -> String? {
    let chosenPath = chosenURL.resolvingSymlinksInPath().standardizedFileURL.path
    let homePath = homeDirectory.resolvingSymlinksInPath().standardizedFileURL.path
    if chosenPath == "/" || chosenPath == homePath || homePath.hasPrefix(chosenPath + "/") {
      return "That folder holds everything on this Mac or in your account. Choose or create a folder for this piece of work instead."
    }
    let chosenComponents = URL(fileURLWithPath: chosenPath).pathComponents
    let homeComponents = URL(fileURLWithPath: homePath).pathComponents
    let isDirectlyInHome = chosenComponents.count == homeComponents.count + 1 && chosenPath.hasPrefix(homePath + "/")
    if isDirectlyInHome {
      return "\(chosenURL.lastPathComponent) holds many different things. Choose or create a folder inside it for this piece of work."
    }
    if !chosenPath.hasPrefix(homePath + "/") && !chosenPath.hasPrefix("/Volumes/") {
      return "That folder belongs to macOS or to an app. Choose a folder of your own."
    }
    let protectedPlaces = ProtectedPlaces(homeDirectory: homeDirectory)
    if protectedPlaces.isAtOrInsideASelfRunningPlace(chosenPath) {
      return "macOS, git or a shell run what is kept in that folder by themselves, outside Astronomical's care. Choose a folder for this piece of work instead."
    }
    if protectedPlaces.overlapsAProtectedPlace(chosenPath) {
      return "That folder is, or holds, a place where keys, passwords, other apps' private data or Astronomical's own settings are kept. Choose a folder for this piece of work instead."
    }
    return nil
  }
}
