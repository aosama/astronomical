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
    /// True for a place keys, passwords or other apps' private data are
    /// kept. Nothing there is touched without asking, whatever the person
    /// allowed for the conversation.
    public let holdsSecrets: Bool
    /// The path as the person would read it: relative inside the folder,
    /// with `~` for the home folder outside it.
    public let displayedPath: String
  }

  /// Places under the home folder that hold keys, passwords or other apps'
  /// private data. One list serves both the file tools, which always ask
  /// here, and the command sandbox, which cannot read here at all.
  public static let secretHomePaths = [
    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".netrc", ".npmrc", ".pypirc", ".config/gh", ".config/gcloud",
    "Library/Keychains", "Library/Cookies", "Library/Mail", "Library/Messages", "Library/Safari",
    "Library/Application Support/Google/Chrome", "Library/Application Support/Firefox", "Library/Application Support/Microsoft Edge",
    "Library/Application Support/Arc", "Library/Application Support/com.apple.TCC",
  ]

  /// The files a shell or git reads and runs by themselves.
  private static let selfRunningFileNames: Set<String> = [
    ".envrc", ".zshrc", ".zshenv", ".zprofile", ".zlogin", ".bashrc", ".bash_profile", ".profile",
  ]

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
    let fileURL = Self.reallyResolved(unresolvedURL.standardizedFileURL)
    let rootPath = rootURL.path
    let isInsideWorkFolder = fileURL.path == rootPath || fileURL.path.hasPrefix(rootPath + "/")
    let runsByItself = fileURL.pathComponents.contains(".git") || Self.selfRunningFileNames.contains(fileURL.lastPathComponent)
    let resolvedHomePath = homeDirectory.resolvingSymlinksInPath().standardizedFileURL.path
    let holdsSecrets = !isInsideWorkFolder
      && Self.secretHomePaths.contains { secretPath in
        fileURL.path == "\(resolvedHomePath)/\(secretPath)" || fileURL.path.hasPrefix("\(resolvedHomePath)/\(secretPath)/")
      }
    return Location(
      fileURL: fileURL, isInsideWorkFolder: isInsideWorkFolder, runsByItself: runsByItself, holdsSecrets: holdsSecrets,
      displayedPath: displayedPath(of: fileURL, isInsideWorkFolder: isInsideWorkFolder, homeDirectory: homeDirectory))
  }

  private func displayedPath(of fileURL: URL, isInsideWorkFolder: Bool, homeDirectory: URL) -> String {
    if isInsideWorkFolder {
      let relativePath = String(fileURL.path.dropFirst(rootURL.path.count)).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
      return relativePath.isEmpty ? "." : relativePath
    }
    let homePath = homeDirectory.resolvingSymlinksInPath().path
    return fileURL.path.hasPrefix(homePath + "/") ? "~" + fileURL.path.dropFirst(homePath.count) : fileURL.path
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
    return nil
  }
}
