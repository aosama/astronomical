import Foundation

/// The places on this Mac the tools treat with the most care, in one list.
///
/// The file tools refuse to read or modify them without showing a modal sheet, a
/// work folder may not be, hold or sit inside them, and the command sandbox
/// cannot read them at all. The search tool still looks inside a protected
/// folder when it searches a folder that holds one: a known gap, left for a
/// later version. An earlier version kept these
/// rules in three files that disagreed, and each gap between them was a
/// way around the others, so every check now reads this one type.
public struct ProtectedPlaces: Sendable {
  /// Under the home folder: keys, passwords, tokens, other apps' private
  /// data and shell history.
  static let secretHomePaths = [
    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".netrc", ".npmrc", ".pypirc", ".git-credentials",
    ".zsh_history", ".bash_history", ".python_history", ".node_repl_history",
    ".config/gh", ".config/gcloud", ".config/op", ".config/hub",
    "Library/Keychains", "Library/Cookies", "Library/Mail", "Library/Messages", "Library/Safari",
    "Library/Containers", "Library/Group Containers", "Library/Accounts", "Library/Calendars", "Library/Application Support/AddressBook",
    "Library/Application Support/Google/Chrome", "Library/Application Support/Firefox", "Library/Application Support/Microsoft Edge",
    "Library/Application Support/Arc", "Library/Application Support/BraveSoftware", "Library/Application Support/com.apple.TCC",
    "Library/Application Support/1Password", "Library/Application Support/Bitwarden",
  ]

  /// The app's own folders: every saved conversation, and the settings
  /// that decide what the tools may do. A tool that could rewrite those
  /// could grant itself anything.
  static let appStateHomePaths = [".astronomical", ".astronomical-dev"]

  /// Under the home folder: personal folders where the person keeps unrelated
  /// documents, media, and cloud-synced files. The command sandbox blocks
  /// reading these except for the conversation's active work folder and any
  /// individual files explicitly handed over.
  static let personalHomePaths = [
    "Desktop", "Documents", "Downloads", "Pictures", "Movies", "Music", "Public",
    "Library/Mobile Documents", "Library/CloudStorage",
  ]

  /// Under the home folder: what macOS, git or a shell run by themselves.
  /// A file written here runs later, outside any sandbox.
  static let selfRunningHomePaths = [
    "Library/LaunchAgents", ".gitconfig", ".config/git", ".config/fish", ".config/zsh", ".zshrc", ".zshenv", ".zprofile", ".zlogin",
    ".bashrc", ".bash_profile", ".bash_login", ".profile",
  ]

  /// Inside any folder: the files a shell, git or direnv run by themselves.
  /// Compared ignoring case, since the Mac's disk does.
  static let selfRunningFileNames: Set<String> = [
    ".envrc", ".zshrc", ".zshenv", ".zprofile", ".zlogin", ".bashrc", ".bash_profile", ".bash_login", ".profile",
  ]

  public let homePath: String
  /// Every protected place as a real absolute path.
  public let protectedPaths: [String]
  /// Every personal folder under the home folder as a real absolute path.
  public let personalPaths: [String]
  private let selfRunningPaths: [String]

  public init(homeDirectory: URL) {
    let resolvedHomePath = homeDirectory.resolvingSymlinksInPath().standardizedFileURL.path
    homePath = resolvedHomePath
    protectedPaths = (Self.secretHomePaths + Self.appStateHomePaths).map { "\(resolvedHomePath)/\($0)" }
    personalPaths = Self.personalHomePaths.map { "\(resolvedHomePath)/\($0)" }
    selfRunningPaths = Self.selfRunningHomePaths.map { "\(resolvedHomePath)/\($0)" }
  }

  /// True for a protected place or anything inside one.
  public func isProtected(_ path: String) -> Bool {
    protectedPaths.contains { Self.path(path, isAtOrInside: $0) }
  }

  /// True for a file that something runs by itself later.
  public func runsByItself(_ path: String) -> Bool {
    let pathComponents = URL(fileURLWithPath: path).pathComponents
    if pathComponents.contains(where: { $0.lowercased() == ".git" }) {
      return true
    }
    if Self.selfRunningFileNames.contains(pathComponents.last?.lowercased() ?? "") {
      return true
    }
    return selfRunningPaths.contains { Self.path(path, isAtOrInside: $0) }
  }

  /// True when a folder is, holds or lies inside a protected place.
  public func overlapsAProtectedPlace(_ folderPath: String) -> Bool {
    protectedPaths.contains { Self.path(folderPath, isAtOrInside: $0) || Self.path($0, isAtOrInside: folderPath) }
  }

  /// True when a folder is or lies inside a place macOS, git or a shell
  /// run files from by themselves. A folder that holds one is the home
  /// folder or a folder directly in it, which a work folder never is.
  public func isAtOrInsideASelfRunningPlace(_ folderPath: String) -> Bool {
    selfRunningPaths.contains { Self.path(folderPath, isAtOrInside: $0) }
  }

  /// Compared as whole path components, so `~/.sshconfig` is not taken for
  /// `~/.ssh`, and ignoring case, as the Mac's disk does.
  static func path(_ path: String, isAtOrInside folderPath: String) -> Bool {
    let lowercasedPath = path.lowercased()
    let lowercasedFolder = folderPath.lowercased()
    return lowercasedPath == lowercasedFolder || lowercasedPath.hasPrefix(lowercasedFolder + "/")
  }
}
