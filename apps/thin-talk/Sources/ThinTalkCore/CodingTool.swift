import Foundation

/// A coding tool the app can connect to itself by editing that tool's own
/// settings file. The list is fixed here, in native code: the page names a
/// tool, but only these can ever be written to, and only at these paths.
public enum CodingTool: String, CaseIterable, Sendable {
  case openCode = "opencode"
  case pi = "pi"
  case grokCLI = "grok_cli"

  /// The name the person knows the tool by.
  public var displayName: String {
    switch self {
    case .openCode: return "OpenCode"
    case .pi: return "Pi"
    case .grokCLI: return "Grok CLI"
    }
  }

  /// Where the tool keeps its settings, relative to the person's home
  /// folder. The first path is the one written when the tool has no
  /// settings yet; a later one is used instead when it is the file that
  /// exists, so a person who keeps `opencode.jsonc` does not get a second
  /// settings file beside it.
  public var settingsFilePaths: [String] {
    switch self {
    case .openCode: return [".config/opencode/opencode.json", ".config/opencode/opencode.jsonc"]
    case .pi: return [".pi/agent/models.json"]
    case .grokCLI: return [".grok/config.toml"]
    }
  }
}
