import Foundation

/// One tool call from a model, checked and settled: the tool is a known
/// one, its arguments are present and of the right kind, and every path is
/// resolved to where it really is.
///
/// A model's arguments are text it wrote, so nothing downstream reads them
/// raw. What cannot be understood is refused here with words the model can
/// act on.
public enum WorkFolderToolRequest: Sendable {
  case read(WorkFolder.Location, startingAtLine: Int?, lineLimit: Int?)
  case write(WorkFolder.Location, content: String)
  case edit(WorkFolder.Location, replacements: [WorkFolderFileTools.Replacement])
  case list(WorkFolder.Location, entryLimit: Int?)
  case search(WorkFolder.Location, WorkFolderFileTools.Search)
  case runCommand(String, timeoutSeconds: Int?)
  case openWebPage(URL)

  /// The tools a model may call, by the names it calls them.
  public static let toolNames: Set<String> = ["read", "write", "edit", "ls", "grep", "bash", "fetch"]

  public init(toolName: String, arguments: [String: Any], workFolder: WorkFolder, homeDirectory: URL) throws {
    func place(_ argumentName: String, defaultingTo defaultPath: String? = nil) throws -> WorkFolder.Location {
      guard let givenPath = arguments[argumentName] as? String ?? defaultPath else {
        throw WorkFolderToolError("The \(toolName) tool needs a \"\(argumentName)\".")
      }
      return workFolder.location(of: givenPath, homeDirectory: homeDirectory)
    }
    func text(_ argumentName: String) throws -> String {
      guard let givenText = arguments[argumentName] as? String else {
        throw WorkFolderToolError("The \(toolName) tool needs \"\(argumentName)\" as text.")
      }
      return givenText
    }
    func wholeNumber(_ argumentName: String) -> Int? {
      (arguments[argumentName] as? NSNumber)?.intValue
    }
    switch toolName {
    case "read":
      self = .read(try place("path"), startingAtLine: wholeNumber("offset"), lineLimit: wholeNumber("limit"))
    case "write":
      self = .write(try place("path"), content: try text("content"))
    case "edit":
      self = .edit(try place("path"), replacements: try Self.replacements(from: arguments["edits"]))
    case "ls":
      self = .list(try place("path", defaultingTo: "."), entryLimit: wholeNumber("limit"))
    case "grep":
      var search = WorkFolderFileTools.Search(pattern: try text("pattern"))
      search.fileNameGlob = arguments["glob"] as? String
      search.ignoresCase = arguments["ignoreCase"] as? Bool ?? false
      search.isLiteral = arguments["literal"] as? Bool ?? false
      search.matchLimit = wholeNumber("limit")
      self = .search(try place("path", defaultingTo: "."), search)
    case "bash":
      let command = try text("command")
      guard !command.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw WorkFolderToolError("The command is empty.") }
      self = .runCommand(command, timeoutSeconds: wholeNumber("timeout"))
    case "fetch":
      let address = try text("url").trimmingCharacters(in: .whitespacesAndNewlines)
      guard let pageURL = URL(string: address), let scheme = pageURL.scheme?.lowercased(), ["http", "https"].contains(scheme), pageURL.host != nil else {
        throw WorkFolderToolError("\"\(address)\" is not a web address. It must start with http:// or https://.")
      }
      self = .openWebPage(pageURL)
    default:
      throw WorkFolderToolError("There is no tool named \"\(toolName)\".")
    }
  }

  /// A model sometimes sends the list of edits as text holding JSON; both
  /// shapes are read, and anything else is refused.
  private static func replacements(from editsArgument: Any?) throws -> [WorkFolderFileTools.Replacement] {
    var editObjects = editsArgument as? [[String: Any]]
    if editObjects == nil, let editsText = editsArgument as? String, let editsData = editsText.data(using: .utf8) {
      editObjects = try? JSONSerialization.jsonObject(with: editsData) as? [[String: Any]]
    }
    guard let editObjects, !editObjects.isEmpty else {
      throw WorkFolderToolError("The edit tool needs \"edits\": a list of objects, each with \"oldText\" and \"newText\".")
    }
    return try editObjects.map { editObject in
      guard let oldText = editObject["oldText"] as? String, let newText = editObject["newText"] as? String else {
        throw WorkFolderToolError("Every edit needs both \"oldText\" and \"newText\" as text.")
      }
      return WorkFolderFileTools.Replacement(oldText: oldText, newText: newText)
    }
  }

  /// What the approval rules judge this request by.
  public var approvalCall: WorkFolderToolCall {
    switch self {
    case .read(let location, _, _), .list(let location, _), .search(let location, _): return .look(location)
    case .write(let location, _), .edit(let location, _): return .change(location)
    case .runCommand(let command, _): return .runCommand(command)
    case .openWebPage(let pageURL): return .openWebPage(pageURL)
    }
  }

  /// What saying yes means, shown under the sheet's question.
  public var consequence: String {
    switch self {
    case .read, .list, .search:
      return "What it reads is sent to the model on this Mac and saved in this conversation."
    case .write, .edit:
      return "The file is changed right away. Astronomical keeps no copy of how it was."
    case .runCommand:
      return "The command runs on this Mac. It can change files only in this conversation's work folder, and it cannot read your keys or passwords. That holds for every command, including ones you are not asked about."
    case .openWebPage:
      return "Astronomical fetches the page from the internet, so the site sees a visit from this Mac. Nothing from your conversation is sent with it."
    }
  }

  /// The middle button: what "for this conversation" covers for this call.
  public var rememberedChoiceTitle: String {
    switch self {
    case .runCommand: return "Always Allow Commands in This Conversation"
    case .openWebPage: return "Allow Web Pages in This Conversation"
    default: return "Allow in This Conversation"
    }
  }
}

extension WorkFolderFileTools {
  /// Carries out a file request. Commands and web pages are not file work
  /// and are not handled here.
  public func carryOut(_ request: WorkFolderToolRequest) throws -> WorkFolderReadResult? {
    switch request {
    case .read(let location, let startingAtLine, let lineLimit):
      return try read(location, startingAtLine: startingAtLine, lineLimit: lineLimit)
    case .write(let location, let content):
      return .text(try write(content, to: location))
    case .edit(let location, let replacements):
      return .text(try edit(location, replacements: replacements))
    case .list(let location, let entryLimit):
      return .text(try list(location, entryLimit: entryLimit))
    case .search(let location, let search):
      return .text(try self.search(location, for: search))
    case .runCommand, .openWebPage:
      return nil
    }
  }
}
