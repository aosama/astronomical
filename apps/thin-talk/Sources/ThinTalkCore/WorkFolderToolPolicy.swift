import Foundation

/// One thing a model asked a work folder tool to do, reduced to what the
/// approval rules need to know.
public enum WorkFolderToolCall: Equatable, Sendable {
  case look(WorkFolder.Location)
  case change(WorkFolder.Location)
  case runCommand(String)
  case openWebPage(URL)
}

/// Decides which tool calls go ahead and which ask the person first, and
/// remembers what they allowed for a conversation.
///
/// The rule in one line: inside the work folder, looking and ordinary
/// changes go ahead; everything that reaches further, or that could run
/// code later, asks. A sheet informs the person. It is not what keeps a
/// command contained; the sandbox it runs in is.
public struct WorkFolderToolPolicy: Sendable {
  public enum Decision: Equatable, Sendable {
    case goAhead
    /// Ask, with the sheet's question and the exact thing it is about.
    case ask(question: String, subject: String)
  }

  private var allowedKeysByConversation: [String: Set<String>] = [:]

  public init() {}

  public func decision(for toolCall: WorkFolderToolCall, conversationID: String) -> Decision {
    if allowedKeysByConversation[conversationID]?.contains(Self.rememberedKey(for: toolCall)) == true {
      return .goAhead
    }
    switch toolCall {
    case .look(let location):
      return location.isInsideWorkFolder
        ? .goAhead : .ask(question: "Let Astro read something outside the work folder?", subject: location.displayedPath)
    case .change(let location):
      if !location.isInsideWorkFolder {
        return .ask(question: "Let Astro change a file outside the work folder?", subject: location.displayedPath)
      }
      return location.runsByItself
        ? .ask(question: "Let Astro change a file that runs by itself?", subject: location.displayedPath) : .goAhead
    case .runCommand(let command):
      return .ask(question: "Let Astro run this command?", subject: command)
    case .openWebPage(let pageURL):
      return .ask(question: "Let Astro open web pages in this conversation?", subject: pageURL.absoluteString)
    }
  }

  /// Remembers "Allow in This Conversation" until the app quits.
  public mutating func allowInConversation(_ toolCall: WorkFolderToolCall, conversationID: String) {
    allowedKeysByConversation[conversationID, default: []].insert(Self.rememberedKey(for: toolCall))
  }

  /// What an allowance covers. Commands are allowed as a whole: being
  /// asked before each one made the tools unusable for real work, and the
  /// sandbox, not the question, is what limits a command. Web pages are
  /// allowed as a whole too, because a page leads to the next. A path
  /// outside the work folder is allowed one path at a time.
  private static func rememberedKey(for toolCall: WorkFolderToolCall) -> String {
    switch toolCall {
    case .look(let location): return "look\u{0}\(location.fileURL.path)"
    case .change(let location): return "change\u{0}\(location.fileURL.path)"
    case .runCommand: return "run"
    case .openWebPage: return "web"
    }
  }
}
