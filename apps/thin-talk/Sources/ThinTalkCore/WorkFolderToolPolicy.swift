import Foundation

/// One thing a model asked a work folder tool to do, reduced to what the
/// approval rules need to know.
public enum WorkFolderToolCall: Equatable, Sendable {
  case look(WorkFolder.Location)
  case change(WorkFolder.Location)
  case runCommand(String)
  case openWebPage(URL)
}

/// Decides which tool calls go ahead and which ask the person first.
///
/// The rule in one line: inside the work folder, looking and ordinary
/// changes go ahead; everything that reaches further, or that could run
/// code later, asks. A sheet informs the person. It is not what keeps a
/// command contained; the sandbox it runs in is.
public enum WorkFolderToolPolicy {
  public enum Decision: Equatable, Sendable {
    case goAhead
    /// Ask, with the sheet's question and the exact thing it is about.
    case ask(question: String, subject: String)
  }

  /// Whether a call is one the person is asked about every time, whatever
  /// they allowed before: it touches where secrets are kept, or it changes
  /// a file that will run by itself later. These are the two ways a wrong
  /// or steered model does lasting harm, and both are rare in real work,
  /// so asking each time costs little.
  public static func alwaysAsks(_ toolCall: WorkFolderToolCall) -> Bool {
    switch toolCall {
    case .look(let location): return location.holdsSecrets
    case .change(let location): return location.holdsSecrets || location.runsByItself
    case .runCommand, .openWebPage: return false
    }
  }

  /// `stoppedAsking` is the conversation's "Stop Asking" choice.
  public static func decision(for toolCall: WorkFolderToolCall, stoppedAsking: Bool = false) -> Decision {
    if stoppedAsking, !Self.alwaysAsks(toolCall) {
      return .goAhead
    }
    switch toolCall {
    case .look(let location):
      if location.holdsSecrets {
        return .ask(question: "Let Astro read from where keys and passwords are kept?", subject: location.displayedPath)
      }
      return location.isInsideWorkFolder
        ? .goAhead : .ask(question: "Let Astro read something outside the work folder?", subject: location.displayedPath)
    case .change(let location):
      if location.holdsSecrets {
        return .ask(question: "Let Astro change a file where keys and passwords are kept?", subject: location.displayedPath)
      }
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
}
