import Foundation

/// One thing a model asked a work folder tool to do, reduced to what the
/// approval rules judge: what it looks at or changes, the command, or the
/// page.
public enum WorkFolderApprovalSubject: Equatable, Sendable {
  case look(WorkFolder.Location)
  case change(WorkFolder.Location)
  case runCommand(String)
  case openWebPage(URL)
}

/// Why the person is asked. The wording of each sheet is in
/// `WorkFolderSheetWording`; this says only which one.
public enum WorkFolderApprovalReason: Equatable, Sendable {
  case readProtectedPlace
  case readOutsideTheFolder
  case changeProtectedPlace
  case changeOutsideTheFolder
  case changeSelfRunningFile
  case runCommand
  case openWebPage
}

/// Decides which tool calls go ahead and which ask the person first.
///
/// Inside the work folder, looking and ordinary changes go ahead. Reading
/// outside it, commands and web pages ask until the person chooses "Stop
/// Asking". Three things ask every time, with no way to stop: anything in
/// a protected place, any change outside the work folder, and any change
/// to a file that runs by itself. Those are how a wrong or steered model
/// does lasting harm (rewriting the app's own approval settings, or
/// planting a file that runs later outside the sandbox), and real work
/// rarely needs them. A sheet informs the person; what contains a command
/// is the sandbox it runs in.
///
/// One exception comes before all of that: looking at a file the person
/// handed over by picking it in the open panel goes ahead, even in a
/// protected place, because the person chose that file themselves. It is
/// judged by the path with links resolved, so a link swapped in at the
/// picked path later does not inherit the permission. Changing a handed-over
/// file is judged like any other change.
public enum WorkFolderToolPolicy {
  public enum Decision: Equatable, Sendable {
    case goAhead
    case ask(WorkFolderApprovalReason, subject: String)
  }

  /// Whether a call is asked about every time, whatever the person chose.
  public static func alwaysAsks(_ subject: WorkFolderApprovalSubject) -> Bool {
    switch subject {
    case .look(let location): return location.isProtected
    case .change(let location): return location.isProtected || location.runsByItself || !location.isInsideWorkFolder
    case .runCommand, .openWebPage: return false
    }
  }

  /// `stoppedAsking` is the conversation's "Stop Asking" choice, and
  /// `handedOverFilePaths` the resolved paths of the files the person picked
  /// for the conversation.
  public static func decision(
    for subject: WorkFolderApprovalSubject, stoppedAsking: Bool = false, handedOverFilePaths: Set<String> = []
  ) -> Decision {
    if case .look(let location) = subject, handedOverFilePaths.contains(location.fileURL.path) {
      return .goAhead
    }
    if stoppedAsking, !alwaysAsks(subject) {
      return .goAhead
    }
    switch subject {
    case .look(let location):
      if location.isProtected { return .ask(.readProtectedPlace, subject: location.displayedPath) }
      return location.isInsideWorkFolder ? .goAhead : .ask(.readOutsideTheFolder, subject: location.displayedPath)
    case .change(let location):
      if location.isProtected { return .ask(.changeProtectedPlace, subject: location.displayedPath) }
      if !location.isInsideWorkFolder { return .ask(.changeOutsideTheFolder, subject: location.displayedPath) }
      return location.runsByItself ? .ask(.changeSelfRunningFile, subject: location.displayedPath) : .goAhead
    case .runCommand(let command):
      return .ask(.runCommand, subject: command)
    case .openWebPage(let pageURL):
      return .ask(.openWebPage, subject: pageURL.absoluteString)
    }
  }
}
