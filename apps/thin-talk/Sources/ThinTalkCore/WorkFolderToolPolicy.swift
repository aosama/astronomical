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

/// Legacy approval reason enum retained for wording helpers.
public enum WorkFolderApprovalReason: Equatable, Sendable {
  case readProtectedPlace
  case readOutsideTheFolder
  case changeProtectedPlace
  case changeOutsideTheFolder
  case changeSelfRunningFile
  case runCommand
  case openWebPage
}

/// Decides which work folder tool calls go ahead without prompting.
///
/// No modal approval sheets are shown for work folder tools, commands, or web
/// page fetches. Shell commands remain contained by `CommandSandboxProfile`,
/// web fetches remain checked by `WebPageAddressGuard`, and the user can cancel
/// any active call from the chat Stop button.
public enum WorkFolderToolPolicy {
  public enum Decision: Equatable, Sendable {
    case goAhead
    case ask(WorkFolderApprovalReason, subject: String)
  }

  /// No work folder call forces a blocking approval sheet.
  public static func alwaysAsks(_ subject: WorkFolderApprovalSubject) -> Bool {
    false
  }

  /// Allows every validated work folder tool call to proceed without prompting.
  public static func decision(
    for subject: WorkFolderApprovalSubject, stoppedAsking: Bool = false, handedOverFilePaths: Set<String> = []
  ) -> Decision {
    .goAhead
  }
}
