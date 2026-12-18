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

/// Enforces the hard sandbox boundary for work folder tool calls without
/// showing modal approval sheets.
///
/// File tools run in-process (outside `sandbox-exec`), so this policy is their
/// fail-closed boundary:
/// - Writes and edits are allowed only inside the active work folder, and never
///   in protected places or self-running files (`.git`, `.envrc`, shell profiles).
/// - Reads, listings, and searches are allowed inside the active work folder,
///   plus exact individual files explicitly handed over via `choose_file`
///   (read-only), and never in protected places.
/// - Shell commands remain contained by `CommandSandboxProfile`, and web
///   fetches remain checked by `WebPageAddressGuard`.
public enum WorkFolderToolPolicy {
  public enum Decision: Equatable, Sendable {
    case goAhead
    case deny(reason: String)
  }

  /// No work folder call forces a blocking approval sheet.
  public static func alwaysAsks(_ subject: WorkFolderApprovalSubject) -> Bool {
    false
  }

  /// Returns `.goAhead` if the tool call is inside the sandbox boundary, or
  /// `.deny(reason:)` with a clear message telling the model why it is blocked.
  public static func decision(
    for subject: WorkFolderApprovalSubject, stoppedAsking: Bool = false, handedOverFilePaths: Set<String> = []
  ) -> Decision {
    switch subject {
    case .change(let location):
      if location.isProtected {
        return .deny(
          reason:
            "Access blocked: \(location.displayedPath) is a protected location (keys, passwords, private app data, or Astronomical's own settings). Modifying it is disabled by design.")
      }
      if location.runsByItself {
        return .deny(
          reason:
            "Access blocked: \(location.displayedPath) is a self-running configuration or git file that can execute outside the sandbox. Modifying it is disabled by design.")
      }
      if !location.isInsideWorkFolder {
        return .deny(
          reason:
            "Access blocked: \(location.displayedPath) is outside this conversation's work folder. By design, you can only create or edit files inside the work folder (use relative paths). Ask the person to choose that folder with the folder button if they want you to edit files there.")
      }
      return .goAhead
    case .look(let location):
      if location.isProtected {
        return .deny(
          reason:
            "Access blocked: \(location.displayedPath) is a protected location (keys, passwords, private app data, or Astronomical's own settings). Reading it is disabled by design.")
      }
      if location.isInsideWorkFolder || handedOverFilePaths.contains(location.fileURL.path) {
        return .goAhead
      }
      return .deny(
        reason:
          "Access blocked: \(location.displayedPath) is outside this conversation's work folder. By design, you can only read, list, and search inside the work folder, or read a file the person explicitly hands over with choose_file (read-only). Call choose_file if they want you to read a file elsewhere, or ask them to pick a different work folder with the folder button.")
    case .runCommand, .openWebPage:
      return .goAhead
    }
  }
}
