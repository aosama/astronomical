import Foundation

/// Every word the work folder's approval sheets say, in one place, so a
/// sheet's question and its explanation are written and corrected together.
public enum WorkFolderSheetWording {
  public static func question(for reason: WorkFolderApprovalReason) -> String {
    switch reason {
    case .readProtectedPlace: return "Let Astro read from where keys, passwords or private app data are kept?"
    case .readOutsideTheFolder: return "Let Astro read something outside the work folder?"
    case .changeProtectedPlace: return "Let Astro change a file where keys, passwords or private app data are kept?"
    case .changeOutsideTheFolder: return "Let Astro change a file outside the work folder?"
    case .changeSelfRunningFile: return "Let Astro change a file that runs by itself?"
    case .runCommand: return "Let Astro run this command?"
    case .openWebPage: return "Let Astro open this web page?"
    }
  }

  /// What saying yes means, under the question: one short sentence, since a
  /// student reads a sheet in passing and the subject above it matters more.
  /// Kept to what is true: the sandbox limits a command, but it is not a
  /// promise about every file.
  public static func consequence(for reason: WorkFolderApprovalReason) -> String {
    switch reason {
    case .readProtectedPlace, .readOutsideTheFolder:
      return "What it reads goes to the model on this Mac and stays in this chat."
    case .changeProtectedPlace, .changeOutsideTheFolder:
      return "The change happens right away, with no copy kept of the old file."
    case .changeSelfRunningFile:
      return "This file runs by itself later, outside Astronomical. Allow it only if you asked for this change."
    case .runCommand:
      return "It runs on this Mac and can change files only in the work folder."
    case .openWebPage:
      return "The site sees the whole address, so check it holds nothing private."
    }
  }

  /// Added to a sheet that offers "Stop Asking", in the same paragraph.
  public static let stopAskingExplanation =
    "Stop Asking skips these questions in this chat, but still asks before changing files outside the work folder or opening where keys and passwords are kept."

  public static let allowTitle = "Allow"
  public static let stopAskingTitle = "Stop Asking in This Conversation"
  public static let declineTitle = "Don’t Allow"
  public static let internetCheckboxTitle = "Let commands in this conversation use the internet"
}
