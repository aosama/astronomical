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

  /// What saying yes means, under the question. Kept to what is true: the
  /// sandbox limits a command, but it is not a promise about every file.
  public static func consequence(for reason: WorkFolderApprovalReason) -> String {
    switch reason {
    case .readProtectedPlace, .readOutsideTheFolder:
      return "What it reads is sent to the model on this Mac and saved in this conversation."
    case .changeProtectedPlace, .changeOutsideTheFolder:
      return "The file is changed right away, and Astronomical keeps no copy of how it was."
    case .changeSelfRunningFile:
      return "This file runs by itself later, outside Astronomical. Allow it only if you asked for this change."
    case .runCommand:
      return "The command runs on this Mac. It can change files only in this conversation's work folder, and it is kept away from where keys and passwords are usually stored."
    case .openWebPage:
      return "Astronomical fetches this address from the internet, so the site sees the whole address. Check it holds nothing private."
    }
  }

  /// Added to a sheet that offers "Stop Asking".
  public static let stopAskingExplanation =
    "Stop Asking lets Astro run commands, read outside the work folder and open web pages in this conversation without asking. It still asks before changing anything outside the work folder or touching where keys and passwords are kept."

  public static let allowTitle = "Allow"
  public static let stopAskingTitle = "Stop Asking in This Conversation"
  public static let declineTitle = "Don’t Allow"
  public static let internetCheckboxTitle = "Let commands in this conversation use the internet"
}
