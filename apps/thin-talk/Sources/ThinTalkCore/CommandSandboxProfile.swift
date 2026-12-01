import Foundation

/// The macOS sandbox profile a model's command runs under.
///
/// This is the boundary. Whatever the command is, and whatever a file it
/// read told the model to do, it can write only to the work folder and the
/// temporary folder, cannot read the places secrets are kept, and reaches
/// only this Mac over the network unless the person allowed the internet.
public enum CommandSandboxProfile {
  /// The app's own folders, which a command has no business reading:
  /// they hold every conversation and the engine's settings.
  static let unreadableAppFolders = [".astronomical", ".astronomical-dev"]

  public static func text(workFolderPath: String, temporaryFolderPath: String, homePath: String, allowsInternet: Bool) -> String {
    let writableFolders = [workFolderPath, temporaryFolderPath, "/private/tmp", "/private/var/tmp"]
    let unreadablePaths = (WorkFolder.secretHomePaths + unreadableAppFolders).map { "\(homePath)/\($0)" }
    var profileLines = [
      "(version 1)",
      "(allow default)",
      "(deny file-write*)",
      "(allow file-write* \(writableFolders.map { "(subpath \(quoted($0)))" }.joined(separator: " ")))",
      // Shells and programs open these to print and to discard output.
      "(allow file-write* (literal \"/dev/null\") (literal \"/dev/zero\") (literal \"/dev/tty\") (literal \"/dev/dtracehelper\") (regex #\"^/dev/fd/\") (regex #\"^/dev/ttys\"))",
      "(deny file-read* \(unreadablePaths.map { "(subpath \(quoted($0)))" }.joined(separator: " ")))",
    ]
    // A conversation that was never given a folder works in one inside
    // the app's folder, which is closed off above. The command must still
    // read its own folder, and a shell must be able to look at the folders
    // above it to learn where it is: without that it cannot even start in
    // its working directory.
    profileLines.append("(allow file-read* (subpath \(quoted(workFolderPath))))")
    profileLines.append("(allow file-read-metadata)")
    if !allowsInternet {
      profileLines.append("(deny network*)")
      // A program may talk to a server on this Mac: one it started itself,
      // or Astronomical.
      // Each direction is named with the end it limits. A single rule
      // for all network operations with a "local" filter also matched
      // connections going out to the internet, which this must not.
      profileLines.append("(allow network-outbound (remote ip \"localhost:*\"))")
      profileLines.append("(allow network-inbound (local ip \"localhost:*\"))")
      profileLines.append("(allow network-bind (local ip \"localhost:*\"))")
    }
    return profileLines.joined(separator: "\n") + "\n"
  }

  /// A path as a profile string. The profile language reads backslash and
  /// the double quote specially, and a folder name may hold either.
  static func quoted(_ path: String) -> String {
    "\"\(path.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\""))\""
  }
}
