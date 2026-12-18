import Foundation

/// The macOS sandbox profile a model's command runs under.
///
/// It starts from "deny everything" and allows what programs a student
/// runs need: running programs, reading files, writing in the work folder
/// and the temporary folders, the few system services a shell, Python,
/// git, node or a compiler look up, and talking to programs on this Mac.
/// An earlier profile started from "allow everything" and denied only some
/// files and the network, which left a command free to ask other parts of
/// macOS to act for it: open a script in Terminal, which runs it outside
/// any sandbox, register a background job with launchd, or drive another
/// app with AppleScript. Each of those is now refused (AppleScript by not
/// running the programs that send it; see below), and a test runs each
/// against the real profile.
public enum CommandSandboxProfile {
  /// System services a program may look up. Directory lookups (who the
  /// user is, which groups), notifications, logging and preferences reads:
  /// git, Python and the shell stop working without them. Launch Services,
  /// launchd job submission, Apple Events and the keychain are left out on
  /// purpose.
  static let allowedSystemServices = [
    "com.apple.system.opendirectoryd.libinfo", "com.apple.system.opendirectoryd.membership",
    "com.apple.system.notification_center", "com.apple.system.logger", "com.apple.logd", "com.apple.diagnosticd",
    "com.apple.cfprefsd.daemon", "com.apple.cfprefsd.agent", "com.apple.FSEvents", "com.apple.sysmond",
  ]

  /// What a program needs to reach the internet when the person allowed
  /// it: name lookups and certificate checks. The keychain's own service
  /// (`com.apple.SecurityServer`) is left out: certificates verify without
  /// it, and with it a command could ask for saved passwords.
  static let internetSystemServices = [
    "com.apple.dnssd.service", "com.apple.trustd", "com.apple.trustd.agent", "com.apple.TrustEvaluationAgent", "com.apple.ocspd",
    "com.apple.SystemConfiguration.configd", "com.apple.SystemConfiguration.DNSConfiguration", "com.apple.networkd",
  ]

  public static func text(
    workFolderPath: String,
    temporaryFolderPath: String,
    userCacheFolderPath: String,
    protectedPaths: [String],
    allowsInternet: Bool,
    restrictedReadPaths: [String] = [],
    readableFilePaths: [String] = []
  ) -> String {
    var profileLines = [
      "(version 1)",
      "(deny default)",
      "(allow process-fork)",
      "(allow process-exec)",
      // Apple Events reach other apps by a route this kind of sandbox does
      // not control: even an explicit "deny appleevent-send" let one
      // through to the Finder. So the programs that send them are not run.
      // A compiled program, or a copy of one of these programs, can still
      // send one, even under "deny default" (measured 2026-11-30). macOS
      // then asks the person once ("Astronomical wants to control …"):
      // that prompt is the remaining check, so no test can assert a refusal
      // on a Mac (or CI runner) where the permission was already given.
      "(deny process-exec \(literals(programsThatDriveOtherApps)))",
      "(allow signal (target same-sandbox))",
      "(allow process-info* (target same-sandbox))",
      "(allow sysctl-read)",
      "(allow user-preference-read)",
      "(allow ipc-posix-sem)",
      "(allow ipc-posix-shm*)",
      // Reading is broad for system libraries and developer toolchains, then
      // closed off for personal folders (re-opening only the active work folder
      // and explicitly handed-over files) and finally for protected places where
      // keys, passwords and the app's own settings live. Denying file-read-data
      // (rather than file-read-metadata) lets tools stat parent folders when
      // resolving a work folder nested inside Documents or Desktop.
      "(allow file-read*)",
      Self.restrictedReadRules(restrictedReadPaths: restrictedReadPaths, workFolderPath: workFolderPath, readableFilePaths: readableFilePaths),
      "(deny file-read* \(subpaths(protectedPaths)))",
      "(allow file-write* \(subpaths([workFolderPath, temporaryFolderPath, userCacheFolderPath, "/private/tmp", "/private/var/tmp"])))",
      "(allow file-write-data file-ioctl (literal \"/dev/null\") (literal \"/dev/zero\") (literal \"/dev/tty\") (literal \"/dev/dtracehelper\") (regex #\"^/dev/fd/\"))",
      // Files git, direnv or a shell run by themselves later, outside the
      // sandbox, are never written, even in the work folder. Git is told
      // not to copy its sample hooks (GIT_TEMPLATE_DIR), so `git init`
      // works without a hooks folder.
      "(deny file-write* (regex #\"/\\.git/hooks(/|$)\") (regex #\"/\\.envrc$\"))",
      "(allow mach-lookup \(allowedSystemServices.map { "(global-name \(quoted($0)))" }.joined(separator: " ")))",
      "(allow system-socket)",
      // A program may serve on this Mac and talk to servers here, its own
      // or Astronomical's.
      "(allow network-bind (local ip \"localhost:*\"))",
      "(allow network-inbound (local ip \"localhost:*\"))",
      "(allow network-outbound (remote ip \"localhost:*\"))",
    ]
    if allowsInternet {
      profileLines.append("(allow network-outbound)")
      profileLines.append("(allow mach-lookup \(internetSystemServices.map { "(global-name \(quoted($0)))" }.joined(separator: " ")))")
    }
    return profileLines.joined(separator: "\n") + "\n"
  }

  private static func restrictedReadRules(
    restrictedReadPaths: [String], workFolderPath: String, readableFilePaths: [String]
  ) -> String {
    guard !restrictedReadPaths.isEmpty else { return "" }
    let allowedReads = ["(subpath \(quoted(workFolderPath)))"] + readableFilePaths.map { "(literal \(quoted($0)))" }
    return [
      "(deny file-read-data \(subpaths(restrictedReadPaths)))",
      "(allow file-read-data \(allowedReads.joined(separator: " ")))",
    ].joined(separator: "\n")
  }

  /// Programs whose purpose is driving other apps.
  static let programsThatDriveOtherApps = ["/usr/bin/osascript", "/usr/bin/automator", "/usr/bin/shortcuts"]

  private static func literals(_ paths: [String]) -> String {
    paths.map { "(literal \(quoted($0)))" }.joined(separator: " ")
  }

  private static func subpaths(_ paths: [String]) -> String {
    paths.map { "(subpath \(quoted($0)))" }.joined(separator: " ")
  }

  /// A path as a profile string. The profile language reads backslash and
  /// the double quote specially, and a folder name may hold either.
  static func quoted(_ path: String) -> String {
    "\"\(path.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\""))\""
  }
}
