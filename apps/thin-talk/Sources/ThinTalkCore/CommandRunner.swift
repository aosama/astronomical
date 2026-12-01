import Foundation

/// What running a command gave back.
public struct CommandResult: Equatable, Sendable {
  public let output: String
  /// Nil when the command did not run to an end.
  public let exitCode: Int32?
  public let didTimeOut: Bool

  /// The result as the model reads it.
  public var report: String {
    let shownOutput = output.isEmpty ? "(no output)" : output
    if didTimeOut {
      return "\(shownOutput)\n\n[The command was stopped because it ran past its time limit.]"
    }
    guard let exitCode, exitCode != 0 else { return shownOutput }
    return "\(shownOutput)\n\n[Exit code \(exitCode)]"
  }
}

/// Runs one shell command for a model, in the work folder, inside the
/// sandbox, with a short environment of its own.
public struct CommandRunner: @unchecked Sendable {
  public static let defaultTimeoutSeconds = 120
  public static let maximumTimeoutSeconds = 600
  /// The end of the output is kept, since that is where a program says how
  /// it finished.
  public static let maximumOutputBytes = 15 * 1024

  /// Commands that are stand-ins on a Mac without Apple's developer tools:
  /// running one there opens an install window and prints nothing useful.
  private static let developerToolCommands: Set<String> = [
    "python3", "python", "pip3", "pip", "git", "make", "gcc", "g++", "cc", "c++", "clang", "clang++", "swift", "swiftc", "ld", "lldb",
  ]

  private let homeDirectory: URL
  private let searchPath: String
  private let hasDeveloperTools: @Sendable () -> Bool
  private let offerDeveloperTools: @Sendable () -> Void

  public init(
    homeDirectory: URL,
    searchPath: String,
    hasDeveloperTools: @escaping @Sendable () -> Bool = CommandRunner.developerToolsAreInstalled,
    offerDeveloperTools: @escaping @Sendable () -> Void = CommandRunner.openDeveloperToolsInstaller
  ) {
    self.homeDirectory = homeDirectory
    self.searchPath = searchPath
    self.hasDeveloperTools = hasDeveloperTools
    self.offerDeveloperTools = offerDeveloperTools
  }

  /// Runs the command and waits for it. Blocks its thread, so the caller
  /// keeps it off the main one.
  public func run(
    _ command: String, in workFolder: WorkFolder, timeoutSeconds requestedTimeout: Int?, allowsInternet: Bool,
    stop: CommandStop = CommandStop()
  ) -> CommandResult {
    if Self.needsDeveloperTools(command), !hasDeveloperTools() {
      offerDeveloperTools()
      return CommandResult(
        output:
          "This command needs Apple's command line developer tools, which are not on this Mac yet, so it was not run. A window from macOS offering to install them has been opened. Tell the person to press Install there, wait for it to finish (it can take several minutes), and then ask again.",
        exitCode: nil, didTimeOut: false)
    }
    let temporaryFolderPath = Self.realPath(of: FileManager.default.temporaryDirectory.path)
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/sandbox-exec")
    process.arguments = [
      "-p",
      CommandSandboxProfile.text(
        workFolderPath: Self.realPath(of: workFolder.rootURL.path), temporaryFolderPath: temporaryFolderPath,
        homePath: Self.realPath(of: homeDirectory.path), allowsInternet: allowsInternet),
      "/bin/bash", "-c", command,
    ]
    process.currentDirectoryURL = workFolder.rootURL
    process.environment = environment(temporaryFolderPath: temporaryFolderPath)
    process.standardInput = FileHandle.nullDevice
    let outputPipe = Pipe()
    process.standardOutput = outputPipe
    process.standardError = outputPipe
    do {
      try process.run()
      stop.watch(process)
    } catch {
      return CommandResult(output: "The command could not be started: \(error.localizedDescription)", exitCode: nil, didTimeOut: false)
    }
    let timeoutSeconds = min(max(requestedTimeout ?? Self.defaultTimeoutSeconds, 1), Self.maximumTimeoutSeconds)
    let timeoutFlag = TimeoutFlag()
    let timeoutWork = DispatchWorkItem {
      timeoutFlag.set()
      process.terminate()
      // A program that ignores the polite request is ended outright.
      DispatchQueue.global().asyncAfter(deadline: .now() + 2) { if process.isRunning { kill(process.processIdentifier, SIGKILL) } }
    }
    DispatchQueue.global().asyncAfter(deadline: .now() + .seconds(timeoutSeconds), execute: timeoutWork)
    // Read to the end before waiting: a program that prints more than the
    // pipe holds would otherwise wait forever for someone to read it.
    let outputData = outputPipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    timeoutWork.cancel()
    return CommandResult(
      output: Self.keptOutput(outputData), exitCode: timeoutFlag.isSet ? nil : process.terminationStatus, didTimeOut: timeoutFlag.isSet)
  }

  /// The few variables a program needs. The app's own environment is never
  /// passed on: it can hold keys the person exported for other tools.
  func environment(temporaryFolderPath: String) -> [String: String] {
    [
      "HOME": homeDirectory.path,
      "PATH": searchPath,
      "TMPDIR": temporaryFolderPath,
      "USER": NSUserName(),
      "LOGNAME": NSUserName(),
      "SHELL": "/bin/bash",
      "LANG": "en_US.UTF-8",
      "TERM": "dumb",
    ]
  }

  static func keptOutput(_ outputData: Data) -> String {
    guard outputData.count > maximumOutputBytes else {
      return String(decoding: outputData, as: UTF8.self).trimmingCharacters(in: .newlines)
    }
    let keptText = String(decoding: outputData.suffix(maximumOutputBytes), as: UTF8.self)
    // Start at a line break so the first kept line is whole.
    let wholeLines = keptText.firstIndex(of: "\n").map { String(keptText[keptText.index(after: $0)...]) } ?? keptText
    return "[Earlier output was left out; this is the end of it.]\n" + wholeLines.trimmingCharacters(in: .newlines)
  }

  /// Whether any command in the line is one of the stand-ins. Looked for as
  /// a whole word at the start of each part of the line, so `git status`,
  /// `cd src && python3 main.py` and `VAR=1 make` are all seen.
  static func needsDeveloperTools(_ command: String) -> Bool {
    let lineParts = command.components(separatedBy: CharacterSet(charactersIn: ";|&\n"))
    for linePart in lineParts {
      let words = linePart.split(whereSeparator: \.isWhitespace).map(String.init).drop { $0.contains("=") && !$0.hasPrefix("=") }
      if let firstWord = words.first, developerToolCommands.contains((firstWord as NSString).lastPathComponent) {
        return true
      }
    }
    return false
  }

  public static let developerToolsAreInstalled: @Sendable () -> Bool = {
    let check = Process()
    check.executableURL = URL(fileURLWithPath: "/usr/bin/xcode-select")
    check.arguments = ["-p"]
    check.standardOutput = FileHandle.nullDevice
    check.standardError = FileHandle.nullDevice
    guard (try? check.run()) != nil else { return false }
    check.waitUntilExit()
    return check.terminationStatus == 0
  }

  public static let openDeveloperToolsInstaller: @Sendable () -> Void = {
    let installer = Process()
    installer.executableURL = URL(fileURLWithPath: "/usr/bin/xcode-select")
    installer.arguments = ["--install"]
    installer.standardOutput = FileHandle.nullDevice
    installer.standardError = FileHandle.nullDevice
    try? installer.run()
  }

  /// The person's own search path, as their login shell sets it, so tools
  /// they installed (Homebrew, a Python version manager) are found. An app
  /// started from the Finder is given only the system's short path.
  public static func loginShellSearchPath() -> String {
    let fallbackPath = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    let probe = Process()
    probe.executableURL = URL(fileURLWithPath: "/bin/zsh")
    probe.arguments = ["-lc", "printf %s \"$PATH\""]
    probe.standardInput = FileHandle.nullDevice
    probe.standardError = FileHandle.nullDevice
    let outputPipe = Pipe()
    probe.standardOutput = outputPipe
    guard (try? probe.run()) != nil else { return fallbackPath }
    DispatchQueue.global().asyncAfter(deadline: .now() + 5) { if probe.isRunning { probe.terminate() } }
    let probedPath = String(decoding: outputPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    probe.waitUntilExit()
    return probedPath.contains("/usr/bin") ? probedPath : fallbackPath
  }

  /// The path as the kernel knows it. The sandbox compares real paths, and
  /// the temporary folder is reached through a link (/var to /private/var).
  static func realPath(of path: String) -> String {
    guard let resolvedPointer = realpath(path, nil) else { return path }
    defer { free(resolvedPointer) }
    return String(cString: resolvedPointer)
  }
}

/// Ends a running command from another thread: the person pressed Stop, and
/// a program left running would keep working, and keep the answer waiting,
/// until its time limit.
public final class CommandStop: @unchecked Sendable {
  private let lock = NSLock()
  private var watchedProcess: Process?
  private var wasRequested = false

  public init() {}

  /// Stops the command now, or as soon as it starts.
  public func request() {
    lock.lock()
    wasRequested = true
    let runningProcess = watchedProcess
    lock.unlock()
    runningProcess?.terminate()
  }

  fileprivate func watch(_ process: Process) {
    lock.lock()
    watchedProcess = process
    let wasAlreadyRequested = wasRequested
    lock.unlock()
    if wasAlreadyRequested {
      process.terminate()
    }
  }
}

/// Set from the timer's thread, read from the waiting one.
private final class TimeoutFlag: @unchecked Sendable {
  private let lock = NSLock()
  private var wasSet = false

  func set() {
    lock.lock()
    wasSet = true
    lock.unlock()
  }

  var isSet: Bool {
    lock.lock()
    defer { lock.unlock() }
    return wasSet
  }
}
