import Foundation

/// What running a command gave back.
public struct CommandResult: Equatable, Sendable {
  public let output: String
  /// Nil when the command did not run to an end.
  public let exitCode: Int32?
  public let didTimeOut: Bool

  public init(output: String, exitCode: Int32?, didTimeOut: Bool) {
    self.output = output
    self.exitCode = exitCode
    self.didTimeOut = didTimeOut
  }

  /// Whether the command ended cleanly with exit code 0. The transcript marks
  /// any other ending as failed, so a student sees at a glance that a program
  /// broke, while the model still reads the whole output to fix it.
  public var didSucceed: Bool { exitCode == 0 && !didTimeOut }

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
    handedOverFilePaths: Set<String> = [],
    stop: CommandStop = CommandStop()
  ) -> CommandResult {
    if Self.needsDeveloperTools(command, searchPath: searchPath), !hasDeveloperTools() {
      offerDeveloperTools()
      return CommandResult(
        output:
          "This command needs Apple's command line developer tools, which are not on this Mac yet, so it was not run. A window from macOS offering to install them has been opened. Tell the person to press Install there, wait for it to finish (it can take several minutes), and then ask again.",
        exitCode: nil, didTimeOut: false)
    }
    let temporaryFolderPath = Self.realPath(of: FileManager.default.temporaryDirectory.path)
    let protectedPlaces = ProtectedPlaces(homeDirectory: URL(fileURLWithPath: Self.realPath(of: homeDirectory.path)))
    let resolvedHandedOverPaths = handedOverFilePaths.map { Self.realPath(of: $0) }.sorted()
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/sandbox-exec")
    process.arguments = [
      "-p",
      CommandSandboxProfile.text(
        workFolderPath: Self.realPath(of: workFolder.rootURL.path), temporaryFolderPath: temporaryFolderPath,
        userCacheFolderPath: Self.userCacheFolderPath,
        protectedPaths: protectedPlaces.protectedPaths,
        allowsInternet: allowsInternet,
        restrictedReadPaths: protectedPlaces.personalPaths,
        readableFilePaths: resolvedHandedOverPaths),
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
    // Output is collected as it comes, so a program that prints more than
    // the pipe holds never waits for a reader.
    let outputCollector = OutputCollector(reading: outputPipe.fileHandleForReading)
    let timeoutSeconds = min(max(requestedTimeout ?? Self.defaultTimeoutSeconds, 1), Self.maximumTimeoutSeconds)
    let timeoutFlag = TimeoutFlag()
    let timeoutWork = DispatchWorkItem {
      timeoutFlag.set()
      Self.endProcessTree(of: process)
    }
    DispatchQueue.global().asyncAfter(deadline: .now() + .seconds(timeoutSeconds), execute: timeoutWork)
    process.waitUntilExit()
    timeoutWork.cancel()
    // A program the command left running (a server started with &) keeps
    // the pipe open for as long as it lives. The answer does not wait for
    // it: what came within a moment of the command ending is the output.
    let outputData = outputCollector.collected(waitingAtMost: 1)
    let wasEndedByTheTimer = timeoutFlag.isSet && process.terminationReason == .uncaughtSignal
    return CommandResult(
      output: Self.keptOutput(outputData), exitCode: wasEndedByTheTimer ? nil : process.terminationStatus, didTimeOut: wasEndedByTheTimer)
  }

  /// Ends a command and every program it started. Ending only the shell
  /// left a child that ignored the request running, holding the turn open.
  /// Each gets a polite request first and is ended outright two seconds on.
  static func endProcessTree(of process: Process) {
    let processIDs = [process.processIdentifier] + descendantProcessIDs(of: process.processIdentifier)
    for processID in processIDs {
      kill(processID, SIGTERM)
    }
    DispatchQueue.global().asyncAfter(deadline: .now() + 2) {
      for processID in processIDs {
        kill(processID, SIGKILL)
      }
    }
  }

  /// The children of a process, their children, and so on.
  static func descendantProcessIDs(of parentID: pid_t) -> [pid_t] {
    let listing = Process()
    listing.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
    listing.arguments = ["-P", String(parentID)]
    let listingPipe = Pipe()
    listing.standardOutput = listingPipe
    listing.standardError = FileHandle.nullDevice
    guard (try? listing.run()) != nil else { return [] }
    let listedText = String(decoding: listingPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    listing.waitUntilExit()
    let childIDs = listedText.split(whereSeparator: \.isNewline).compactMap { pid_t($0) }
    return childIDs + childIDs.flatMap { descendantProcessIDs(of: $0) }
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
      // No sample hooks are copied into a new repository; the sandbox does
      // not let hooks be written, and git init would fail trying.
      "GIT_TEMPLATE_DIR": "",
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

  /// Whether the line runs one of Apple's stand-ins. A word counts only
  /// when it is the program of one part of the line and the person's own
  /// search path finds it as the stand-in in `/usr/bin`: a student who
  /// installed Python themselves has a real `python3` earlier on the path,
  /// and refusing it sent them to an installer they did not need.
  public static func needsDeveloperTools(_ command: String, searchPath: String) -> Bool {
    for programName in programNames(in: command) where developerToolCommands.contains(programName) {
      if resolvedProgramPath(programName, searchPath: searchPath) == "/usr/bin/\(programName)" {
        return true
      }
    }
    return false
  }

  /// The program each part of a command line runs: the first word after
  /// `;`, `|`, `&` or a new line, skipping `NAME=value` settings. Text in
  /// quotes is not split, so `echo "a; git b"` runs only `echo`.
  public static func programNames(in command: String) -> [String] {
    var lineParts: [String] = []
    var currentPart = ""
    var openQuote: Character?
    for character in command {
      if let quote = openQuote {
        if character == quote { openQuote = nil }
        currentPart.append(character)
      } else if character == "\"" || character == "'" {
        openQuote = character
        currentPart.append(character)
      } else if ";|&\n".contains(character) {
        lineParts.append(currentPart)
        currentPart = ""
      } else {
        currentPart.append(character)
      }
    }
    lineParts.append(currentPart)
    return lineParts.compactMap { linePart in
      let words = linePart.split(whereSeparator: \.isWhitespace).map(String.init).drop { $0.contains("=") && !$0.hasPrefix("=") }
      return words.first.map { ($0 as NSString).lastPathComponent }
    }
  }

  /// Where the search path finds a program, as the shell would.
  public static func resolvedProgramPath(_ programName: String, searchPath: String) -> String? {
    for searchFolder in searchPath.split(separator: ":") {
      let candidatePath = "\(searchFolder)/\(programName)"
      if FileManager.default.isExecutableFile(atPath: candidatePath) {
        return candidatePath
      }
    }
    return nil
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
    // Printed between markers: a start-up file that prints a greeting would
    // otherwise end up in front of the first folder of the path.
    probe.arguments = ["-lc", "printf 'ASTRO-PATH-START%sASTRO-PATH-END' \"$PATH\""]
    probe.standardInput = FileHandle.nullDevice
    probe.standardError = FileHandle.nullDevice
    let outputPipe = Pipe()
    probe.standardOutput = outputPipe
    guard (try? probe.run()) != nil else { return fallbackPath }
    DispatchQueue.global().asyncAfter(deadline: .now() + 5) { if probe.isRunning { probe.terminate() } }
    let probedOutput = String(decoding: outputPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    probe.waitUntilExit()
    guard let startRange = probedOutput.range(of: "ASTRO-PATH-START"),
      let endRange = probedOutput.range(of: "ASTRO-PATH-END", range: startRange.upperBound..<probedOutput.endIndex)
    else { return fallbackPath }
    let probedPath = String(probedOutput[startRange.upperBound..<endRange.lowerBound])
    return probedPath.contains("/usr/bin") ? probedPath : fallbackPath
  }

  /// The user's own folder for files programs keep to work faster
  /// (compilers, xcrun); writing there is allowed so they work.
  static let userCacheFolderPath: String = {
    var folderPathBytes = [CChar](repeating: 0, count: Int(PATH_MAX))
    let length = confstr(_CS_DARWIN_USER_CACHE_DIR, &folderPathBytes, folderPathBytes.count)
    guard length > 0 else { return realPath(of: FileManager.default.temporaryDirectory.path) }
    let folderPathUTF8 = folderPathBytes.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
    return realPath(of: String(decoding: folderPathUTF8, as: UTF8.self))
  }()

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
    if let runningProcess {
      CommandRunner.endProcessTree(of: runningProcess)
    }
  }

  fileprivate func watch(_ process: Process) {
    lock.lock()
    watchedProcess = process
    let wasAlreadyRequested = wasRequested
    lock.unlock()
    if wasAlreadyRequested {
      CommandRunner.endProcessTree(of: process)
    }
  }
}

/// Gathers a command's output as it arrives, on a dispatch source rather
/// than a blocked thread, so collecting can stop while a background
/// program still holds the pipe open.
private final class OutputCollector: @unchecked Sendable {
  private let fileHandle: FileHandle
  private let lock = NSLock()
  private var collectedData = Data()
  private let reachedTheEnd = DispatchSemaphore(value: 0)

  init(reading fileHandle: FileHandle) {
    self.fileHandle = fileHandle
    fileHandle.readabilityHandler = { [weak self] readableHandle in
      let arrivedData = readableHandle.availableData
      guard let self else { return }
      if arrivedData.isEmpty {
        readableHandle.readabilityHandler = nil
        self.reachedTheEnd.signal()
      } else {
        self.lock.lock()
        self.collectedData.append(arrivedData)
        self.lock.unlock()
      }
    }
  }

  /// Everything gathered, waiting up to `seconds` for the end of output.
  func collected(waitingAtMost seconds: Double) -> Data {
    _ = reachedTheEnd.wait(timeout: .now() + seconds)
    fileHandle.readabilityHandler = nil
    lock.lock()
    defer { lock.unlock() }
    return collectedData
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
