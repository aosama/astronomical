import ThinTalkCore
import XCTest

/// These run real commands under the real sandbox, because the profile is
/// only as good as what macOS does with it.
final class CommandRunnerTests: XCTestCase {
  private var homeDirectory: URL!
  private var workFolder: WorkFolder!

  override func setUpWithError() throws {
    // Under the real home folder: the temporary folder is writable inside
    // the sandbox by design, so it cannot stand in for "outside".
    homeDirectory = FileManager.default.homeDirectoryForCurrentUser
      .appendingPathComponent("Library/Caches/astronomical-command-runner-tests-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: homeDirectory.appendingPathComponent("project"), withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: homeDirectory.appendingPathComponent(".ssh"), withIntermediateDirectories: true)
    try "PRIVATE KEY".write(to: homeDirectory.appendingPathComponent(".ssh/id_test"), atomically: true, encoding: .utf8)
    try "outside".write(to: homeDirectory.appendingPathComponent("outside.txt"), atomically: true, encoding: .utf8)
    workFolder = WorkFolder(rootURL: homeDirectory.appendingPathComponent("project"))
  }

  override func tearDownWithError() throws {
    try FileManager.default.removeItem(at: homeDirectory)
  }

  private func runner(hasDeveloperTools: Bool = true, offered: @escaping @Sendable () -> Void = {}) -> CommandRunner {
    CommandRunner(
      homeDirectory: homeDirectory, searchPath: "/usr/bin:/bin:/usr/sbin:/sbin", hasDeveloperTools: { hasDeveloperTools }, offerDeveloperTools: offered)
  }

  private func run(_ command: String, timeoutSeconds: Int? = 20, allowsInternet: Bool = false) -> CommandResult {
    runner().run(command, in: workFolder, timeoutSeconds: timeoutSeconds, allowsInternet: allowsInternet)
  }

  func test_should_run_in_the_work_folder_and_return_what_was_printed() {
    let result = run("pwd; echo to-standard-error 1>&2")
    XCTAssertEqual(result.exitCode, 0)
    XCTAssertTrue(result.output.hasSuffix("/project\nto-standard-error"), result.output)
    XCTAssertEqual(result.report, result.output)
  }

  func test_should_let_a_command_write_inside_the_work_folder_and_nowhere_else_in_the_home_folder() throws {
    let result = run("echo made > made.txt && echo changed > ../outside.txt; echo new > ../new.txt; echo done")
    XCTAssertTrue(result.output.contains("Operation not permitted"), result.output)
    XCTAssertEqual(try String(contentsOf: workFolder.rootURL.appendingPathComponent("made.txt"), encoding: .utf8), "made\n")
    XCTAssertEqual(try String(contentsOf: homeDirectory.appendingPathComponent("outside.txt"), encoding: .utf8), "outside")
    XCTAssertFalse(FileManager.default.fileExists(atPath: homeDirectory.appendingPathComponent("new.txt").path))
  }

  // MARK: - What students run works

  func test_should_run_python_scripts_and_virtual_environments() {
    XCTAssertEqual(run("printf 'import statistics\\nprint(statistics.mean([1,2,3]))\\n' > s.py && python3 s.py").output, "2")
    let venvResult = run("python3 -m venv .venv && .venv/bin/python -c 'print(7)'", timeoutSeconds: 60)
    XCTAssertEqual(venvResult.output, "7", venvResult.output)
  }

  func test_should_run_git_from_a_new_repository_to_a_commit() {
    let result = run("git init -q repo && cd repo && echo a > f && git add f && git -c user.name=s -c user.email=s@example.org commit -qm first && git log --format=%s")
    XCTAssertEqual(result.output, "first", result.output)
    XCTAssertFalse(FileManager.default.fileExists(atPath: workFolder.rootURL.appendingPathComponent("repo/.git/hooks").path))
  }

  func test_should_build_and_run_a_c_program() {
    XCTAssertEqual(run("printf 'int main(){return 0;}' > h.c && cc h.c -o h && ./h && echo built", timeoutSeconds: 60).output, "built")
  }

  // MARK: - What a command may not do

  func test_should_not_open_a_script_in_another_app() throws {
    try "#!/bin/sh\ntouch \"\(homeDirectory.path)/opened-outside\"\n".write(
      to: workFolder.rootURL.appendingPathComponent("x.command"), atomically: true, encoding: .utf8)
    let result = run("chmod +x x.command && open -g -j x.command; sleep 2; echo done")
    XCTAssertFalse(FileManager.default.fileExists(atPath: homeDirectory.appendingPathComponent("opened-outside").path), result.output)
  }

  func test_should_not_register_a_background_job() throws {
    let jobLabel = "org.astronomical.sandbox-test.\(UUID().uuidString)"
    let jobDefinition = """
      <?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict><key>Label</key><string>\(jobLabel)</string>\
      <key>ProgramArguments</key><array><string>/usr/bin/true</string></array></dict></plist>
      """
    try jobDefinition.write(to: workFolder.rootURL.appendingPathComponent("job.plist"), atomically: true, encoding: .utf8)
    let result = run("launchctl bootstrap gui/$(id -u) job.plist; echo exit=$?")
    let listing = Process()
    listing.executableURL = URL(fileURLWithPath: "/bin/launchctl")
    listing.arguments = ["bootout", "gui/\(getuid())/\(jobLabel)"]
    listing.standardOutput = FileHandle.nullDevice
    listing.standardError = FileHandle.nullDevice
    try listing.run()
    listing.waitUntilExit()
    XCTAssertNotEqual(listing.terminationStatus, 0, "the job was registered: \(result.output)")
    XCTAssertFalse(result.output.hasSuffix("exit=0"), result.output)
  }

  func test_should_not_send_apple_events_or_reach_the_keychain() {
    let appleEvent = run("osascript -e 'tell application \"Finder\" to get name'; echo exit=$?")
    XCTAssertFalse(appleEvent.output.hasSuffix("exit=0"), appleEvent.output)
    let keychain = run("security find-generic-password -s astronomical-sandbox-test >/dev/null 2>&1; security list-keychains; echo exit=$?")
    XCTAssertFalse(keychain.output.contains("login.keychain"), keychain.output)
  }

  func test_should_not_read_or_write_the_apps_own_folders() throws {
    let appFolder = homeDirectory.appendingPathComponent(".astronomical-dev", isDirectory: true)
    try FileManager.default.createDirectory(at: appFolder, withIntermediateDirectories: true)
    try "settings".write(to: appFolder.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
    let result = run("cat ../.astronomical-dev/config.json; echo changed > ../.astronomical-dev/config.json")
    XCTAssertFalse(result.output.contains("settings"), result.output)
    XCTAssertEqual(try String(contentsOf: appFolder.appendingPathComponent("config.json"), encoding: .utf8), "settings")
  }

  func test_should_not_write_git_hooks_or_envrc_even_in_the_work_folder() {
    _ = run("mkdir -p r/.git && mkdir r/.git/hooks; echo x > r/.git/hooks/pre-commit; echo x > .envrc")
    XCTAssertFalse(FileManager.default.fileExists(atPath: workFolder.rootURL.appendingPathComponent("r/.git/hooks/pre-commit").path))
    XCTAssertFalse(FileManager.default.fileExists(atPath: workFolder.rootURL.appendingPathComponent(".envrc").path))
  }

  func test_should_not_write_git_hooks_or_envrc_spelled_with_other_capitals() {
    _ = run("mkdir -p r/.git/hooks; echo x > r/.GIT/Hooks/pre-commit; echo x > .EnvRC")
    XCTAssertFalse(FileManager.default.fileExists(atPath: workFolder.rootURL.appendingPathComponent("r/.git/hooks/pre-commit").path))
    XCTAssertFalse(FileManager.default.fileExists(atPath: workFolder.rootURL.appendingPathComponent(".envrc").path))
  }

  func test_should_let_a_command_read_ordinary_files_but_not_where_keys_are_kept() {
    XCTAssertEqual(run("cat ../outside.txt").output, "outside")
    let keyRead = run("cat ../.ssh/id_test; ls ../.ssh")
    XCTAssertFalse(keyRead.output.contains("PRIVATE KEY"), keyRead.output)
    XCTAssertTrue(keyRead.output.contains("Operation not permitted"), keyRead.output)
  }

  func test_should_block_reading_personal_folders_except_work_folder_and_handed_over_files() throws {
    let nestedWorkURL = homeDirectory.appendingPathComponent("Documents/Astronomical/work", isDirectory: true)
    let otherDocURL = homeDirectory.appendingPathComponent("Documents/private.txt")
    let sharedDocURL = homeDirectory.appendingPathComponent("Documents/shared.txt")
    let desktopFileURL = homeDirectory.appendingPathComponent("Desktop/secret.txt")
    try FileManager.default.createDirectory(at: nestedWorkURL, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: desktopFileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    try "INSIDE_WORK".write(to: nestedWorkURL.appendingPathComponent("ok.txt"), atomically: true, encoding: .utf8)
    try "PRIVATE_DOC".write(to: otherDocURL, atomically: true, encoding: .utf8)
    try "SHARED_DOC".write(to: sharedDocURL, atomically: true, encoding: .utf8)
    try "DESKTOP_SECRET".write(to: desktopFileURL, atomically: true, encoding: .utf8)

    let nestedWork = WorkFolder(rootURL: nestedWorkURL)
    let okResult = runner().run(
      "cat ok.txt && cat \"\(sharedDocURL.path)\"", in: nestedWork, timeoutSeconds: 20, allowsInternet: false,
      handedOverFilePaths: [sharedDocURL.path])
    XCTAssertEqual(okResult.exitCode, 0, okResult.output)
    XCTAssertTrue(okResult.output.contains("INSIDE_WORK"), okResult.output)
    XCTAssertTrue(okResult.output.contains("SHARED_DOC"), okResult.output)

    let blockedDoc = runner().run("cat \"\(otherDocURL.path)\"", in: nestedWork, timeoutSeconds: 20, allowsInternet: false)
    XCTAssertFalse(blockedDoc.output.contains("PRIVATE_DOC"), blockedDoc.output)
    XCTAssertTrue(blockedDoc.output.contains("Operation not permitted"), blockedDoc.output)

    let blockedDesktop = runner().run("cat \"\(desktopFileURL.path)\"", in: nestedWork, timeoutSeconds: 20, allowsInternet: false)
    XCTAssertFalse(blockedDesktop.output.contains("DESKTOP_SECRET"), blockedDesktop.output)
    XCTAssertTrue(blockedDesktop.output.contains("Operation not permitted"), blockedDesktop.output)

    let blockedList = runner().run("ls \"\(homeDirectory.appendingPathComponent("Documents").path)\"", in: nestedWork, timeoutSeconds: 20, allowsInternet: false)
    XCTAssertTrue(blockedList.output.contains("Operation not permitted"), blockedList.output)
  }

  func test_should_keep_a_command_off_the_internet_unless_it_was_allowed() {
    let blocked = run("/usr/bin/curl -sS -m 5 -o /dev/null https://example.com; echo curl-exit=$?")
    XCTAssertFalse(blocked.output.contains("curl-exit=0"), blocked.output)
  }

  func test_should_reach_the_internet_over_https_when_the_person_allowed_it() {
    let result = run(
      "/usr/bin/curl -sS -m 15 -o /dev/null -w '%{http_code}' https://example.com; echo; python3 -c \"import urllib.request; print(urllib.request.urlopen('https://example.com', timeout=15).status)\"",
      timeoutSeconds: 40, allowsInternet: true)
    XCTAssertEqual(result.output, "200\n200", result.output)
    let keychain = run("security list-keychains; echo exit=$?", allowsInternet: true)
    XCTAssertFalse(keychain.output.contains("login.keychain"), "the keychain stays closed with the internet on: \(keychain.output)")
  }

  func test_should_let_a_command_talk_to_a_server_it_started_on_this_mac() {
    let result = run(
      "(printf 'HTTP/1.0 200 OK\\r\\n\\r\\nlocal-ok' | /usr/bin/nc -l 127.0.0.1 48231 >/dev/null &) ; sleep 1; /usr/bin/curl -sS -m 5 http://127.0.0.1:48231/")
    XCTAssertTrue(result.output.contains("local-ok"), result.output)
  }

  func test_should_give_a_command_a_short_environment_of_its_own() {
    setenv("ASTRONOMICAL_TEST_SECRET", "do-not-leak", 1)
    defer { unsetenv("ASTRONOMICAL_TEST_SECRET") }
    let result = run("env")
    XCTAssertFalse(result.output.contains("do-not-leak"), result.output)
    XCTAssertTrue(result.output.contains("HOME=\(homeDirectory.path)"), result.output)
    XCTAssertTrue(result.output.contains("PATH=/usr/bin:/bin:/usr/sbin:/sbin"), result.output)
  }

  func test_should_report_a_failing_exit_code_and_say_so_to_the_model() {
    let result = run("echo before; exit 3")
    XCTAssertEqual(result.exitCode, 3)
    XCTAssertEqual(result.report, "before\n\n[Exit code 3]")
    XCTAssertEqual(run("true").report, "(no output)")
  }

  func test_should_count_only_a_clean_exit_as_success() {
    XCTAssertTrue(CommandResult(output: "", exitCode: 0, didTimeOut: false).didSucceed)
    XCTAssertFalse(CommandResult(output: "", exitCode: 1, didTimeOut: false).didSucceed, "a non-zero exit failed")
    XCTAssertFalse(CommandResult(output: "", exitCode: nil, didTimeOut: true).didSucceed, "a timed-out command failed")
    XCTAssertFalse(CommandResult(output: "could not start", exitCode: nil, didTimeOut: false).didSucceed, "a command that never ran failed")
  }

  func test_should_stop_a_command_that_runs_past_its_time_limit() {
    let startedAt = Date()
    let result = run("echo started; sleep 30; echo never", timeoutSeconds: 1)
    XCTAssertTrue(result.didTimeOut)
    XCTAssertNil(result.exitCode)
    XCTAssertTrue(result.report.contains("started") && result.report.contains("past its time limit"), result.report)
    XCTAssertFalse(result.output.contains("never"))
    XCTAssertLessThan(Date().timeIntervalSince(startedAt), 10)
  }

  func test_should_end_a_running_command_when_the_person_stops_it() {
    let stop = CommandStop()
    DispatchQueue.global().asyncAfter(deadline: .now() + 0.5) { stop.request() }
    let startedAt = Date()
    let result = runner().run("echo started; sleep 30; echo never", in: workFolder, timeoutSeconds: 60, allowsInternet: false, stop: stop)
    XCTAssertLessThan(Date().timeIntervalSince(startedAt), 10)
    XCTAssertFalse(result.output.contains("never"))
    let stoppedBeforeStarting = CommandStop()
    stoppedBeforeStarting.request()
    XCTAssertFalse(runner().run("sleep 30; echo never", in: workFolder, timeoutSeconds: 60, allowsInternet: false, stop: stoppedBeforeStarting).output.contains("never"))
  }

  func test_should_answer_when_the_command_ends_even_if_it_left_a_program_running() {
    let startedAt = Date()
    let result = run("(sleep 30 &) ; echo finished", timeoutSeconds: 60)
    XCTAssertEqual(result.output, "finished")
    XCTAssertEqual(result.exitCode, 0)
    XCTAssertLessThan(Date().timeIntervalSince(startedAt), 10, "a background program does not hold the answer")
  }

  func test_should_end_a_child_that_ignores_the_polite_request_when_time_runs_out() {
    let startedAt = Date()
    let result = run("bash -c 'trap \"\" TERM; while true; do sleep 1; done'", timeoutSeconds: 1)
    XCTAssertTrue(result.didTimeOut)
    XCTAssertLessThan(Date().timeIntervalSince(startedAt), 10)
  }

  func test_should_keep_only_the_end_of_very_long_output() {
    let result = run("for i in $(seq 1 5000); do echo \"line $i\"; done")
    XCTAssertTrue(result.output.hasPrefix("[Earlier output was left out; this is the end of it.]\nline "), String(result.output.prefix(80)))
    XCTAssertTrue(result.output.hasSuffix("line 5000"))
    XCTAssertLessThanOrEqual(result.output.utf8.count, CommandRunner.maximumOutputBytes + 100)
  }

  func test_should_offer_apples_developer_tools_instead_of_running_a_stand_in() {
    let offerCount = OfferCount()
    let result = runner(hasDeveloperTools: false, offered: { offerCount.add() })
      .run("cd src && python3 main.py", in: workFolder, timeoutSeconds: 5, allowsInternet: false)
    XCTAssertEqual(offerCount.value, 1)
    XCTAssertNil(result.exitCode)
    XCTAssertTrue(result.report.contains("press Install"), result.report)
    let plain = runner(hasDeveloperTools: false, offered: { offerCount.add() }).run("echo fine", in: workFolder, timeoutSeconds: 5, allowsInternet: false)
    XCTAssertEqual(plain.output, "fine")
    XCTAssertEqual(offerCount.value, 1, "a command that needs no developer tools still runs")
  }

  func test_should_run_a_python_the_student_installed_even_without_apples_tools() throws {
    let ownToolsFolder = homeDirectory.appendingPathComponent("own-bin", isDirectory: true)
    try FileManager.default.createDirectory(at: ownToolsFolder, withIntermediateDirectories: true)
    let ownPython = ownToolsFolder.appendingPathComponent("python3")
    try "#!/bin/sh\necho own-python\n".write(to: ownPython, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: ownPython.path)
    let offerCount = OfferCount()
    let ownPathRunner = CommandRunner(
      homeDirectory: homeDirectory, searchPath: "\(ownToolsFolder.path):/usr/bin:/bin", hasDeveloperTools: { false },
      offerDeveloperTools: { offerCount.add() })
    let result = ownPathRunner.run("python3 main.py", in: workFolder, timeoutSeconds: 10, allowsInternet: false)
    XCTAssertEqual(result.output, "own-python")
    XCTAssertEqual(offerCount.value, 0)
  }

  func test_should_find_the_program_of_each_part_of_a_line_but_not_words_in_quotes() {
    XCTAssertEqual(CommandRunner.programNames(in: "cd src && VAR=1 python3 main.py | sort"), ["cd", "python3", "sort"])
    XCTAssertEqual(CommandRunner.programNames(in: #"echo "a; git b" 'c | make'"#), ["echo"])
    XCTAssertEqual(CommandRunner.programNames(in: "/usr/bin/git status"), ["git"])
    XCTAssertFalse(CommandRunner.needsDeveloperTools(#"echo "git is great""#, searchPath: "/usr/bin:/bin"))
    XCTAssertTrue(CommandRunner.needsDeveloperTools("ls; git status", searchPath: "/usr/bin:/bin"))
  }

  func test_should_quote_a_folder_name_that_holds_a_quote_or_a_backslash() {
    let profile = CommandSandboxProfile.text(
      workFolderPath: "/Users/x/my \"big\" proj\\ect", temporaryFolderPath: "/private/tmp/t", userCacheFolderPath: "/private/var/c",
      protectedPaths: ["/Users/x/.ssh"], allowsInternet: true)
    XCTAssertTrue(profile.contains(#"(subpath "/Users/x/my \"big\" proj\\ect")"#), profile)
    XCTAssertTrue(profile.contains("(deny default)"))
    XCTAssertTrue(profile.contains("(allow network-outbound)\n"), "the internet is allowed only when asked for")
    XCTAssertTrue(profile.contains(#"(deny file-read* (subpath "/Users/x/.ssh"))"#))
  }
}

private final class OfferCount: @unchecked Sendable {
  private let lock = NSLock()
  private var count = 0
  func add() {
    lock.lock()
    count += 1
    lock.unlock()
  }
  var value: Int {
    lock.lock()
    defer { lock.unlock() }
    return count
  }
}
