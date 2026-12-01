import ThinTalkCore
import XCTest

final class WorkFolderToolPolicyTests: XCTestCase {
  private let workFolder = WorkFolder(rootURL: URL(fileURLWithPath: "/Users/student/essay"))
  private let homeDirectory = URL(fileURLWithPath: "/Users/student")

  private func place(_ path: String) -> WorkFolder.Location { workFolder.location(of: path, homeDirectory: homeDirectory) }

  private func asks(_ toolCall: WorkFolderToolCall, in policy: WorkFolderToolPolicy = WorkFolderToolPolicy()) -> String? {
    if case .ask(_, let subject) = policy.decision(for: toolCall, conversationID: "c1") { return subject }
    return nil
  }

  func test_should_let_looking_and_ordinary_changes_inside_the_folder_go_ahead() {
    XCTAssertNil(asks(.look(place("notes.txt"))))
    XCTAssertNil(asks(.change(place("src/main.py"))))
  }

  func test_should_ask_for_anything_outside_the_folder_naming_the_path() {
    XCTAssertEqual(asks(.look(place("~/Desktop/other.txt"))), "~/Desktop/other.txt")
    XCTAssertEqual(asks(.change(place("../neighbour/file.txt"))), "~/neighbour/file.txt")
  }

  func test_should_ask_before_changing_a_file_that_runs_by_itself_but_not_before_reading_it() {
    XCTAssertEqual(asks(.change(place(".git/hooks/pre-commit"))), ".git/hooks/pre-commit")
    XCTAssertNil(asks(.look(place(".git/config"))))
  }

  func test_should_ask_before_a_command_until_commands_are_allowed_for_that_conversation() {
    var policy = WorkFolderToolPolicy()
    XCTAssertEqual(asks(.runCommand("python3 main.py"), in: policy), "python3 main.py")
    policy.allowInConversation(.runCommand("python3 main.py"), conversationID: "c1")
    XCTAssertNil(asks(.runCommand("python3 main.py"), in: policy))
    XCTAssertNil(asks(.runCommand("git status"), in: policy), "the allowance covers every command, not one")
    XCTAssertEqual(policy.decision(for: .runCommand("python3 main.py"), conversationID: "c2"), .ask(question: "Let Astro run this command?", subject: "python3 main.py"))
  }

  func test_should_ask_once_a_conversation_before_opening_web_pages() throws {
    var policy = WorkFolderToolPolicy()
    let firstPage = try XCTUnwrap(URL(string: "https://example.org/a"))
    let secondPage = try XCTUnwrap(URL(string: "https://example.org/b"))
    XCTAssertEqual(asks(.openWebPage(firstPage), in: policy), "https://example.org/a")
    policy.allowInConversation(.openWebPage(firstPage), conversationID: "c1")
    XCTAssertNil(asks(.openWebPage(secondPage), in: policy))
  }
}

final class WebPageTextTests: XCTestCase {
  func test_should_keep_a_pages_words_and_drop_its_markup_scripts_and_styling() {
    let html = """
      <html><head><title>Hamlet &amp; Ophelia</title><style>p { color: red }</style></head>
      <body><script>track("x")</script><h1>Act&nbsp;I</h1><p>To be, or <b>not</b> to be.</p>
      <!-- hidden --><ul><li>First</li><li>Second &#8212; third &#x263A;</li></ul></body></html>
      """
    XCTAssertEqual(WebPageText.readableText(fromHTML: html), "# Hamlet & Ophelia\n\nAct I\n\nTo be, or not to be.\n\nFirst\n\nSecond — third ☺")
  }

  func test_should_say_so_when_a_page_has_no_words_of_its_own() {
    XCTAssertTrue(WebPageText.readableText(fromHTML: "<html><body><script>render()</script></body></html>").contains("no readable text"))
  }

  func test_should_cut_a_very_long_page_and_say_it_is_the_beginning() {
    let longPage = "<p>" + String(repeating: "word ", count: 6000) + "</p>"
    let pageText = WebPageText.readableText(fromHTML: longPage)
    XCTAssertTrue(pageText.hasSuffix("[The page is longer; this is its beginning.]"))
    XCTAssertLessThanOrEqual(pageText.utf8.count, WebPageText.maximumReturnedBytes + 60)
    XCTAssertEqual(WebPageText.cut("short"), "short")
  }

  func test_should_leave_an_unknown_entity_as_it_was_written() {
    XCTAssertEqual(WebPageText.readableText(fromHTML: "<p>R&D &unknown; &#xZZ;</p>"), "R&D &unknown; &#xZZ;")
  }
}

final class WorkFolderStoreTests: XCTestCase {
  private var directory: URL!
  private var store: WorkFolderStore!

  override func setUpWithError() throws {
    directory = FileManager.default.temporaryDirectory.appendingPathComponent("work-folder-store-\(UUID().uuidString)", isDirectory: true)
    store = WorkFolderStore(directory: directory)
  }

  override func tearDownWithError() throws {
    try? FileManager.default.removeItem(at: directory)
  }

  func test_should_give_a_conversation_its_own_folder_until_one_is_chosen() throws {
    XCTAssertEqual(store.setting(for: "abc-123"), WorkFolderStore.Setting())
    let ownFolder = try store.workFolder(for: "abc-123")
    XCTAssertTrue(ownFolder.rootURL.path.hasSuffix("/work/abc-123"))
    XCTAssertTrue(FileManager.default.fileExists(atPath: ownFolder.rootURL.path))
  }

  func test_should_remember_a_chosen_folder_and_the_internet_choice_across_instances() throws {
    let chosenFolder = directory.appendingPathComponent("chosen", isDirectory: true)
    try FileManager.default.createDirectory(at: chosenFolder, withIntermediateDirectories: true)
    try store.update("c1") { $0.chosenFolderPath = chosenFolder.path }
    try store.update("c1") { $0.commandsMayUseInternet = true }
    let reopenedStore = WorkFolderStore(directory: directory)
    XCTAssertEqual(reopenedStore.setting(for: "c1"), WorkFolderStore.Setting(chosenFolderPath: chosenFolder.path, commandsMayUseInternet: true))
    XCTAssertEqual(try reopenedStore.workFolder(for: "c1"), WorkFolder(rootURL: chosenFolder))
    XCTAssertEqual(reopenedStore.setting(for: "c2"), WorkFolderStore.Setting())
  }

  func test_should_keep_always_allow_across_instances_and_load_a_file_written_before_it_existed() throws {
    try store.update("c1") { $0.commandsRunWithoutAsking = true }
    XCTAssertTrue(WorkFolderStore(directory: directory).setting(for: "c1").commandsRunWithoutAsking)
    try #"{"old": {"commandsMayUseInternet": true}}"#.write(
      to: directory.appendingPathComponent("work-folders.json"), atomically: true, encoding: .utf8)
    XCTAssertEqual(WorkFolderStore(directory: directory).setting(for: "old"), WorkFolderStore.Setting(commandsMayUseInternet: true))
  }

  func test_should_say_a_chosen_folder_is_gone_instead_of_recreating_it() throws {
    try store.update("c1") { $0.chosenFolderPath = directory.appendingPathComponent("moved-away").path }
    XCTAssertThrowsError(try store.workFolder(for: "c1")) {
      XCTAssertTrue(($0 as? WorkFolderToolError)?.message.contains("no longer there") == true)
    }
  }

  func test_should_never_let_a_conversation_id_step_out_of_the_folder() throws {
    let ownFolder = try store.workFolder(for: "../../etc/passwd")
    XCTAssertTrue(ownFolder.rootURL.path.hasSuffix("/work/etcpasswd"))
    XCTAssertTrue(try store.workFolder(for: "///").rootURL.path.hasSuffix("/work/conversation"))
  }
}
