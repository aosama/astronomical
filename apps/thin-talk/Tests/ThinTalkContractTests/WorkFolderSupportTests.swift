import ThinTalkCore
import XCTest

final class WorkFolderToolPolicyTests: XCTestCase {
  private let workFolder = WorkFolder(rootURL: URL(fileURLWithPath: "/Users/student/essay"))
  private let homeDirectory = URL(fileURLWithPath: "/Users/student")

  private func place(_ path: String) -> WorkFolder.Location { workFolder.location(of: path, homeDirectory: homeDirectory) }

  private func reason(_ subject: WorkFolderApprovalSubject, stoppedAsking: Bool = false) -> WorkFolderApprovalReason? {
    if case .ask(let askedReason, _) = WorkFolderToolPolicy.decision(for: subject, stoppedAsking: stoppedAsking) { return askedReason }
    return nil
  }

  func test_should_let_looking_and_ordinary_changes_inside_the_folder_go_ahead() {
    XCTAssertNil(reason(.look(place("notes.txt"))))
    XCTAssertNil(reason(.change(place("src/main.py"))))
  }

  func test_should_ask_before_commands_web_pages_and_reading_outside_the_folder() throws {
    XCTAssertEqual(reason(.runCommand("python3 main.py")), .runCommand)
    XCTAssertEqual(reason(.openWebPage(try XCTUnwrap(URL(string: "https://example.org/a")))), .openWebPage)
    XCTAssertEqual(reason(.look(place("~/Desktop/other.txt"))), .readOutsideTheFolder)
  }

  func test_should_stop_asking_about_commands_pages_and_outside_reads_once_the_conversation_says_so() throws {
    for subject in [
      WorkFolderApprovalSubject.runCommand("python3 main.py"), .openWebPage(try XCTUnwrap(URL(string: "https://example.org"))),
      .look(place("~/Desktop/other.txt")),
    ] {
      XCTAssertNil(reason(subject, stoppedAsking: true), "\(subject)")
    }
  }

  func test_should_always_ask_before_changing_anything_outside_the_folder_or_that_runs_by_itself() {
    XCTAssertEqual(reason(.change(place("../neighbour/file.txt")), stoppedAsking: true), .changeOutsideTheFolder)
    XCTAssertEqual(reason(.change(place("~/Library/LaunchAgents/x.plist")), stoppedAsking: true), .changeOutsideTheFolder)
    XCTAssertEqual(reason(.change(place(".git/hooks/pre-commit")), stoppedAsking: true), .changeSelfRunningFile)
    XCTAssertEqual(reason(.change(place("sub/.ZSHRC")), stoppedAsking: true), .changeSelfRunningFile, "case does not matter on a Mac")
    XCTAssertNil(reason(.look(place(".git/config")), stoppedAsking: true), "reading a self-running file is harmless")
  }

  func test_should_always_ask_about_protected_places_including_the_apps_own_settings() {
    XCTAssertEqual(reason(.look(place("~/.ssh/id_ed25519")), stoppedAsking: true), .readProtectedPlace)
    XCTAssertEqual(reason(.look(place("~/.astronomical/thin-talk/work-folders.json")), stoppedAsking: true), .readProtectedPlace)
    XCTAssertEqual(reason(.change(place("~/.astronomical-dev/thin-talk/work-folders.json")), stoppedAsking: true), .changeProtectedPlace)
  }

  func test_should_read_a_handed_over_file_without_asking_even_in_a_protected_place() {
    let essay = place("~/Documents/English/essay.docx")
    let pickedKey = place("~/.ssh/config")
    let handedOver: Set<String> = [essay.fileURL.path, pickedKey.fileURL.path]
    XCTAssertEqual(WorkFolderToolPolicy.decision(for: .look(essay), handedOverFilePaths: handedOver), .goAhead)
    XCTAssertEqual(WorkFolderToolPolicy.decision(for: .look(pickedKey), handedOverFilePaths: handedOver), .goAhead)
    XCTAssertEqual(reason(.look(place("~/Documents/English/notes.docx"))), .readOutsideTheFolder, "only the picked file")
  }

  func test_should_still_ask_before_changing_a_handed_over_file_outside_the_folder() {
    let essay = place("~/Documents/English/essay.docx")
    let decision = WorkFolderToolPolicy.decision(
      for: .change(essay), stoppedAsking: true, handedOverFilePaths: [essay.fileURL.path])
    XCTAssertEqual(decision, .ask(.changeOutsideTheFolder, subject: essay.displayedPath))
  }

  func test_should_not_let_a_link_swapped_in_at_a_handed_over_path_inherit_the_permission() throws {
    let scratchFolder = FileManager.default.temporaryDirectory.appendingPathComponent("handed-over-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: scratchFolder) }
    try FileManager.default.createDirectory(at: scratchFolder, withIntermediateDirectories: true)
    let essayURL = scratchFolder.appendingPathComponent("essay.txt")
    let elsewhereURL = scratchFolder.appendingPathComponent("elsewhere.txt")
    try Data("essay".utf8).write(to: essayURL)
    try Data("elsewhere".utf8).write(to: elsewhereURL)
    let pickedPath = workFolder.location(of: essayURL.path, homeDirectory: homeDirectory).fileURL.path
    try FileManager.default.removeItem(at: essayURL)
    try FileManager.default.createSymbolicLink(at: essayURL, withDestinationURL: elsewhereURL)
    let swappedIn = workFolder.location(of: essayURL.path, homeDirectory: homeDirectory)
    XCTAssertEqual(
      WorkFolderToolPolicy.decision(for: .look(swappedIn), handedOverFilePaths: [pickedPath]),
      .ask(.readOutsideTheFolder, subject: swappedIn.displayedPath))
  }

  func test_should_not_mistake_a_neighbour_of_a_protected_folder_for_one() {
    XCTAssertFalse(place("~/.sshconfig-notes.txt").isProtected)
    XCTAssertFalse(place("~/Library/KeychainsBackupNotes.txt").isProtected)
    XCTAssertTrue(place("~/.ssh").isProtected)
    XCTAssertTrue(place("~/.SSH/id_rsa").isProtected, "case does not matter on a Mac")
  }

  func test_should_word_every_reason_and_never_offer_stop_asking_where_it_always_asks() {
    for askedReason in [
      WorkFolderApprovalReason.readProtectedPlace, .readOutsideTheFolder, .changeProtectedPlace, .changeOutsideTheFolder,
      .changeSelfRunningFile, .runCommand, .openWebPage,
    ] {
      XCTAssertTrue(WorkFolderSheetWording.question(for: askedReason).hasSuffix("?"))
      XCTAssertFalse(WorkFolderSheetWording.consequence(for: askedReason).isEmpty)
    }
    XCTAssertTrue(WorkFolderSheetWording.consequence(for: .openWebPage).contains("whole address"))
    XCTAssertTrue(WorkFolderToolPolicy.alwaysAsks(.change(place("../x.txt"))))
    XCTAssertFalse(WorkFolderToolPolicy.alwaysAsks(.runCommand("ls")))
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

  func test_should_reduce_a_large_page_of_unclosed_script_tags_quickly() {
    let hostilePage = String(repeating: "<script>x ", count: 20_000) + "<p>end</p>"
    let startedAt = Date()
    let pageText = WebPageText.readableText(fromHTML: "<p>start</p>" + hostilePage)
    XCTAssertLessThan(Date().timeIntervalSince(startedAt), 2, "no search from every opening to the end of the page")
    XCTAssertEqual(pageText, "start", "an opening with no closing takes the rest of the page")
  }

  func test_should_read_text_json_and_html_answers_and_refuse_other_kinds() throws {
    XCTAssertEqual(try WebPageFetcher.readableText(of: Data("plain words".utf8), contentType: "text/plain; charset=utf-8"), "plain words")
    XCTAssertEqual(try WebPageFetcher.readableText(of: Data(#"{"a":1}"#.utf8), contentType: "application/json"), #"{"a":1}"#)
    XCTAssertEqual(try WebPageFetcher.readableText(of: Data("<html><p>Hi</p></html>".utf8), contentType: ""), "Hi")
    XCTAssertThrowsError(try WebPageFetcher.readableText(of: Data([0xFF, 0xD8]), contentType: "image/jpeg")) {
      XCTAssertTrue(($0 as? WorkFolderToolError)?.message.contains("image/jpeg") == true)
    }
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
    store = WorkFolderStore(directory: directory, newFoldersDirectory: directory.appendingPathComponent("Documents/Astronomical"))
  }

  override func tearDownWithError() throws {
    try? FileManager.default.removeItem(at: directory)
  }

  func test_should_give_a_folderless_conversation_a_visible_folder_named_by_when_it_was_first_needed() throws {
    XCTAssertEqual(store.setting(for: "abc-123"), WorkFolderStore.Setting())
    let firstUse = Date(timeIntervalSince1970: 1_796_000_000)
    let newFolder = try store.workFolder(for: "abc-123", now: firstUse)
    XCTAssertEqual(newFolder.rootURL.deletingLastPathComponent().lastPathComponent, "Astronomical")
    XCTAssertEqual(newFolder.rootURL.lastPathComponent, WorkFolderStore.newFolderName(at: firstUse))
    XCTAssertTrue(newFolder.rootURL.lastPathComponent.hasPrefix("Astro 20"))
    XCTAssertFalse(newFolder.rootURL.lastPathComponent.contains(":"), "the Finder shows a colon as a slash")
    XCTAssertEqual(store.setting(for: "abc-123").chosenFolderPath, newFolder.rootURL.path, "it becomes the conversation's folder")
    XCTAssertEqual(try store.workFolder(for: "abc-123", now: firstUse.addingTimeInterval(3600)), newFolder, "and stays it")
  }

  func test_should_not_take_over_another_conversations_folder_made_the_same_minute() throws {
    let sameMinute = Date(timeIntervalSince1970: 1_796_000_000)
    let firstFolder = try store.workFolder(for: "c1", now: sameMinute)
    let secondFolder = try store.workFolder(for: "c2", now: sameMinute)
    XCTAssertNotEqual(firstFolder, secondFolder)
    XCTAssertEqual(secondFolder.rootURL.lastPathComponent, "\(firstFolder.rootURL.lastPathComponent) 2")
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
    try store.update("c1") { $0.actsWithoutAsking = true }
    XCTAssertTrue(WorkFolderStore(directory: directory).setting(for: "c1").actsWithoutAsking)
    try #"{"old": {"commandsMayUseInternet": true}}"#.write(
      to: directory.appendingPathComponent("work-folders.json"), atomically: true, encoding: .utf8)
    XCTAssertEqual(WorkFolderStore(directory: directory).setting(for: "old"), WorkFolderStore.Setting(commandsMayUseInternet: true))
  }

  func test_should_set_an_unreadable_settings_file_aside_instead_of_overwriting_it() throws {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let settingsFile = directory.appendingPathComponent("work-folders.json")
    try #"{"c1": {"chosenFolderPath": "/x""#.write(to: settingsFile, atomically: true, encoding: .utf8)
    XCTAssertEqual(store.setting(for: "c1"), WorkFolderStore.Setting())
    let setAsideFiles = try FileManager.default.contentsOfDirectory(atPath: directory.path).filter { $0.hasPrefix("work-folders.unreadable-") }
    XCTAssertEqual(setAsideFiles.count, 1)
    XCTAssertEqual(
      try String(contentsOf: directory.appendingPathComponent(setAsideFiles[0]), encoding: .utf8), #"{"c1": {"chosenFolderPath": "/x""#)
  }

  func test_should_keep_handed_over_files_with_their_own_conversation_across_instances() throws {
    try store.handOver(resolvedFilePath: "/Users/student/essay.docx", to: "c1")
    try store.handOver(resolvedFilePath: "/Users/student/brief.pdf", to: "c1")
    let reopenedStore = WorkFolderStore(directory: directory)
    XCTAssertEqual(reopenedStore.setting(for: "c1").handedOverFilePaths, ["/Users/student/essay.docx", "/Users/student/brief.pdf"])
    XCTAssertEqual(reopenedStore.setting(for: "c2").handedOverFilePaths, [])
  }

  func test_should_forget_the_oldest_of_fifty_one_handed_over_files_and_renew_a_repeated_pick() throws {
    for fileNumber in 1...WorkFolderStore.maximumHandedOverFiles + 1 {
      try store.handOver(resolvedFilePath: "/picked/\(fileNumber).txt", to: "c1")
    }
    var handedOverFilePaths = store.setting(for: "c1").handedOverFilePaths
    XCTAssertEqual(handedOverFilePaths.count, WorkFolderStore.maximumHandedOverFiles)
    XCTAssertEqual(handedOverFilePaths.first, "/picked/2.txt")
    try store.handOver(resolvedFilePath: "/picked/2.txt", to: "c1")
    handedOverFilePaths = store.setting(for: "c1").handedOverFilePaths
    XCTAssertEqual(handedOverFilePaths.count, WorkFolderStore.maximumHandedOverFiles, "a repeated pick is not counted twice")
    XCTAssertEqual(handedOverFilePaths.last, "/picked/2.txt")
  }

  func test_should_say_a_chosen_folder_is_gone_instead_of_recreating_it() throws {
    try store.update("c1") { $0.chosenFolderPath = directory.appendingPathComponent("moved-away").path }
    XCTAssertThrowsError(try store.workFolder(for: "c1")) {
      XCTAssertTrue(($0 as? WorkFolderToolError)?.message.contains("no longer there") == true)
    }
  }

}
