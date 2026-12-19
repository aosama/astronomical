import AppKit
import ThinTalkCore
import XCTest

@testable import ThinTalkCanvas

final class WorkFolderToolRequestTests: XCTestCase {
  private let workFolder = WorkFolder(rootURL: URL(fileURLWithPath: "/Users/student/essay"))
  private let homeDirectory = URL(fileURLWithPath: "/Users/student")

  private func request(_ toolName: String, _ arguments: [String: Any]) throws -> WorkFolderToolRequest {
    try WorkFolderToolRequest(toolName: toolName, arguments: arguments, workFolder: workFolder, homeDirectory: homeDirectory)
  }

  private func refusal(_ toolName: String, _ arguments: [String: Any]) -> String? {
    do {
      _ = try request(toolName, arguments)
      return nil
    } catch {
      return (error as? WorkFolderToolError)?.message
    }
  }

  func test_should_know_every_tool_the_page_offers_and_no_other() throws {
    let webSource = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
      .appendingPathComponent("web/src/workfolder/WorkFolderTools.ts")
    let toolSource = try String(contentsOf: webSource, encoding: .utf8)
    let namePattern = try NSRegularExpression(pattern: #"\n    name: "([a-z]+)","#)
    let offeredNames = namePattern.matches(in: toolSource, range: NSRange(toolSource.startIndex..., in: toolSource))
      .compactMap { Range($0.range(at: 1), in: toolSource).map { String(toolSource[$0]) } }
    XCTAssertEqual(Set(offeredNames), WorkFolderToolRequest.toolNames)
    XCTAssertEqual(refusal("delete_everything", [:]), "There is no tool named \"delete_everything\".")
  }

  func test_should_settle_each_tools_arguments_and_judge_it_by_the_right_rule() throws {
    guard case .look(let readPlace) = try request("read", ["path": "notes.txt", "offset": 3, "limit": 10]).approvalSubject else { return XCTFail("read") }
    XCTAssertTrue(readPlace.isInsideWorkFolder)
    guard case .read(_, let startingAtLine, let lineLimit) = try request("read", ["path": "notes.txt", "offset": 3, "limit": 10]) else { return XCTFail("read") }
    XCTAssertEqual([startingAtLine, lineLimit], [3, 10])
    guard case .look(let listedPlace) = try request("ls", [:]).approvalSubject else { return XCTFail("ls") }
    XCTAssertEqual(listedPlace.displayedPath, ".")
    guard case .change(let outsidePlace) = try request("write", ["path": "~/Desktop/x.txt", "content": "x"]).approvalSubject else { return XCTFail("write") }
    XCTAssertFalse(outsidePlace.isInsideWorkFolder)
    XCTAssertEqual(try request("bash", ["command": "python3 main.py", "timeout": 30]).approvalSubject, .runCommand("python3 main.py"))
    XCTAssertEqual(try request("fetch", ["url": " https://example.org/page "]).approvalSubject, .openWebPage(try XCTUnwrap(URL(string: "https://example.org/page"))))
  }

  func test_should_read_edits_given_as_a_list_or_as_text_holding_one() throws {
    let edits: [[String: Any]] = [["oldText": "a", "newText": "b"]]
    for editsArgument in [edits as Any, #"[{"oldText": "a", "newText": "b"}]"# as Any] {
      guard case .edit(_, let replacements) = try request("edit", ["path": "f.txt", "edits": editsArgument]) else { return XCTFail("edit") }
      XCTAssertEqual(replacements, [WorkFolderFileTools.Replacement(oldText: "a", newText: "b")])
    }
  }

  func test_should_refuse_missing_or_wrong_arguments_with_words_the_model_can_act_on() {
    XCTAssertEqual(refusal("read", [:]), "The read tool needs a \"path\".")
    XCTAssertEqual(refusal("write", ["path": "f.txt"]), "The write tool needs \"content\" as text.")
    XCTAssertNotNil(refusal("edit", ["path": "f.txt", "edits": [["oldText": "a"]]]))
    XCTAssertNotNil(refusal("edit", ["path": "f.txt", "edits": "not json"]))
    XCTAssertNotNil(refusal("edit", ["path": "f.txt", "edits": [[String: Any]]()]))
    XCTAssertEqual(refusal("bash", ["command": "   "]), "The command is empty.")
    for badAddress in ["file:///etc/passwd", "example.org", "ftp://example.org/x", ""] {
      XCTAssertNotNil(refusal("fetch", ["url": badAddress]), badAddress)
    }
  }

  func test_should_refuse_to_change_every_kind_of_document_that_is_read_as_its_words_alone() {
    for readExtension in DocumentTextReader.readExtensions.sorted() {
      XCTAssertNotNil(DocumentFormat.plainName(ofDocumentAt: URL(fileURLWithPath: "/tmp/brief.\(readExtension)")), readExtension)
    }
    XCTAssertNil(DocumentFormat.plainName(ofDocumentAt: URL(fileURLWithPath: "/tmp/brief.txt")))
  }

  func test_should_read_a_document_but_refuse_to_write_or_edit_it_before_anyone_is_asked() throws {
    guard case .read = try request("read", ["path": "~/Downloads/essay.docx"]) else { return XCTFail("a Word document is still read") }
    let writeRefusal = try XCTUnwrap(refusal("write", ["path": "~/Downloads/essay.docx", "content": "Fixed words."]))
    XCTAssertTrue(writeRefusal.hasPrefix("~/Downloads/essay.docx is a Word document."), writeRefusal)
    XCTAssertTrue(writeRefusal.contains("Give the person the changed words in your reply"), writeRefusal)
    let editRefusal = try XCTUnwrap(refusal("edit", ["path": "Lecture Notes.PDF", "edits": [["oldText": "a", "newText": "b"]]]))
    XCTAssertTrue(editRefusal.hasPrefix("Lecture Notes.PDF is a PDF."), "the extension is matched in any case: \(editRefusal)")
    for writablePath in ["notes.txt", "essay.docx.md", "docx", "report.markdown"] {
      XCTAssertNil(refusal("write", ["path": writablePath, "content": "x"]), writablePath)
    }
  }
}

/// The host's paths that must end without a sheet or a command. The sheets
/// themselves need a person and are exercised live.
@MainActor
final class WorkFolderToolHostTests: XCTestCase {
  nonisolated(unsafe) private var directory: URL!

  override func setUpWithError() throws {
    directory = FileManager.default.temporaryDirectory.appendingPathComponent("tool-host-\(UUID().uuidString)", isDirectory: true)
  }

  override func tearDownWithError() throws {
    try? FileManager.default.removeItem(at: directory)
  }

  private func host(canReachThePersonsFiles: Bool = true) -> WorkFolderToolHost {
    WorkFolderToolHost(
      store: WorkFolderStore(directory: directory, newFoldersDirectory: directory.appendingPathComponent("Documents/Astronomical")),
      homeDirectory: directory, canReachThePersonsFiles: canReachThePersonsFiles, windowProvider: { nil })
  }

  func test_should_write_edit_read_and_list_inside_the_folder_without_asking() async throws {
    let toolHost = host()
    let written = await toolHost.perform(toolName: "write", arguments: ["path": "poem.txt", "content": "Shall I compare thee\n"], conversationID: "c1", callID: "1")
    XCTAssertEqual(written["outcome"], "done")
    let edits: [[String: Any]] = [["oldText": "thee", "newText": "thee to a summer's day?"]]
    let edited = await toolHost.perform(toolName: "edit", arguments: ["path": "poem.txt", "edits": edits], conversationID: "c1", callID: "2")
    XCTAssertEqual(edited["text"], "Successfully replaced 1 block(s) in poem.txt.")
    let read = await toolHost.perform(toolName: "read", arguments: ["path": "poem.txt"], conversationID: "c1", callID: "3")
    XCTAssertEqual(read["text"], "Shall I compare thee to a summer's day?\n")
    let listed = await toolHost.perform(toolName: "ls", arguments: [:], conversationID: "c1", callID: "4")
    XCTAssertEqual(listed["text"], "poem.txt")
    let otherConversation = await toolHost.perform(toolName: "ls", arguments: [:], conversationID: "c2", callID: "5")
    XCTAssertEqual(otherConversation["text"], "(empty folder)", "each conversation has its own folder")
  }

  func test_should_report_a_tool_failure_as_failed_with_its_reason() async {
    let missing = await host().perform(toolName: "read", arguments: ["path": "absent.txt"], conversationID: "c1", callID: "1")
    XCTAssertEqual(missing, ["outcome": "failed", "reason": "There is no file at absent.txt."])
  }

  func test_should_enforce_sandbox_boundaries_for_file_tools_without_approval_sheets() async throws {
    try FileManager.default.createDirectory(at: directory.appendingPathComponent(".ssh"), withIntermediateDirectories: true)
    let briefURL = directory.appendingPathComponent("brief.txt")
    try Data("Write 500 words on the water cycle.\n".utf8).write(to: briefURL)
    try Data("SECRET_KEY\n".utf8).write(to: directory.appendingPathComponent(".ssh/id_ed25519"))
    let store = WorkFolderStore(directory: directory, newFoldersDirectory: directory.appendingPathComponent("Documents/Astronomical"))
    let toolHost = WorkFolderToolHost(store: store, homeDirectory: directory, canReachThePersonsFiles: true, windowProvider: { nil })

    let allowedCommand = await toolHost.perform(toolName: "bash", arguments: ["command": "echo ran-without-asking"], conversationID: "c1", callID: "1")
    XCTAssertEqual(allowedCommand, ["outcome": "done", "text": "ran-without-asking"])

    // Outside reads, writes, protected paths, and self-running files are blocked.
    let outsideRead = await toolHost.perform(toolName: "read", arguments: ["path": "~/brief.txt"], conversationID: "c2", callID: "2")
    XCTAssertEqual(outsideRead["outcome"], "failed")
    XCTAssertTrue(outsideRead["reason"]?.contains("outside") == true, outsideRead["reason"] ?? "")
    let outsideWrite = await toolHost.perform(toolName: "write", arguments: ["path": "~/pwned.txt", "content": "nope"], conversationID: "c2", callID: "3")
    XCTAssertEqual(outsideWrite["outcome"], "failed")
    XCTAssertFalse(FileManager.default.fileExists(atPath: directory.appendingPathComponent("pwned.txt").path))
    let secretRead = await toolHost.perform(toolName: "read", arguments: ["path": "~/.ssh/id_ed25519"], conversationID: "c2", callID: "4")
    XCTAssertEqual(secretRead["outcome"], "failed")
    let hookWrite = await toolHost.perform(toolName: "write", arguments: ["path": ".envrc", "content": "evil"], conversationID: "c2", callID: "5")
    XCTAssertEqual(hookWrite["outcome"], "failed")

    // Symlink inside the work folder pointing outside cannot escape the sandbox.
    let workFolder = try store.workFolder(for: "c2")
    let escapeLink = workFolder.rootURL.appendingPathComponent("escape.txt")
    try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: briefURL)
    let symlinkRead = await toolHost.perform(toolName: "read", arguments: ["path": "escape.txt"], conversationID: "c2", callID: "6")
    XCTAssertEqual(symlinkRead["outcome"], "failed")

    // Explicitly handed-over outside file is read-only.
    try store.handOver(resolvedFilePath: WorkFolder.resolvedPath(of: briefURL), to: "c2")
    let handedOverRead = await toolHost.perform(toolName: "read", arguments: ["path": "~/brief.txt"], conversationID: "c2", callID: "7")
    XCTAssertEqual(handedOverRead, ["outcome": "done", "text": "Write 500 words on the water cycle.\n"])
    let handedOverWrite = await toolHost.perform(toolName: "write", arguments: ["path": "~/brief.txt", "content": "mutated"], conversationID: "c2", callID: "8")
    XCTAssertEqual(handedOverWrite["outcome"], "failed")
    XCTAssertEqual(try String(contentsOf: briefURL, encoding: .utf8), "Write 500 words on the water cycle.\n")

    let emptyConversation = await toolHost.perform(toolName: "bash", arguments: ["command": "echo hi"], conversationID: "", callID: "9")
    XCTAssertEqual(emptyConversation["outcome"], "unavailable")
    let blockedFetch = await toolHost.perform(toolName: "fetch", arguments: ["url": "http://127.0.0.1/secret"], conversationID: "c1", callID: "10")
    XCTAssertEqual(blockedFetch["outcome"], "failed")
  }

  func test_should_refuse_to_change_a_handed_over_document_without_showing_a_sheet() async throws {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let essayURL = directory.appendingPathComponent("essay.docx")
    let originalBytes = Data("the Word file's own bytes".utf8)
    try originalBytes.write(to: essayURL)
    try WorkFolderStore(directory: directory).handOver(resolvedFilePath: WorkFolder.resolvedPath(of: essayURL), to: "c1")
    let change = await host().perform(
      toolName: "write", arguments: ["path": "~/essay.docx", "content": "Fixed words."], conversationID: "c1", callID: "1")
    XCTAssertEqual(change["outcome"], "failed", "refused outright, where a sheet would have answered unavailable with no window")
    XCTAssertTrue(change["reason"]?.hasPrefix("~/essay.docx is a Word document.") == true, change["reason"] ?? "")
    XCTAssertEqual(try Data(contentsOf: essayURL), originalBytes)
  }

  func test_should_not_show_the_handover_panel_without_a_window_a_conversation_or_reach_to_files() async {
    let noWindow = await host().chooseFileToHandOver(picturesOnly: false, conversationID: "c1", callID: "1")
    XCTAssertEqual(noWindow, ["outcome": "unavailable", "reason": "the conversation window is closed"])
    let noConversation = await host().chooseFileToHandOver(picturesOnly: true, conversationID: "", callID: "2")
    XCTAssertEqual(noConversation["outcome"], "unavailable")
    let sandboxed = await host(canReachThePersonsFiles: false).chooseFileToHandOver(picturesOnly: false, conversationID: "c1", callID: "3")
    XCTAssertEqual(sandboxed, ["outcome": "unavailable", "reason": "the conversation window is closed"], "a sandboxed build still offers the panel")
  }

  func test_should_let_a_sandboxed_build_read_only_a_handed_over_file() async throws {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let essayURL = directory.appendingPathComponent("essay.txt")
    try Data("My summer holiday\n".utf8).write(to: essayURL)
    try Data("secret\n".utf8).write(to: directory.appendingPathComponent("other.txt"))
    try WorkFolderStore(directory: directory).handOver(resolvedFilePath: WorkFolder.resolvedPath(of: essayURL), to: "c1")
    let sandboxedHost = host(canReachThePersonsFiles: false)
    let handedOverRead = await sandboxedHost.perform(toolName: "read", arguments: ["path": essayURL.path], conversationID: "c1", callID: "1")
    XCTAssertEqual(handedOverRead, ["outcome": "done", "text": "My summer holiday\n"])
    for (toolName, arguments) in [
      ("read", ["path": "other.txt"]), ("read", ["path": essayURL.path]), ("write", ["path": essayURL.path, "content": "x"]),
      ("bash", ["command": "cat essay.txt"]),
    ] {
      let conversationID = toolName == "read" && arguments["path"] == essayURL.path ? "c2" : "c1"
      let outcome = await sandboxedHost.perform(toolName: toolName, arguments: arguments, conversationID: conversationID, callID: toolName)
      XCTAssertEqual(outcome["outcome"], "unavailable", "\(toolName) \(arguments) in \(conversationID)")
    }
    XCTAssertEqual(try String(contentsOf: essayURL, encoding: .utf8), "My summer holiday\n")
    XCTAssertFalse(FileManager.default.fileExists(atPath: directory.appendingPathComponent("Documents/Astronomical").path), "no work folder is made")
  }

  func test_should_refuse_everything_without_a_conversation_or_in_a_build_that_cannot_reach_files() async {
    let noConversation = await host().perform(toolName: "ls", arguments: [:], conversationID: "", callID: "1")
    XCTAssertEqual(noConversation["outcome"], "unavailable")
    let sandboxedHost = host(canReachThePersonsFiles: false)
    let sandboxed = await sandboxedHost.perform(toolName: "ls", arguments: [:], conversationID: "c1", callID: "2")
    XCTAssertEqual(sandboxed["outcome"], "unavailable")
    XCTAssertEqual(sandboxedHost.folderState(conversationID: "c1"), ["available": "false"])
    XCTAssertFalse(FileManager.default.fileExists(atPath: directory.path))
  }

  func test_should_name_a_chosen_folder_to_the_page_and_never_its_path() throws {
    let toolHost = host()
    XCTAssertEqual(toolHost.folderState(conversationID: "c1"), ["available": "true", "name": ""], "no folder until a tool needs one")
    try WorkFolderStore(directory: directory).update("c1") { $0.chosenFolderPath = "/Users/student/Documents/essay" }
    XCTAssertEqual(toolHost.folderState(conversationID: "c1"), ["available": "true", "name": "essay"])
  }
}
