import ThinTalkCore
import XCTest

final class WorkFolderTests: XCTestCase {
  private var homeDirectory: URL!
  private var workFolder: WorkFolder!

  override func setUpWithError() throws {
    homeDirectory = FileManager.default.temporaryDirectory.appendingPathComponent("work-folder-\(UUID().uuidString)", isDirectory: true)
    let projectFolder = homeDirectory.appendingPathComponent("Documents/essay", isDirectory: true)
    try FileManager.default.createDirectory(at: projectFolder, withIntermediateDirectories: true)
    workFolder = WorkFolder(rootURL: projectFolder)
  }

  override func tearDownWithError() throws {
    try FileManager.default.removeItem(at: homeDirectory)
  }

  func test_should_place_relative_and_new_paths_inside_the_folder() {
    for insidePath in ["notes.txt", "./src/main.py", "", "deep/not/yet/there.md"] {
      XCTAssertTrue(workFolder.location(of: insidePath, homeDirectory: homeDirectory).isInsideWorkFolder, insidePath)
    }
    XCTAssertEqual(workFolder.location(of: "src/main.py", homeDirectory: homeDirectory).displayedPath, "src/main.py")
    XCTAssertEqual(workFolder.location(of: "", homeDirectory: homeDirectory).displayedPath, ".")
  }

  func test_should_see_through_dot_dot_tilde_and_absolute_paths_that_leave_the_folder() {
    for outsidePath in ["../other/secret.txt", "~/.ssh/id_ed25519", "/etc/hosts", "src/../../escape.txt"] {
      XCTAssertFalse(workFolder.location(of: outsidePath, homeDirectory: homeDirectory).isInsideWorkFolder, outsidePath)
    }
    XCTAssertEqual(workFolder.location(of: "~/.ssh/id_ed25519", homeDirectory: homeDirectory).displayedPath, "~/.ssh/id_ed25519")
  }

  func test_should_judge_a_link_by_where_it_leads_even_for_a_file_not_yet_written() throws {
    let outsideFolder = homeDirectory.appendingPathComponent("elsewhere", isDirectory: true)
    try FileManager.default.createDirectory(at: outsideFolder, withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(at: workFolder.rootURL.appendingPathComponent("shortcut"), withDestinationURL: outsideFolder)
    XCTAssertFalse(workFolder.location(of: "shortcut/new-file.txt", homeDirectory: homeDirectory).isInsideWorkFolder)
    XCTAssertFalse(workFolder.location(of: "shortcut", homeDirectory: homeDirectory).isInsideWorkFolder)
  }

  func test_should_not_mistake_a_sibling_folder_with_a_longer_name_for_the_work_folder() {
    XCTAssertFalse(workFolder.location(of: "../essay-drafts/a.txt", homeDirectory: homeDirectory).isInsideWorkFolder)
  }

  func test_should_mark_files_that_something_else_runs_without_asking() {
    for selfRunningPath in [".git/hooks/pre-commit", ".git/config", ".envrc", "sub/.zshrc"] {
      XCTAssertTrue(workFolder.location(of: selfRunningPath, homeDirectory: homeDirectory).runsByItself, selfRunningPath)
    }
    for ordinaryPath in ["main.py", ".gitignore", "git/notes.txt"] {
      XCTAssertFalse(workFolder.location(of: ordinaryPath, homeDirectory: homeDirectory).runsByItself, ordinaryPath)
    }
  }

  func test_should_shorten_a_home_path_with_a_tilde_and_leave_others_whole() {
    let studentHome = URL(fileURLWithPath: "/Users/student")
    XCTAssertEqual(WorkFolder.homeShortenedPath(of: "/Users/student/Documents/essay.docx", homeDirectory: studentHome), "~/Documents/essay.docx")
    XCTAssertEqual(WorkFolder.homeShortenedPath(of: "/Volumes/USB/essay.docx", homeDirectory: studentHome), "/Volumes/USB/essay.docx")
    XCTAssertEqual(
      WorkFolder.homeShortenedPath(of: "/Users/student2/essay.docx", homeDirectory: studentHome), "/Users/student2/essay.docx",
      "a neighbouring home folder with a longer name is not the home folder")
  }

  func test_should_resolve_a_picked_path_through_its_links_as_the_tools_later_will() throws {
    let scratchFolder = FileManager.default.temporaryDirectory.appendingPathComponent("resolved-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: scratchFolder) }
    let realFolder = scratchFolder.appendingPathComponent("real")
    try FileManager.default.createDirectory(at: realFolder, withIntermediateDirectories: true)
    try Data("x".utf8).write(to: realFolder.appendingPathComponent("essay.txt"))
    try FileManager.default.createSymbolicLink(at: scratchFolder.appendingPathComponent("shortcut"), withDestinationURL: realFolder)
    let pickedThroughLink = WorkFolder.resolvedPath(of: scratchFolder.appendingPathComponent("shortcut/essay.txt"))
    let namedByATool = workFolder.location(of: realFolder.appendingPathComponent("essay.txt").path, homeDirectory: homeDirectory)
    XCTAssertEqual(pickedThroughLink, namedByATool.fileURL.path)
    XCTAssertFalse(pickedThroughLink.contains("shortcut"))
  }

  func test_should_refuse_a_work_folder_where_files_run_by_themselves() {
    for selfRunningFolder in ["Library/LaunchAgents", ".config/git", ".config/fish/functions"] {
      let reason = WorkFolder.reasonNotToWork(in: homeDirectory.appendingPathComponent(selfRunningFolder), homeDirectory: homeDirectory)
      XCTAssertTrue(reason?.contains("by themselves") ?? false, "\(selfRunningFolder): \(reason ?? "nil")")
    }
    XCTAssertNil(WorkFolder.reasonNotToWork(in: homeDirectory.appendingPathComponent("Documents/LaunchAgents"), homeDirectory: homeDirectory))
  }

  func test_should_refuse_a_work_folder_that_is_or_holds_a_protected_place() throws {
    for protectedFolder in ["Library/Keychains", ".ssh", ".astronomical/thin-talk", "Library/Application Support/Google/Chrome/Default"] {
      XCTAssertNotNil(WorkFolder.reasonNotToWork(in: homeDirectory.appendingPathComponent(protectedFolder), homeDirectory: homeDirectory), protectedFolder)
    }
    XCTAssertNotNil(WorkFolder.reasonNotToWork(in: homeDirectory.appendingPathComponent("Library/Application Support"), homeDirectory: homeDirectory))
    XCTAssertNil(WorkFolder.reasonNotToWork(in: homeDirectory.appendingPathComponent("Documents/essay"), homeDirectory: homeDirectory))
  }

  func test_should_refuse_to_work_in_a_folder_that_holds_everything() {
    for tooBroadFolder in [homeDirectory!, homeDirectory.appendingPathComponent("Documents"), URL(fileURLWithPath: "/"), URL(fileURLWithPath: "/usr/local")] {
      XCTAssertNotNil(WorkFolder.reasonNotToWork(in: tooBroadFolder, homeDirectory: homeDirectory), tooBroadFolder.path)
    }
    XCTAssertNil(WorkFolder.reasonNotToWork(in: workFolder.rootURL, homeDirectory: homeDirectory))
    XCTAssertNil(WorkFolder.reasonNotToWork(in: URL(fileURLWithPath: "/Volumes/Stick/homework"), homeDirectory: homeDirectory))
  }
}

final class WorkFolderFileToolsTests: XCTestCase {
  private var homeDirectory: URL!
  private var workFolder: WorkFolder!
  private let fileTools = WorkFolderFileTools(documentText: { $0.pathExtension == "pdf" ? "Text of the PDF." : nil })

  override func setUpWithError() throws {
    homeDirectory = FileManager.default.temporaryDirectory.appendingPathComponent("file-tools-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: homeDirectory.appendingPathComponent("project"), withIntermediateDirectories: true)
    workFolder = WorkFolder(rootURL: homeDirectory.appendingPathComponent("project"))
  }

  override func tearDownWithError() throws {
    try FileManager.default.removeItem(at: homeDirectory)
  }

  private func place(_ path: String) -> WorkFolder.Location { workFolder.location(of: path, homeDirectory: homeDirectory) }

  private func fileText(_ path: String) throws -> String { try String(contentsOf: place(path).fileURL, encoding: .utf8) }

  func test_should_write_a_file_with_its_folders_and_read_it_back() throws {
    XCTAssertEqual(try fileTools.write("To be, or not to be.\n", to: place("plays/hamlet.txt")), "Successfully wrote 21 bytes to plays/hamlet.txt")
    XCTAssertEqual(try fileTools.read(place("plays/hamlet.txt"), startingAtLine: nil, lineLimit: nil), .text("To be, or not to be.\n"))
  }

  func test_should_read_a_part_of_a_long_file_and_say_how_to_read_on() throws {
    _ = try fileTools.write((1...10).map { "line \($0)" }.joined(separator: "\n"), to: place("long.txt"))
    XCTAssertEqual(
      try fileTools.read(place("long.txt"), startingAtLine: 3, lineLimit: 2),
      .text("line 3\nline 4\n\n[Showing lines 3-4 of 10 (40%). 6 lines remain — call read with offset=5 to continue until line 10.]"))
    XCTAssertEqual(try fileTools.read(place("long.txt"), startingAtLine: 9, lineLimit: 5), .text("line 9\nline 10"))
    XCTAssertEqual(try fileTools.read(place("long.txt"), startingAtLine: 40, lineLimit: nil), .text("The file has 10 lines; line 40 is past its end."))
  }

  func test_should_cut_a_read_at_the_byte_limit_between_lines() throws {
    let hundredByteLine = String(repeating: "x", count: 99)
    _ = try fileTools.write(Array(repeating: hundredByteLine, count: 800).joined(separator: "\n"), to: place("wide.txt"))
    guard case .text(let returnedText) = try fileTools.read(place("wide.txt"), startingAtLine: nil, lineLimit: nil) else { return XCTFail("not text") }
    let expectedLineCount = WorkFolderFileTools.maximumReturnedBytes / 100
    XCTAssertTrue(
      returnedText.contains("[Showing lines 1-\(expectedLineCount) of 800"),
      String(returnedText.suffix(180)))
    XCTAssertTrue(returnedText.contains("offset=\(expectedLineCount + 1) to continue until line 800.]"))
    XCTAssertLessThanOrEqual(returnedText.utf8.count, WorkFolderFileTools.maximumReturnedBytes + 200)
  }

  func test_should_hand_back_a_picture_as_a_picture_and_a_document_as_its_text() throws {
    try Data([0x89, 0x50, 0x4E, 0x47]).write(to: place("chart.png").fileURL)
    XCTAssertEqual(try fileTools.read(place("chart.png"), startingAtLine: nil, lineLimit: nil), .image(base64: "iVBORw==", mimeType: "image/png"))
    try Data([0xFF, 0xFE, 0x00, 0xD8]).write(to: place("brief.pdf").fileURL)
    XCTAssertEqual(try fileTools.read(place("brief.pdf"), startingAtLine: nil, lineLimit: nil), .text("Text of the PDF."))
  }

  func test_should_say_why_a_missing_file_a_folder_or_a_binary_file_cannot_be_read() throws {
    XCTAssertThrowsError(try fileTools.read(place("absent.txt"), startingAtLine: nil, lineLimit: nil)) {
      XCTAssertEqual(($0 as? WorkFolderToolError)?.message, "There is no file at absent.txt.")
    }
    XCTAssertThrowsError(try fileTools.read(place("."), startingAtLine: nil, lineLimit: nil)) {
      XCTAssertTrue(($0 as? WorkFolderToolError)?.message.contains("Use ls") == true)
    }
    try Data([0xFF, 0xFE, 0x00, 0xD8]).write(to: place("program.bin").fileURL)
    XCTAssertThrowsError(try fileTools.read(place("program.bin"), startingAtLine: nil, lineLimit: nil))
  }

  func test_should_treat_a_zero_or_negative_line_limit_as_one_line() throws {
    _ = try fileTools.write("first\nsecond\n", to: place("two.txt"))
    for strangeLimit in [0, -3] {
      XCTAssertEqual(
        try fileTools.read(place("two.txt"), startingAtLine: 1, lineLimit: strangeLimit),
        .text("first\n\n[Showing lines 1-1 of 3 (33%). 2 lines remain — call read with offset=2 to continue until line 3.]"))
    }
  }

  func test_should_show_the_start_of_one_very_long_line_without_breaking_a_character() throws {
    _ = try fileTools.write(String(repeating: "é", count: 40_000) + "\nnext", to: place("minified.js"))
    guard case .text(let returnedText) = try fileTools.read(place("minified.js"), startingAtLine: nil, lineLimit: nil) else {
      return XCTFail("not text")
    }
    XCTAssertTrue(returnedText.contains("Line 1 is longer than 60 KB"), String(returnedText.suffix(160)))
    XCTAssertTrue(returnedText.contains("The next line is 2."))
    XCTAssertFalse(returnedText.contains("\u{FFFD}"), "no character was cut in two")
  }

  func test_should_refuse_a_picture_too_large_to_send() throws {
    try Data(count: WorkFolderFileTools.maximumImageBytes + 1).write(to: place("huge.png").fileURL)
    XCTAssertThrowsError(try fileTools.read(place("huge.png"), startingAtLine: nil, lineLimit: nil)) {
      XCTAssertTrue(($0 as? WorkFolderToolError)?.message.contains("too large a picture") == true)
    }
  }

  func test_should_refuse_to_edit_a_missing_file_or_one_that_is_not_text_without_pointing_at_write() throws {
    let edits: [WorkFolderFileTools.Replacement] = [.init(oldText: "a", newText: "b")]
    XCTAssertThrowsError(try fileTools.edit(place("absent.txt"), replacements: edits)) {
      XCTAssertEqual(($0 as? WorkFolderToolError)?.message, "absent.txt does not exist. Use write to create it.")
    }
    let pictureBytes = Data([0x89, 0x50, 0x4E, 0x47, 0xFF, 0xFE, 0x00, 0xC3])
    try pictureBytes.write(to: place("logo.png").fileURL)
    XCTAssertThrowsError(try fileTools.edit(place("logo.png"), replacements: edits)) {
      XCTAssertEqual(($0 as? WorkFolderToolError)?.message, "logo.png is not a text file, so it cannot be edited. Nothing was changed.")
    }
    XCTAssertEqual(try Data(contentsOf: place("logo.png").fileURL), pictureBytes)
  }

  func test_should_keep_a_scripts_executable_mark_when_it_is_edited() throws {
    _ = try fileTools.write("#!/bin/sh\necho old\n", to: place("run.sh"))
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: place("run.sh").fileURL.path)
    _ = try fileTools.edit(place("run.sh"), replacements: [.init(oldText: "old", newText: "new")])
    _ = try fileTools.write("#!/bin/sh\necho newer\n", to: place("run.sh"))
    XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: place("run.sh").fileURL.path)[.posixPermissions] as? Int, 0o755)
  }

  func test_should_not_write_or_edit_through_a_link_even_one_that_points_nowhere() throws {
    let outsideFile = homeDirectory.appendingPathComponent("outside.txt")
    try "outside".write(to: outsideFile, atomically: true, encoding: .utf8)
    try FileManager.default.createSymbolicLink(at: place("to-outside.txt").fileURL.deletingLastPathComponent().appendingPathComponent("to-outside.txt"), withDestinationURL: outsideFile)
    try FileManager.default.createSymbolicLink(
      at: workFolder.rootURL.appendingPathComponent("dangling.txt"), withDestinationURL: homeDirectory.appendingPathComponent("not-yet-there.txt"))
    XCTAssertTrue(place("dangling.txt").endsInALink)
    XCTAssertThrowsError(try fileTools.write("planted", to: place("dangling.txt")))
    XCTAssertFalse(FileManager.default.fileExists(atPath: homeDirectory.appendingPathComponent("not-yet-there.txt").path))
    XCTAssertThrowsError(try fileTools.edit(place("dangling.txt"), replacements: [.init(oldText: "a", newText: "b")]))
    XCTAssertFalse(place("notes.txt").endsInALink)
  }

  func test_should_replace_exact_text_in_several_places_at_once() throws {
    _ = try fileTools.write("def greet(name):\n    return \"Hello \" + name\n\nprint(greet(\"Romeo\"))\n", to: place("hello.py"))
    let outcome = try fileTools.edit(
      place("hello.py"),
      replacements: [.init(oldText: "\"Romeo\"", newText: "\"Juliet\""), .init(oldText: "\"Hello \"", newText: "\"Good morrow, \"")])
    XCTAssertEqual(outcome, "Successfully replaced 2 block(s) in hello.py.")
    XCTAssertEqual(try fileText("hello.py"), "def greet(name):\n    return \"Good morrow, \" + name\n\nprint(greet(\"Juliet\"))\n")
  }

  func test_should_change_nothing_when_any_edit_is_missing_repeated_or_overlapping() throws {
    let originalText = "alpha beta\nalpha gamma\n"
    _ = try fileTools.write(originalText, to: place("words.txt"))
    let refusedEdits: [[WorkFolderFileTools.Replacement]] = [
      [.init(oldText: "gamma", newText: "delta"), .init(oldText: "omega", newText: "x")],
      [.init(oldText: "alpha", newText: "x")],
      [.init(oldText: "beta\nalpha", newText: "x"), .init(oldText: "alpha gamma", newText: "y")],
      [.init(oldText: "", newText: "x")],
      [],
    ]
    for refusedEdit in refusedEdits {
      XCTAssertThrowsError(try fileTools.edit(place("words.txt"), replacements: refusedEdit))
      XCTAssertEqual(try fileText("words.txt"), originalText)
    }
    XCTAssertThrowsError(try fileTools.edit(place("absent.txt"), replacements: [.init(oldText: "a", newText: "b")]))
  }

  func test_should_list_a_folder_with_folders_marked_and_say_when_it_is_empty() throws {
    XCTAssertEqual(try fileTools.list(place("."), entryLimit: nil), "(empty folder)")
    _ = try fileTools.write("x", to: place("b.txt"))
    _ = try fileTools.write("x", to: place("a/inner.txt"))
    _ = try fileTools.write("x", to: place(".hidden"))
    XCTAssertEqual(try fileTools.list(place("."), entryLimit: nil), ".hidden\na/\nb.txt")
    XCTAssertEqual(try fileTools.list(place("."), entryLimit: 2), ".hidden\na/\n\n[1 more entries not shown.]")
    XCTAssertThrowsError(try fileTools.list(place("b.txt"), entryLimit: nil))
  }

  func test_should_find_matching_lines_with_their_file_and_line_number() throws {
    _ = try fileTools.write("import os\nprint('Hello')\n", to: place("src/main.py"))
    _ = try fileTools.write("HELLO there\n", to: place("notes.md"))
    _ = try fileTools.write("hello from a dependency\n", to: place("node_modules/pkg/index.js"))
    var search = WorkFolderFileTools.Search(pattern: "hello")
    search.ignoresCase = true
    XCTAssertEqual(try fileTools.search(place("."), for: search), "notes.md:1: HELLO there\nsrc/main.py:2: print('Hello')")
    search.fileNameGlob = "*.py"
    XCTAssertEqual(try fileTools.search(place("."), for: search), "src/main.py:2: print('Hello')")
    XCTAssertEqual(try fileTools.search(place("."), for: WorkFolderFileTools.Search(pattern: "nowhere")), "No matches found.")
  }

  func test_should_search_plain_text_when_asked_and_refuse_a_broken_pattern() throws {
    _ = try fileTools.write("total = price * (1 + tax)\n", to: place("calc.py"))
    XCTAssertThrowsError(try fileTools.search(place("."), for: WorkFolderFileTools.Search(pattern: "(1 + tax")))
    var literalSearch = WorkFolderFileTools.Search(pattern: "(1 + tax")
    literalSearch.isLiteral = true
    XCTAssertEqual(try fileTools.search(place("."), for: literalSearch), "calc.py:1: total = price * (1 + tax)")
  }

  func test_should_stop_a_search_at_its_limit_and_say_so() throws {
    _ = try fileTools.write(Array(repeating: "needle", count: 5).joined(separator: "\n"), to: place("hay.txt"))
    var search = WorkFolderFileTools.Search(pattern: "needle")
    search.matchLimit = 2
    XCTAssertEqual(try fileTools.search(place("hay.txt"), for: search), "hay.txt:1: needle\nhay.txt:2: needle\n\n[Stopped at 2 matches. Narrow the pattern or the path to see others.]")
  }

  func test_should_clamp_non_positive_list_entry_limits_instead_of_crashing() throws {
    _ = try fileTools.write("x", to: place("a.txt"))
    _ = try fileTools.write("x", to: place("b.txt"))
    for nonPositiveLimit in [0, -1, -25] {
      XCTAssertEqual(
        try fileTools.list(place("."), entryLimit: nonPositiveLimit),
        "a.txt\n\n[1 more entries not shown.]")
    }
  }

  func test_should_skip_symlinks_escaping_root_and_protected_places_during_search() throws {
    let outsideSecret = homeDirectory.appendingPathComponent("secret.txt")
    try "TOP_SECRET_OUTSIDE_TOKEN\n".write(to: outsideSecret, atomically: true, encoding: .utf8)
    let sshFolder = homeDirectory.appendingPathComponent(".ssh", isDirectory: true)
    try FileManager.default.createDirectory(at: sshFolder, withIntermediateDirectories: true)
    try "TOP_SECRET_SSH_KEY\n".write(to: sshFolder.appendingPathComponent("id_test"), atomically: true, encoding: .utf8)

    try FileManager.default.createSymbolicLink(
      at: workFolder.rootURL.appendingPathComponent("escape-link.txt"),
      withDestinationURL: outsideSecret)
    try FileManager.default.createSymbolicLink(
      at: workFolder.rootURL.appendingPathComponent("ssh-link"),
      withDestinationURL: sshFolder)
    _ = try fileTools.write("SAFE_LOCAL_MATCH\n", to: place("inside.txt"))

    let toolsWithHome = WorkFolderFileTools(homeDirectory: homeDirectory)
    XCTAssertEqual(
      try toolsWithHome.search(place("."), for: WorkFolderFileTools.Search(pattern: "TOP_SECRET")),
      "No matches found.")
    XCTAssertEqual(
      try toolsWithHome.search(place("."), for: WorkFolderFileTools.Search(pattern: "SAFE_LOCAL_MATCH")),
      "inside.txt:1: SAFE_LOCAL_MATCH")

    // Single-file search must also enforce maximumSearchedFileBytes (1 MB).
    let oversizedFile = place("huge.txt").fileURL
    try Data(repeating: 0x61, count: WorkFolderFileTools.maximumSearchedFileBytes + 16).write(to: oversizedFile)
    XCTAssertEqual(
      try toolsWithHome.search(place("huge.txt"), for: WorkFolderFileTools.Search(pattern: "a")),
      "No matches found.")
  }
}
