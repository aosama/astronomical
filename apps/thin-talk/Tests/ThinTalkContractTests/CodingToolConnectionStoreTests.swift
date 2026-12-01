import ThinTalkCore
import XCTest

final class CodingToolConnectionStoreTests: XCTestCase {
  private var homeDirectory: URL!
  private var store: CodingToolConnectionStore!

  override func setUpWithError() throws {
    homeDirectory = FileManager.default.temporaryDirectory.appendingPathComponent("coding-tool-store-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: homeDirectory, withIntermediateDirectories: true)
    store = CodingToolConnectionStore(
      homeDirectory: homeDirectory, backupsDirectory: homeDirectory.appendingPathComponent("backups"), movesCreatedFilesToTrash: false)
  }

  override func tearDownWithError() throws {
    try FileManager.default.removeItem(at: homeDirectory)
  }

  private func connectionPlan(writing settingsText: String) -> CodingToolConnectionPlan {
    CodingToolConnectionPlan(
      tool: .grokCLI, settingsTextAfterConnecting: settingsText, addedText: "", changeDescription: "", nextStep: "", isAlreadyConnected: false)
  }

  private var settingsFile: URL { homeDirectory.appendingPathComponent(".grok/config.toml") }

  func test_should_write_the_change_keep_the_file_private_and_put_it_back_on_undo() throws {
    try FileManager.default.createDirectory(at: settingsFile.deletingLastPathComponent(), withIntermediateDirectories: true)
    try "original".write(to: settingsFile, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: settingsFile.path)
    XCTAssertEqual(try store.currentSettingsText(for: .grokCLI), "original")
    XCTAssertFalse(store.hasConnection(for: .grokCLI))

    try store.apply(connectionPlan(writing: "changed"))
    XCTAssertEqual(try String(contentsOf: settingsFile, encoding: .utf8), "changed")
    XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: settingsFile.path)[.posixPermissions] as? Int, 0o600)
    XCTAssertTrue(store.hasConnection(for: .grokCLI))

    try store.undo(for: .grokCLI)
    XCTAssertEqual(try String(contentsOf: settingsFile, encoding: .utf8), "original")
    XCTAssertFalse(store.hasConnection(for: .grokCLI))
  }

  func test_should_create_a_missing_settings_file_and_take_it_away_on_undo() throws {
    XCTAssertNil(try store.currentSettingsText(for: .grokCLI))
    try store.apply(connectionPlan(writing: "created"))
    XCTAssertEqual(try String(contentsOf: settingsFile, encoding: .utf8), "created")
    try store.undo(for: .grokCLI)
    XCTAssertFalse(FileManager.default.fileExists(atPath: settingsFile.path))
  }

  func test_should_undo_only_the_most_recent_connection() throws {
    try store.apply(connectionPlan(writing: "first"))
    try store.apply(connectionPlan(writing: "second"))
    try store.undo(for: .grokCLI)
    XCTAssertEqual(try String(contentsOf: settingsFile, encoding: .utf8), "first")
  }

  func test_should_write_through_a_link_to_the_real_settings_file() throws {
    let realSettingsFile = homeDirectory.appendingPathComponent("dotfiles/grok.toml")
    try FileManager.default.createDirectory(at: realSettingsFile.deletingLastPathComponent(), withIntermediateDirectories: true)
    try "original".write(to: realSettingsFile, atomically: true, encoding: .utf8)
    try FileManager.default.createDirectory(at: settingsFile.deletingLastPathComponent(), withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(at: settingsFile, withDestinationURL: realSettingsFile)
    try store.apply(connectionPlan(writing: "changed"))
    XCTAssertEqual(try String(contentsOf: realSettingsFile, encoding: .utf8), "changed")
    XCTAssertEqual(try FileManager.default.destinationOfSymbolicLink(atPath: settingsFile.path), realSettingsFile.path)
  }

  func test_should_put_the_copy_back_even_when_the_settings_file_was_deleted_since() throws {
    try FileManager.default.createDirectory(at: settingsFile.deletingLastPathComponent(), withIntermediateDirectories: true)
    try "original".write(to: settingsFile, atomically: true, encoding: .utf8)
    try store.apply(connectionPlan(writing: "changed"))
    try FileManager.default.removeItem(at: settingsFile.deletingLastPathComponent())
    try store.undo(for: .grokCLI)
    XCTAssertEqual(try String(contentsOf: settingsFile, encoding: .utf8), "original")
  }

  func test_should_use_the_settings_file_a_tool_already_has_and_name_it_to_the_person() throws {
    XCTAssertEqual(store.displayedSettingsFilePath(for: .openCode), "~/.config/opencode/opencode.json")
    let commentedSettingsFile = homeDirectory.appendingPathComponent(".config/opencode/opencode.jsonc")
    try FileManager.default.createDirectory(at: commentedSettingsFile.deletingLastPathComponent(), withIntermediateDirectories: true)
    try "{}".write(to: commentedSettingsFile, atomically: true, encoding: .utf8)
    XCTAssertEqual(store.displayedSettingsFilePath(for: .openCode), "~/.config/opencode/opencode.jsonc")
    XCTAssertEqual(try store.currentSettingsText(for: .openCode), "{}")
    try store.apply(
      CodingToolConnectionPlan(
        tool: .openCode, settingsTextAfterConnecting: "{ }", addedText: "", changeDescription: "", nextStep: "", isAlreadyConnected: false))
    XCTAssertEqual(try String(contentsOf: commentedSettingsFile, encoding: .utf8), "{ }")
    XCTAssertFalse(FileManager.default.fileExists(atPath: homeDirectory.appendingPathComponent(".config/opencode/opencode.json").path))
  }

  func test_should_say_there_is_nothing_to_undo_for_a_tool_never_connected() {
    XCTAssertThrowsError(try store.undo(for: .pi)) { XCTAssertEqual($0 as? CodingToolUndoError, .nothingToUndo) }
  }
}
