import ThinTalkCore
import XCTest

final class CodingToolConnectionPlannerTests: XCTestCase {
  private let stableSource = CodingToolConnectionSource(channel: .stable, daemonPort: 6732)
  private let developmentSource = CodingToolConnectionSource(channel: .development, daemonPort: 6733)
  private let chatModels = [
    ServedChatModel(modelID: "Ornith-1.5-35B.A3B", contextWindowTokens: 262_144, answersWithReasoning: true, acceptsImages: true),
    ServedChatModel(modelID: "Small-Chat", contextWindowTokens: nil, answersWithReasoning: false, acceptsImages: false),
  ]

  private func plan(_ tool: CodingTool, settings: String?, source: CodingToolConnectionSource? = nil) throws -> CodingToolConnectionPlan {
    try CodingToolConnectionPlanner.plan(for: tool, currentSettingsText: settings, chatModels: chatModels, source: source ?? stableSource)
  }

  func test_should_keep_only_chat_models_that_accept_tools_from_the_model_list() {
    let modelList = """
      {"data": [
        {"id": "chat-a", "context_window": 1000, "supports_reasoning": true, "input_modalities": ["text", "image"],
         "supports_tool_calls": true, "supported_endpoints": ["/v1/chat/completions"]},
        {"id": "chat-without-tools", "supports_tool_calls": false, "supported_endpoints": ["/v1/chat/completions"]},
        {"id": "picture-b", "supported_endpoints": ["/v1/images/generations"]},
        {"supported_endpoints": ["/v1/chat/completions"]}
      ]}
      """
    XCTAssertEqual(
      ServedChatModel.chatModels(inModelListJSON: Data(modelList.utf8)),
      [ServedChatModel(modelID: "chat-a", contextWindowTokens: 1000, answersWithReasoning: true, acceptsImages: true)])
    XCTAssertEqual(ServedChatModel.chatModels(inModelListJSON: Data("not json".utf8)), [])
  }

  func test_should_name_the_plugin_in_a_new_opencode_settings_file() throws {
    let connectionPlan = try plan(.openCode, settings: nil)
    let writtenSettings = try JSONSerialization.jsonObject(with: Data(connectionPlan.settingsTextAfterConnecting.utf8)) as? [String: Any]
    XCTAssertEqual(writtenSettings?["plugins"] as? [String], ["opencode-astronomical"])
    XCTAssertFalse(connectionPlan.isAlreadyConnected)
  }

  func test_should_add_the_plugin_to_commented_opencode_settings_without_touching_the_rest() throws {
    let commentedSettings = "{\n  // mine\n  \"model\": \"x/y\",\n  \"plugins\": [\"other-plugin\",],\n}\n"
    let connectionPlan = try plan(.openCode, settings: commentedSettings)
    XCTAssertEqual(
      connectionPlan.settingsTextAfterConnecting,
      commentedSettings.replacingOccurrences(of: "[\"other-plugin\"", with: "[\"opencode-astronomical\", \"other-plugin\""))
    let withoutPlugins = try plan(.openCode, settings: "{\n  // mine\n  \"model\": \"x/y\"\n}\n")
    XCTAssertTrue(withoutPlugins.settingsTextAfterConnecting.contains("// mine"))
    XCTAssertEqual(try JSONCText(withoutPlugins.settingsTextAfterConnecting).arrayElementTexts(atPath: ["plugins"]), ["\"opencode-astronomical\""])
  }

  func test_should_write_nothing_when_opencode_already_has_the_plugin_in_either_form() throws {
    for existingEntry in ["\"opencode-astronomical\"", "{ \"package\": \"opencode-astronomical\", \"options\": {} }"] {
      let connectedSettings = "{ \"plugins\": [\(existingEntry)] }"
      let connectionPlan = try plan(.openCode, settings: connectedSettings)
      XCTAssertTrue(connectionPlan.isAlreadyConnected)
      XCTAssertEqual(connectionPlan.settingsTextAfterConnecting, connectedSettings)
    }
  }

  func test_should_tell_the_opencode_plugin_which_app_a_source_build_is() throws {
    let connectionPlan = try plan(.openCode, settings: nil, source: developmentSource)
    XCTAssertTrue(connectionPlan.settingsTextAfterConnecting.contains("\"channels\": [\"development\"]"))
  }

  func test_should_add_a_pi_provider_beside_the_ones_already_there() throws {
    let existingSettings = "{\n  \"providers\": {\n    \"other\": { \"models\": [] }\n  }\n}\n"
    let connectionPlan = try plan(.pi, settings: existingSettings)
    let writtenSettings = try JSONSerialization.jsonObject(with: Data(connectionPlan.settingsTextAfterConnecting.utf8)) as? [String: [String: [String: Any]]]
    let provider = try XCTUnwrap(writtenSettings?["providers"]?["astronomical"])
    XCTAssertNotNil(writtenSettings?["providers"]?["other"])
    XCTAssertEqual(provider["baseUrl"] as? String, "http://127.0.0.1:6732/v1")
    XCTAssertEqual(provider["compat"] as? [String: Bool], ["supportsStore": false, "supportsStrictMode": false, "supportsDeveloperRole": false])
    let modelEntries = try XCTUnwrap(provider["models"] as? [[String: Any]])
    XCTAssertEqual(modelEntries.map { $0["id"] as? String }, ["Ornith-1.5-35B.A3B", "Small-Chat"])
    XCTAssertEqual(modelEntries[0]["contextWindow"] as? Int, 262_144)
    XCTAssertEqual(modelEntries[0]["input"] as? [String], ["text", "image"])
    XCTAssertNil(modelEntries[1]["contextWindow"])
    XCTAssertEqual(modelEntries[1]["reasoning"] as? Bool, false)
  }

  func test_should_refresh_a_pi_provider_and_notice_when_nothing_would_change() throws {
    let firstPlan = try plan(.pi, settings: nil)
    XCTAssertFalse(firstPlan.isAlreadyConnected)
    let secondPlan = try plan(.pi, settings: firstPlan.settingsTextAfterConnecting)
    XCTAssertTrue(secondPlan.isAlreadyConnected)
    XCTAssertEqual(secondPlan.settingsTextAfterConnecting, firstPlan.settingsTextAfterConnecting)
    let fewerModelsPlan = try CodingToolConnectionPlanner.plan(
      for: .pi, currentSettingsText: firstPlan.settingsTextAfterConnecting, chatModels: [chatModels[1]], source: stableSource)
    XCTAssertFalse(fewerModelsPlan.settingsTextAfterConnecting.contains("Ornith"))
  }

  func test_should_append_grok_models_between_markers_and_leave_the_persons_tables_alone() throws {
    let existingSettings = "[cli]\nvim = true\n\n[model.local-mine]\nmodel = \"Ornith-1.5-35B.A3B\"\n"
    let connectionPlan = try plan(.grokCLI, settings: existingSettings)
    let writtenSettings = connectionPlan.settingsTextAfterConnecting
    XCTAssertTrue(writtenSettings.hasPrefix(existingSettings))
    XCTAssertTrue(writtenSettings.contains("[model.astronomical-ornith-1-5-35b-a3b]\nmodel = \"Ornith-1.5-35B.A3B\"\nbase_url = \"http://127.0.0.1:6732/v1\""))
    XCTAssertTrue(writtenSettings.contains("context_window = 262144\napi_key = \"local\""))
    XCTAssertTrue(writtenSettings.contains("[model.astronomical-small-chat]"))
    XCTAssertFalse(writtenSettings.contains("[model.astronomical-small-chat]\nmodel = \"Small-Chat\"\nbase_url = \"http://127.0.0.1:6732/v1\"\nname = \"Small-Chat (Astronomical)\"\ncontext_window"))
  }

  func test_should_replace_only_its_own_grok_block_on_a_second_connection() throws {
    let firstSettings = try plan(.grokCLI, settings: "[cli]\n").settingsTextAfterConnecting + "\n[hints]\nx = 1\n"
    let refreshedPlan = try CodingToolConnectionPlanner.plan(
      for: .grokCLI, currentSettingsText: firstSettings, chatModels: [chatModels[1]], source: stableSource)
    XCTAssertFalse(refreshedPlan.settingsTextAfterConnecting.contains("ornith"))
    XCTAssertTrue(refreshedPlan.settingsTextAfterConnecting.hasPrefix("[cli]\n"))
    XCTAssertTrue(refreshedPlan.settingsTextAfterConnecting.hasSuffix("\n[hints]\nx = 1\n"))
    XCTAssertTrue(try plan(.grokCLI, settings: firstSettings).isAlreadyConnected)
  }

  func test_should_give_two_models_whose_names_reduce_alike_different_grok_tables() throws {
    let lookalikeModels = ["Model.A", "Model-A", "model a"].map {
      ServedChatModel(modelID: $0, contextWindowTokens: nil, answersWithReasoning: false, acceptsImages: false)
    }
    let writtenSettings = try CodingToolConnectionPlanner.plan(
      for: .grokCLI, currentSettingsText: nil, chatModels: lookalikeModels, source: stableSource
    ).settingsTextAfterConnecting
    for expectedTable in ["[model.astronomical-model-a]", "[model.astronomical-model-a-2]", "[model.astronomical-model-a-3]"] {
      XCTAssertEqual(writtenSettings.components(separatedBy: expectedTable + "\n").count, 2, expectedTable)
    }
  }

  func test_should_start_its_grok_part_on_a_new_line_when_the_file_ends_without_one() throws {
    let writtenSettings = try plan(.grokCLI, settings: "[cli]\nvim = true").settingsTextAfterConnecting
    XCTAssertTrue(writtenSettings.hasPrefix("[cli]\nvim = true\n\n# >>> Astronomical models."))
  }

  func test_should_escape_a_quote_or_backslash_in_a_model_id_for_grok() throws {
    let oddModel = ServedChatModel(modelID: "odd\"name\\x", contextWindowTokens: nil, answersWithReasoning: false, acceptsImages: false)
    let writtenSettings = try CodingToolConnectionPlanner.plan(for: .grokCLI, currentSettingsText: nil, chatModels: [oddModel], source: stableSource)
      .settingsTextAfterConnecting
    XCTAssertTrue(writtenSettings.contains(#"model = "odd\"name\\x""#))
  }

  func test_should_keep_stable_and_development_apart_in_grok_and_pi() throws {
    let stableSettings = try plan(.grokCLI, settings: nil).settingsTextAfterConnecting
    let bothSettings = try plan(.grokCLI, settings: stableSettings, source: developmentSource).settingsTextAfterConnecting
    XCTAssertTrue(bothSettings.contains("[model.astronomical-small-chat]"))
    XCTAssertTrue(bothSettings.contains("[model.astronomical-development-small-chat]"))
    let piSettings = try plan(.pi, settings: try plan(.pi, settings: nil).settingsTextAfterConnecting, source: developmentSource).settingsTextAfterConnecting
    XCTAssertNotNil(try JSONCText(piSettings).valueText(atPath: ["providers", "astronomical"]))
    XCTAssertNotNil(try JSONCText(piSettings).valueText(atPath: ["providers", "astronomical-development"]))
  }

  private func status(_ tool: CodingTool, settings: String?, models: [ServedChatModel]? = nil) throws -> CodingToolConnectionStatus {
    try CodingToolConnectionPlanner.status(for: tool, currentSettingsText: settings, chatModels: models ?? chatModels, source: stableSource)
  }

  func test_should_report_a_tool_never_connected_and_one_just_connected() throws {
    for tool in CodingTool.allCases {
      XCTAssertEqual(try status(tool, settings: nil), .notConnected, tool.rawValue)
      XCTAssertEqual(try status(tool, settings: try plan(tool, settings: nil).settingsTextAfterConnecting), .upToDate, tool.rawValue)
    }
    XCTAssertEqual(try status(.pi, settings: "{ \"providers\": { \"other\": {} } }"), .notConnected)
    XCTAssertEqual(try status(.grokCLI, settings: "[model.local-mine]\nmodel = \"Small-Chat\"\n"), .notConnected)
  }

  func test_should_name_the_models_a_tool_is_missing_and_the_ones_that_are_gone() throws {
    let newModel = ServedChatModel(modelID: "Brand-New", contextWindowTokens: 1000, answersWithReasoning: false, acceptsImages: false)
    for tool in [CodingTool.pi, .grokCLI] {
      let connectedSettings = try plan(tool, settings: nil).settingsTextAfterConnecting
      XCTAssertEqual(
        try status(tool, settings: connectedSettings, models: [chatModels[1], newModel]),
        .outOfDate(missingModelIDs: ["Brand-New"], staleModelIDs: ["Ornith-1.5-35B.A3B"]), tool.rawValue)
    }
  }

  func test_should_call_a_changed_address_out_of_date_with_no_model_to_name() throws {
    let connectedSettings = try plan(.pi, settings: nil).settingsTextAfterConnecting
    let movedSource = CodingToolConnectionSource(channel: .stable, daemonPort: 7000)
    XCTAssertEqual(
      try CodingToolConnectionPlanner.status(for: .pi, currentSettingsText: connectedSettings, chatModels: chatModels, source: movedSource),
      .outOfDate(missingModelIDs: [], staleModelIDs: []))
  }

  func test_should_never_call_opencode_out_of_date_since_its_plugin_keeps_the_list() throws {
    XCTAssertEqual(try status(.openCode, settings: "{ \"plugins\": [\"opencode-astronomical\"] }", models: []), .upToDate)
  }

  func test_should_refuse_with_plain_words_when_nothing_can_be_connected() {
    XCTAssertThrowsError(try CodingToolConnectionPlanner.plan(for: .pi, currentSettingsText: nil, chatModels: [], source: stableSource)) {
      XCTAssertEqual($0 as? CodingToolConnectionError, .noChatModels)
    }
    XCTAssertThrowsError(try plan(.openCode, settings: "[not an object]")) {
      XCTAssertEqual($0 as? CodingToolConnectionError, .settingsFileNotUnderstood(tool: .openCode))
    }
    let halfMarkedSettings = "# >>> Astronomical models. Astronomical replaces everything down to the closing line. >>>\n[model.x]\n"
    XCTAssertThrowsError(try plan(.grokCLI, settings: halfMarkedSettings)) {
      XCTAssertEqual($0 as? CodingToolConnectionError, .settingsFileNotUnderstood(tool: .grokCLI))
    }
    XCTAssertTrue(CodingToolConnectionError.settingsFileNotUnderstood(tool: .grokCLI).explanation.contains("Grok CLI's settings file"))
  }
}
