import Foundation

/// Connects Pi by adding Astronomical as a provider in Pi's model file, with
/// one entry a chat model. Pi reads its models only from this file, so the
/// entries are written out; connecting again refreshes them.
enum PiConnectionRecipe {
  static func plan(
    currentSettingsText: String?, chatModels: [ServedChatModel], source: CodingToolConnectionSource
  ) throws -> CodingToolConnectionPlan {
    guard !chatModels.isEmpty else { throw CodingToolConnectionError.noChatModels }
    let providerText = try providerText(chatModels: chatModels, source: source)
    let settingsText = currentSettingsText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false ? currentSettingsText : nil
    let settings = try JSONCText(settingsText ?? "{}\n")
    let providerPath = ["providers", source.providerID]
    let isAlreadyConnected = try settings.valueText(atPath: providerPath) == providerText
    return CodingToolConnectionPlan(
      tool: .pi,
      settingsTextAfterConnecting: try settings.settingValue(atPath: providerPath, to: providerText),
      addedText: "\"\(source.providerID)\": \(providerText)",
      changeDescription: "add its \(chatModels.count) chat \(chatModels.count == 1 ? "model" : "models") to Pi's list of models",
      nextStep:
        "Start pi again. Choose a model with /model: they are listed under \(source.providerID). After adding or removing a model in Astronomical, connect Pi again to refresh the list.",
      isAlreadyConnected: isAlreadyConnected)
  }

  /// The model ids under this app's provider, or nil when Pi has no such
  /// provider.
  static func listedModelIDs(currentSettingsText: String?, source: CodingToolConnectionSource) throws -> [String]? {
    guard let currentSettingsText, !currentSettingsText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      let providerText = try JSONCText(currentSettingsText).valueText(atPath: ["providers", source.providerID])
    else { return nil }
    let provider = try? JSONSerialization.jsonObject(with: Data(providerText.utf8), options: [.json5Allowed]) as? [String: Any]
    let modelEntries = provider?["models"] as? [[String: Any]] ?? []
    return modelEntries.compactMap { $0["id"] as? String }
  }

  /// The provider as Pi's model file wants it. The three "compat" values are
  /// each measured: the app's chat endpoint refuses the `store` option, the
  /// `strict` field of a tool definition and the `developer` role, and Pi
  /// sends all three unless told not to.
  private static func providerText(chatModels: [ServedChatModel], source: CodingToolConnectionSource) throws -> String {
    var modelEntries: [[String: Any]] = []
    for chatModel in chatModels {
      var modelEntry: [String: Any] = [
        "id": chatModel.modelID,
        "name": chatModel.modelID,
        "reasoning": chatModel.answersWithReasoning,
        "input": chatModel.acceptsImages ? ["text", "image"] : ["text"],
      ]
      if let contextWindowTokens = chatModel.contextWindowTokens {
        modelEntry["contextWindow"] = contextWindowTokens
      }
      modelEntries.append(modelEntry)
    }
    let provider: [String: Any] = [
      "baseUrl": source.openAIBaseURL,
      "api": "openai-completions",
      // Pi refuses a provider without a key; the app checks none, so this is
      // a placeholder and not a secret.
      "apiKey": "astronomical",
      "compat": ["supportsStore": false, "supportsStrictMode": false, "supportsDeveloperRole": false],
      "models": modelEntries,
    ]
    let providerData = try JSONSerialization.data(withJSONObject: provider, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    // The provider sits two levels down in the file, so its lines are moved
    // in to match.
    return String(decoding: providerData, as: UTF8.self).replacingOccurrences(of: "\n", with: "\n    ")
  }
}
