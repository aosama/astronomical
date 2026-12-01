import Foundation

/// Connects Grok CLI by adding one `[model.<key>]` table a chat model to its
/// settings file, between two marker lines.
///
/// The markers are what make this safe on a file the person also edits by
/// hand: only the lines between them are ever replaced, so connecting again
/// refreshes Astronomical's models and leaves every other table, including
/// ones the person wrote for the same models, exactly as it was.
enum GrokCLIConnectionRecipe {
  static func plan(
    currentSettingsText: String?, chatModels: [ServedChatModel], source: CodingToolConnectionSource
  ) throws -> CodingToolConnectionPlan {
    guard !chatModels.isEmpty else { throw CodingToolConnectionError.noChatModels }
    let openingMarker = openingMarker(for: source)
    let closingMarker = closingMarker(for: source)
    let modelKeys = modelKeys(for: chatModels, source: source)
    let modelTables = zip(chatModels, modelKeys).map { modelTable(for: $0, key: $1, source: source) }.joined(separator: "\n\n")
    let managedBlock = "\(openingMarker)\n\(modelTables)\n\(closingMarker)"
    let settingsText = currentSettingsText ?? ""
    let settingsTextAfterConnecting: String
    if let openingRange = settingsText.range(of: openingMarker),
      let closingRange = settingsText.range(of: closingMarker, range: openingRange.upperBound..<settingsText.endIndex)
    {
      settingsTextAfterConnecting = settingsText.replacingCharacters(in: openingRange.lowerBound..<closingRange.upperBound, with: managedBlock)
    } else if settingsText.contains(openingMarker) {
      // An opening line with no closing line: the end of our part is unknown,
      // and guessing could delete the person's own tables.
      throw CodingToolConnectionError.settingsFileNotUnderstood(tool: .grokCLI)
    } else {
      let separator = settingsText.isEmpty ? "" : (settingsText.hasSuffix("\n") ? "\n" : "\n\n")
      settingsTextAfterConnecting = "\(settingsText)\(separator)\(managedBlock)\n"
    }
    return CodingToolConnectionPlan(
      tool: .grokCLI,
      settingsTextAfterConnecting: settingsTextAfterConnecting,
      addedText: managedBlock,
      changeDescription: "add its \(chatModels.count) chat \(chatModels.count == 1 ? "model" : "models") to Grok CLI's list of models",
      nextStep:
        "Start a new grok; one that is already open keeps its old list. \"grok models\" lists the new names, which all begin with \(source.providerID)-. To use one for a session: grok -m \(modelKeys[0]). After adding or removing a model in Astronomical, connect Grok CLI again to refresh the list.",
      isAlreadyConnected: settingsTextAfterConnecting == settingsText)
  }

  private static func openingMarker(for source: CodingToolConnectionSource) -> String {
    "# >>> \(source.providerDisplayName) models. Astronomical replaces everything down to the closing line. >>>"
  }

  private static func closingMarker(for source: CodingToolConnectionSource) -> String {
    "# <<< \(source.providerDisplayName) models <<<"
  }

  /// The model ids between this app's marker lines, or nil when the file has
  /// no such part.
  static func listedModelIDs(currentSettingsText: String?, source: CodingToolConnectionSource) -> [String]? {
    guard let currentSettingsText, let openingRange = currentSettingsText.range(of: openingMarker(for: source)),
      let closingRange = currentSettingsText.range(of: closingMarker(for: source), range: openingRange.upperBound..<currentSettingsText.endIndex)
    else { return nil }
    var listedModelIDs: [String] = []
    for managedLine in currentSettingsText[openingRange.upperBound..<closingRange.lowerBound].split(separator: "\n") {
      guard managedLine.hasPrefix("model = \""), managedLine.hasSuffix("\"") else { continue }
      listedModelIDs.append(String(managedLine.dropFirst("model = \"".count).dropLast()))
    }
    return listedModelIDs
  }

  /// The name `grok -m` selects: the provider, then the model's id reduced to
  /// lowercase letters, digits and hyphens so the table name needs no quotes.
  static func modelKey(for chatModel: ServedChatModel, source: CodingToolConnectionSource) -> String {
    var simplifiedID = ""
    for character in chatModel.modelID.lowercased() {
      let isPlain = character.isASCII && (character.isLetter || character.isNumber)
      if isPlain {
        simplifiedID.append(character)
      } else if !simplifiedID.hasSuffix("-") {
        simplifiedID.append("-")
      }
    }
    return "\(source.providerID)-\(simplifiedID.trimmingCharacters(in: CharacterSet(charactersIn: "-")))"
  }

  /// One name a model, in order. Two ids that differ only in punctuation
  /// reduce to the same name, and a table declared twice makes the whole
  /// file unreadable to Grok, so a repeat gets a number.
  static func modelKeys(for chatModels: [ServedChatModel], source: CodingToolConnectionSource) -> [String] {
    var timesUsedByKey: [String: Int] = [:]
    var modelKeys: [String] = []
    for chatModel in chatModels {
      let plainKey = modelKey(for: chatModel, source: source)
      let timesUsed = timesUsedByKey[plainKey, default: 0] + 1
      timesUsedByKey[plainKey] = timesUsed
      modelKeys.append(timesUsed == 1 ? plainKey : "\(plainKey)-\(timesUsed)")
    }
    return modelKeys
  }

  private static func modelTable(for chatModel: ServedChatModel, key: String, source: CodingToolConnectionSource) -> String {
    var tableLines = [
      "[model.\(key)]",
      "model = \(tomlString(chatModel.modelID))",
      "base_url = \(tomlString(source.openAIBaseURL))",
      "name = \(tomlString("\(chatModel.modelID) (\(source.providerDisplayName))"))",
    ]
    if let contextWindowTokens = chatModel.contextWindowTokens {
      // Grok compacts the conversation from this number and assumes 200,000
      // without it, which is wrong for most local models.
      tableLines.append("context_window = \(contextWindowTokens)")
    }
    // Without a key of its own, Grok sends the person's signed-in Grok token
    // to base_url. The app checks no key, so any placeholder keeps that token
    // off the local request.
    tableLines.append("api_key = \"local\"")
    return tableLines.joined(separator: "\n")
  }

  private static func tomlString(_ text: String) -> String {
    "\"\(text.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\""))\""
  }
}
