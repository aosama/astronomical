import Foundation

/// Works out what connecting a coding tool would change, from the tool's
/// settings as they are now and the chat models the app serves. It reads and
/// writes nothing, so every recipe can be tested on text alone.
public enum CodingToolConnectionPlanner {
  /// Whether a tool is connected and still matches the app. "Up to date"
  /// is decided by the recipe itself: connecting again would write the
  /// same text. The model lists only explain a mismatch.
  public static func status(
    for tool: CodingTool,
    currentSettingsText: String?,
    chatModels: [ServedChatModel],
    source: CodingToolConnectionSource
  ) throws -> CodingToolConnectionStatus {
    let listedModelIDs: [String]?
    do {
      switch tool {
      case .openCode:
        listedModelIDs = try OpenCodeConnectionRecipe.listedModelIDs(currentSettingsText: currentSettingsText)
      case .pi:
        listedModelIDs = try PiConnectionRecipe.listedModelIDs(currentSettingsText: currentSettingsText, source: source)
      case .grokCLI:
        listedModelIDs = GrokCLIConnectionRecipe.listedModelIDs(currentSettingsText: currentSettingsText, source: source)
      }
    } catch is JSONCTextError {
      throw CodingToolConnectionError.settingsFileNotUnderstood(tool: tool)
    }
    guard let listedModelIDs else { return .notConnected }
    let connectionPlan = try plan(for: tool, currentSettingsText: currentSettingsText, chatModels: chatModels, source: source)
    if connectionPlan.isAlreadyConnected { return .upToDate }
    let servedModelIDs = chatModels.map(\.modelID)
    return .outOfDate(
      missingModelIDs: servedModelIDs.filter { !listedModelIDs.contains($0) },
      staleModelIDs: listedModelIDs.filter { !servedModelIDs.contains($0) })
  }

  public static func plan(
    for tool: CodingTool,
    currentSettingsText: String?,
    chatModels: [ServedChatModel],
    source: CodingToolConnectionSource
  ) throws -> CodingToolConnectionPlan {
    do {
      switch tool {
      case .openCode:
        return try OpenCodeConnectionRecipe.plan(currentSettingsText: currentSettingsText, source: source)
      case .pi:
        return try PiConnectionRecipe.plan(currentSettingsText: currentSettingsText, chatModels: chatModels, source: source)
      case .grokCLI:
        return try GrokCLIConnectionRecipe.plan(currentSettingsText: currentSettingsText, chatModels: chatModels, source: source)
      }
    } catch is JSONCTextError {
      throw CodingToolConnectionError.settingsFileNotUnderstood(tool: tool)
    }
  }
}
