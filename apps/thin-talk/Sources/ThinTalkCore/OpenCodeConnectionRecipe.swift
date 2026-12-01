import Foundation

/// Connects OpenCode by naming the Astronomical plugin in OpenCode's
/// settings. OpenCode fetches a named plugin itself when it next starts, and
/// the plugin then keeps the model list current, so this file never has to
/// hold model names and never goes stale when a model is added or removed.
enum OpenCodeConnectionRecipe {
  static let pluginPackageName = "opencode-astronomical"

  static func plan(currentSettingsText: String?, source: CodingToolConnectionSource) throws -> CodingToolConnectionPlan {
    let pluginEntry = pluginEntryText(for: source)
    let settingsText = currentSettingsText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false ? currentSettingsText : nil
    let settingsTextAfterConnecting: String
    var isAlreadyConnected = false
    if let settingsText {
      let settings = try JSONCText(settingsText)
      if let pluginEntries = try settings.arrayElementTexts(atPath: ["plugins"]) {
        isAlreadyConnected = pluginEntries.contains { $0.contains("\"\(pluginPackageName)\"") }
        settingsTextAfterConnecting =
          isAlreadyConnected ? settingsText : try settings.prependingArrayElement(atPath: ["plugins"], elementText: pluginEntry)
      } else {
        settingsTextAfterConnecting = try settings.settingValue(atPath: ["plugins"], to: "[\(pluginEntry)]")
      }
    } else {
      settingsTextAfterConnecting = "{\n  \"$schema\": \"https://opencode.ai/config.json\",\n  \"plugins\": [\(pluginEntry)]\n}\n"
    }
    return CodingToolConnectionPlan(
      tool: .openCode,
      settingsTextAfterConnecting: settingsTextAfterConnecting,
      addedText: "\"plugins\": [\(pluginEntry)]",
      changeDescription: "add its OpenCode plugin to OpenCode's list of plugins",
      nextStep:
        "Quit OpenCode and open it again. It downloads the plugin the first time, which needs the internet once. Then open the model picker with /models: the models are listed under \(source.providerDisplayName). OpenCode 2.3 or later is needed.",
      isAlreadyConnected: isAlreadyConnected)
  }

  /// The plugin asks the app for its models, so there is no list to go
  /// stale: an empty list when the plugin is named, nil when it is not.
  static func listedModelIDs(currentSettingsText: String?) throws -> [String]? {
    guard let currentSettingsText, !currentSettingsText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
    let pluginEntries = try JSONCText(currentSettingsText).arrayElementTexts(atPath: ["plugins"]) ?? []
    return pluginEntries.contains { $0.contains("\"\(pluginPackageName)\"") } ? [] : nil
  }

  /// The plugin looks for the installed app unless told otherwise, so a build
  /// from source has to say which app it is.
  private static func pluginEntryText(for source: CodingToolConnectionSource) -> String {
    guard source.channel == .development else { return "\"\(pluginPackageName)\"" }
    return "{ \"package\": \"\(pluginPackageName)\", \"options\": { \"channels\": [\"development\"] } }"
  }
}
