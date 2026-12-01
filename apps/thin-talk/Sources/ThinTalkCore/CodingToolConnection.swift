import Foundation

/// Which app is connecting: the installed one or a build from source. The
/// two listen at different addresses, so each registers under its own name
/// and connecting one never overwrites the other.
public struct CodingToolConnectionSource: Equatable, Sendable {
  public let channel: ThinTalkChannel
  public let daemonPort: Int

  public init(channel: ThinTalkChannel, daemonPort: Int) {
    self.channel = channel
    self.daemonPort = daemonPort
  }

  public var openAIBaseURL: String { "http://127.0.0.1:\(daemonPort)/v1" }

  /// The provider name the tool files the models under.
  public var providerID: String { channel == .development ? "astronomical-development" : "astronomical" }

  /// The name shown beside the models in a tool's picker.
  public var providerDisplayName: String { channel == .development ? "Astronomical Development" : "Astronomical" }
}

/// What connecting one tool would change, worked out before anyone is asked.
public struct CodingToolConnectionPlan: Equatable, Sendable {
  public let tool: CodingTool
  /// The whole settings file after the change.
  public let settingsTextAfterConnecting: String
  /// Only what is added, for the person to read before saying yes.
  public let addedText: String
  /// One sentence saying what is added, completing "Astronomical will …".
  public let changeDescription: String
  /// What the person does next in the tool, in plain words.
  public let nextStep: String
  /// True when the file already holds the connection, so nothing is written.
  public let isAlreadyConnected: Bool

  public init(
    tool: CodingTool, settingsTextAfterConnecting: String, addedText: String, changeDescription: String, nextStep: String,
    isAlreadyConnected: Bool
  ) {
    self.tool = tool
    self.settingsTextAfterConnecting = settingsTextAfterConnecting
    self.addedText = addedText
    self.changeDescription = changeDescription
    self.nextStep = nextStep
    self.isAlreadyConnected = isAlreadyConnected
  }
}

/// How a tool's settings stand against the models the app serves now.
public enum CodingToolConnectionStatus: Equatable, Sendable {
  /// The tool's settings do not mention this app.
  case notConnected
  /// Connected, and connecting again would change nothing.
  case upToDate
  /// Connected, but the settings no longer match the app: models the app
  /// serves that the tool does not list, and models the tool still lists
  /// that the app no longer serves. Both can be empty when something else
  /// differs, such as the app's address.
  case outOfDate(missingModelIDs: [String], staleModelIDs: [String])
}

/// Why a tool could not be connected, in words for the person.
public enum CodingToolConnectionError: Error, Equatable, Sendable {
  case noChatModels
  case settingsFileNotUnderstood(tool: CodingTool)

  public var explanation: String {
    switch self {
    case .noChatModels:
      return "Astronomical has no chat model to offer yet. Download one first, then connect the tool."
    case .settingsFileNotUnderstood(let tool):
      return "\(tool.displayName)'s settings file is not in a shape Astronomical can safely change. Nothing was changed."
    }
  }
}
