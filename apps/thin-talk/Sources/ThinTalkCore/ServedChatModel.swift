import Foundation

/// One chat model the running app serves, as a coding tool needs to know it.
public struct ServedChatModel: Equatable, Sendable {
  public let modelID: String
  public let contextWindowTokens: Int?
  public let answersWithReasoning: Bool
  public let acceptsImages: Bool

  public init(modelID: String, contextWindowTokens: Int?, answersWithReasoning: Bool, acceptsImages: Bool) {
    self.modelID = modelID
    self.contextWindowTokens = contextWindowTokens
    self.answersWithReasoning = answersWithReasoning
    self.acceptsImages = acceptsImages
  }

  /// The chat models in the app's `/v1/models` answer that a coding tool can
  /// use, in its order. Picture, speech, embedding and decision models are
  /// left out because a coding tool cannot talk to them. So are chat models
  /// that do not accept tools: a coding tool sends tools with every request,
  /// and the app refuses such a request, so listing one would put a model in
  /// the tool's picker that fails on its first message.
  public static func chatModels(inModelListJSON modelListData: Data) -> [ServedChatModel] {
    let modelList = try? JSONSerialization.jsonObject(with: modelListData) as? [String: Any]
    let modelEntries = modelList?["data"] as? [[String: Any]] ?? []
    var chatModels: [ServedChatModel] = []
    for modelEntry in modelEntries {
      let servedEndpoints = modelEntry["supported_endpoints"] as? [String] ?? []
      guard let modelID = modelEntry["id"] as? String, servedEndpoints.contains("/v1/chat/completions"),
        modelEntry["supports_tool_calls"] as? Bool == true
      else { continue }
      chatModels.append(
        ServedChatModel(
          modelID: modelID,
          contextWindowTokens: modelEntry["context_window"] as? Int,
          answersWithReasoning: modelEntry["supports_reasoning"] as? Bool ?? false,
          acceptsImages: (modelEntry["input_modalities"] as? [String] ?? []).contains("image")))
    }
    return chatModels
  }
}
