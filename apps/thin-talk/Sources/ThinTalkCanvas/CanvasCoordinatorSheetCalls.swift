import AppKit
import ThinTalkCore

/// The session calls that connect a coding tool or use the work folder.
///
/// Each may show a sheet, a panel or a menu and wait for the person, and
/// some then run for a while, so they run on the main thread as their own
/// task and settle when they are done. They live apart from the coordinator
/// because they are answered by their own hosts; this only routes.
extension CanvasCoordinator {
  static let sheetCallOps: Set<String> = [
    "connectCodingTool", "useWorkFolderTool", "workFolderState", "showWorkFolderMenu", "chooseFileToHandOver",
  ]

  func handleSheetCall(callID: String, op: String, payloadObject: [String: Any]?) {
    let toolName = payloadObject?["toolName"] as? String ?? ""
    let conversationID = payloadObject?["conversationID"] as? String ?? ""
    Task { @MainActor [weak self] in
      guard let self else { return }
      let answer: [String: String]
      switch op {
      case "connectCodingTool":
        answer = await self.codingToolConnector.perform(toolName: toolName, action: payloadObject?["action"] as? String ?? "", callID: callID)
      case "useWorkFolderTool":
        answer = await self.workFolderToolHost.perform(
          toolName: toolName, arguments: payloadObject?["arguments"] as? [String: Any] ?? [:], conversationID: conversationID, callID: callID)
      case "chooseFileToHandOver":
        answer = await self.workFolderToolHost.chooseFileToHandOver(
          picturesOnly: payloadObject?["kind"] as? String == "picture", conversationID: conversationID, callID: callID)
      case "showWorkFolderMenu":
        if let webView = self.webViewProvider() {
          answer = await self.workFolderToolHost.showFolderMenu(conversationID: conversationID, in: webView)
        } else {
          answer = self.workFolderToolHost.folderState(conversationID: conversationID)
        }
      default:
        answer = self.workFolderToolHost.folderState(conversationID: conversationID)
      }
      let encodedAnswer = Result { try self.encodedJSONString(answer) }
        .mapError { SessionBridgeFailure(message: "\(op) could not encode its answer: \($0)") }
      self.settleSessionCall(callID: callID, outcome: encodedAnswer.map { Optional($0) })
    }
  }
}
