import AppKit
import Foundation

/// Routes action envelopes (`copy`, `openExternal`, generated-image save/copy,
/// `restartEngine`) from the chat shell. Separated from `ConversationCanvasView`
/// to keep the coordinator file compact.
extension CanvasCoordinator {
  func handleAction(_ envelope: [String: Any]) {
    guard let action = envelope["action"] as? String else { return }
    switch action {
    case "copy":
      let copiedDetail = (envelope["detail"] as? String) ?? ""
      NSPasteboard.general.clearContents()
      NSPasteboard.general.setString(copiedDetail, forType: .string)
    case "openExternal":
      guard let rawURL = envelope["detail"] as? String,
            let externalURL = CanvasSecurityPolicy.externalURL(fromRawValue: rawURL)
      else {
        NSLog("ThinTalk canvas: refusing to open unapproved external URL")
        return
      }
      NSWorkspace.shared.open(externalURL)
    case "saveGeneratedImage", "copyGeneratedImage":
      guard let imageName = envelope["detail"] as? String,
            let imageURL = generatedImageStore.fileURL(forImageName: imageName)
      else {
        NSLog("ThinTalk canvas: no stored picture to \(action)")
        return
      }
      if action == "saveGeneratedImage" {
        GeneratedImageSharing.saveCopy(of: imageURL, from: webViewProvider()?.window)
      } else {
        GeneratedImageSharing.copyToPasteboard(imageURL)
      }
    case "restartEngine":
      restartEngine?()
    default:
      NSLog("ThinTalk canvas: ignoring unknown action: \(action)")
    }
  }
}
