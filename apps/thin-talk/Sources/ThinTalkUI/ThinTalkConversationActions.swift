import AppKit
import ThinTalkCanvas

/// The conversation commands the menu bar and the toolbar share.
///
/// Menu items and toolbar buttons are target-action, so one object answers both
/// and the two can never drift apart. Each action forwards to the canvas; the
/// page decides whether there is anything to act on (no answer to copy, no
/// conversation to delete), so an action on an empty conversation does nothing.
/// The menu items are disabled while the window is closed, because the menu bar
/// can outlive it.
@MainActor
public final class ThinTalkConversationActions: NSObject, NSMenuItemValidation {
  private let commandController: CanvasCommandController
  private let zoomController: CanvasZoomController
  private let browserController: BrowserPaneController?
  /// The window these actions serve: confirmation sheets attach to it, and the
  /// menu items are enabled only while it is on screen. Weak because
  /// `ThinTalkConversationWindow` owns both the window and these actions.
  weak var hostWindow: NSWindow?

  public init(
    commandController: CanvasCommandController,
    zoomController: CanvasZoomController,
    browserController: BrowserPaneController? = nil
  ) {
    self.commandController = commandController
    self.zoomController = zoomController
    self.browserController = browserController
    super.init()
  }

  public func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
    guard hostWindow?.isVisible == true else { return false }
    guard let availability = commandController.commandAvailability else { return true }
    switch menuItem.action {
    case #selector(stopGenerating(_:)):
      return availability.isStreaming
    case #selector(copyLastAnswer(_:)):
      return availability.hasLastAnswer
    case #selector(speakLastAnswer(_:)):
      return availability.canSpeakLastAnswer
    case #selector(regenerateLastAnswer(_:)):
      return availability.canRegenerateLastAnswer
    case #selector(editLastMessage(_:)):
      return availability.canEditLastMessage
    case #selector(exportConversation(_:)), #selector(deleteConversation(_:)):
      return availability.hasActiveConversation
    default:
      return true
    }
  }

  @objc public func newChat(_ sender: Any?) {
    commandController.run(.newChat)
  }

  @objc public func toggleConversationSidebar(_ sender: Any?) {
    commandController.run(.toggleSidebar)
  }

  @objc public func stopGenerating(_ sender: Any?) {
    commandController.run(.stopGenerating)
  }

  @objc public func copyLastAnswer(_ sender: Any?) {
    commandController.run(.copyLastAnswer)
  }

  /// Conversation ▸ Speak Last Answer (⌥⌘S): speaks or toggles the latest answer.
  @objc public func speakLastAnswer(_ sender: Any?) {
    commandController.run(.speakLastAnswer)
  }

  /// Conversation ▸ Regenerate Last Answer (⌘R): regenerates the latest answer.
  @objc public func regenerateLastAnswer(_ sender: Any?) {
    commandController.run(.regenerateLastAnswer)
  }

  /// Conversation ▸ Edit Last Message (⌘↑): opens inline editing on the latest user message.
  @objc public func editLastMessage(_ sender: Any?) {
    commandController.run(.editLastMessage)
  }

  /// Conversation ▸ Search Conversations (⌘K): focuses the sidebar search box.
  @objc public func searchConversations(_ sender: Any?) {
    commandController.run(.searchConversations)
  }

  /// File ▸ Export… and the toolbar's Export button: the page opens its export
  /// sheet on the whole chat, or does nothing on an empty one.
  @objc public func exportConversation(_ sender: Any?) {
    commandController.run(.exportConversation)
  }

  /// Toggles the right-hand document/artifact canvas pane, hiding the browser if open.
  @objc public func toggleDocumentPane(_ sender: Any?) {
    browserController?.hide()
    commandController.run(.toggleDocumentPane)
  }

  /// Toggles the isolated side browser pane, closing the web document pane when opening.
  @objc public func toggleBrowserPane(_ sender: Any?) {
    guard let browserController else { return }
    if !browserController.model.isVisible {
      commandController.run(.closeDocumentPane)
    }
    browserController.toggle()
  }

  /// Opens the chat on `modelID`: "Chat with this model" on the Models page.
  public func selectChatModel(_ modelID: String) {
    commandController.selectChatModel(modelID)
  }

  /// Puts a draft in the message field; the person still presses Send.
  public func fillDraft(_ draftText: String) {
    commandController.fillDraft(draftText)
  }

  /// Has the next export written into `exportFolder` with no save panel.
  public func saveNextExportWithoutAsking(into exportFolder: URL) {
    commandController.saveNextExportWithoutAsking(into: exportFolder)
  }

  @objc public func focusMessageField(_ sender: Any?) {
    commandController.run(.focusComposer)
  }

  /// Edit ▸ Find… (⌘F): opens the in-conversation Find bar.
  @objc public func findInConversation(_ sender: Any?) {
    commandController.run(.findInConversation)
  }

  /// Edit ▸ Find Next (⌘G): steps to the next match in the transcript.
  @objc public func findNext(_ sender: Any?) {
    commandController.run(.findNext)
  }

  /// Edit ▸ Find Previous (⇧⌘G): steps to the previous match in the transcript.
  @objc public func findPrevious(_ sender: Any?) {
    commandController.run(.findPrevious)
  }

  /// Settings (⌘,): opens the chat window's Settings page, where the name,
  /// the installed models and whether Astro is shown each change on their own.
  @objc public func openSettings(_ sender: Any?) {
    commandController.run(.openSettings)
  }

  /// The Focus switch: hides Astro for a plain chat window, or brings Astro back.
  @objc public func toggleAstro(_ sender: Any?) {
    commandController.run(.toggleAstro)
  }

  @objc public func zoomIn(_ sender: Any?) {
    zoomController.zoomIn()
  }

  @objc public func zoomOut(_ sender: Any?) {
    zoomController.zoomOut()
  }

  @objc public func actualSize(_ sender: Any?) {
    zoomController.resetZoom()
  }

  /// Deleting is the one command that cannot be undone, so it asks first; the
  /// question is shared with the sidebar's right-click menu.
  @objc public func deleteConversation(_ sender: Any?) {
    let confirmation = DeleteConversationConfirmation.makeAlert()
    let deleteAfterConfirmation: (NSApplication.ModalResponse) -> Void = { [weak self] response in
      guard response == .alertFirstButtonReturn else { return }
      self?.commandController.run(.deleteConversation)
    }
    if let hostWindow {
      confirmation.beginSheetModal(for: hostWindow, completionHandler: deleteAfterConfirmation)
    } else {
      deleteAfterConfirmation(confirmation.runModal())
    }
  }
}
