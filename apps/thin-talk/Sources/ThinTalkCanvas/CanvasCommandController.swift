import Foundation

/// Live availability of conversation commands reported by the page whenever its
/// state changes, so macOS menu items disable cleanly when nothing can run.
public struct ConversationCommandAvailability: Decodable, Equatable, Sendable {
  public let isStreaming: Bool
  public let hasLastAnswer: Bool
  public let canSpeakLastAnswer: Bool
  public let canEditLastMessage: Bool
  public let hasActiveConversation: Bool

  public init(
    isStreaming: Bool = false,
    hasLastAnswer: Bool = false,
    canSpeakLastAnswer: Bool = false,
    canEditLastMessage: Bool = false,
    hasActiveConversation: Bool = false
  ) {
    self.isStreaming = isStreaming
    self.hasLastAnswer = hasLastAnswer
    self.canSpeakLastAnswer = canSpeakLastAnswer
    self.canEditLastMessage = canEditLastMessage
    self.hasActiveConversation = hasActiveConversation
  }
}

/// Routes menu, toolbar and window commands to the live canvas, the same way
/// `CanvasZoomController` routes zoom: the canvas registers itself when the
/// hosting view hands the controller over, and every command is a no-op until
/// the canvas has a web view.
@MainActor
public final class CanvasCommandController {
  private weak var canvas: ConversationCanvasView?
  public private(set) var commandAvailability: ConversationCommandAvailability?

  public init() {}

  public func updateAvailability(_ availability: ConversationCommandAvailability) {
    commandAvailability = availability
  }

  public func run(_ pageCommand: CanvasPageCommand) {
    canvas?.runPageCommand(pageCommand)
  }

  /// Tells the page how far the native title bar reaches into it, in points.
  /// The window calls this after the title bar changes height (entering or
  /// leaving full screen); the canvas re-sends it after every zoom change.
  public func applyTitlebarInset(points insetPoints: Int, trailingPoints: Int? = nil) {
    canvas?.applyTitlebarInset(points: insetPoints, trailingPoints: trailingPoints)
  }

  /// Switches the page's chat to `modelID`.
  public func selectChatModel(_ modelID: String) {
    canvas?.selectChatModel(modelID)
  }

  /// Puts a draft in the page's message field without sending it.
  public func fillDraft(_ draftText: String) {
    canvas?.fillDraft(draftText)
  }

  /// Has the next export written into `exportFolder` with no save panel.
  public func saveNextExportWithoutAsking(into exportFolder: URL) {
    canvas?.saveNextExportWithoutAsking(into: exportFolder)
  }

  /// Stops transient host work (live microphone capture, running commands,
  /// open sheets) when the hosting window closes without releasing its view.
  public func cancelTransientActivity() {
    canvas?.cancelTransientActivity()
  }

  func attach(_ canvas: ConversationCanvasView) {
    self.canvas = canvas
  }
}
