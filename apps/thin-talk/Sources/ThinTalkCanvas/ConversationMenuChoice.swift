import Foundation

/// What the user picked from a sidebar conversation's right-click menu, as the
/// page receives it.
public enum ConversationMenuChoice: String, Sendable {
  case pin
  case unpin
  case archive
  case unarchive
  case rename
  /// Opens the conversation and its export sheet.
  case export
  /// Chosen and confirmed on the delete sheet.
  case delete
  /// The menu closed without a choice, or the delete sheet was cancelled.
  case dismissed
}
