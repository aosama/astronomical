import Foundation

/// How one use of a host tool ended, as the page receives it.
///
/// "Refused" means the user saw the sheet and said no. "Unavailable" means the
/// person was never asked (a tool outside the allowlist, no conversation, or no
/// visible window to ask on), so the page can tell the model the difference
/// instead of claiming a refusal nobody made.
public enum HostToolOutcome: Equatable, Sendable {
  /// The user allowed a tool that needs nothing more (conversation search).
  case approved
  /// The user said no on the sheet.
  case refused
  /// The page stopped the turn while the sheet or panel was up.
  case cancelled
  /// Nobody was asked; the reason says why.
  case unavailable(reason: String)

  /// The JSON object the bridge sends back to the page.
  public var bridgePayload: [String: String] {
    switch self {
    case .approved:
      return ["outcome": "approved"]
    case .refused:
      return ["outcome": "refused"]
    case .cancelled:
      return ["outcome": "cancelled"]
    case .unavailable(let reason):
      return ["outcome": "unavailable", "reason": reason]
    }
  }
}
