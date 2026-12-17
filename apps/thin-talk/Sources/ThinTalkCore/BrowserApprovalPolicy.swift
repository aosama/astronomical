import Foundation

/// Validation policy for the embedded browser pane.
///
/// The model may only invoke the fixed allowlist of browser tools defined here,
/// against a valid public `http://` or `https://` origin inside an active
/// conversation. Every navigation is also gated by `WebPageAddressGuard` so
/// local or private addresses are rejected. No per-site approval sheet is shown;
/// the person can stop the agent at any time from the browser toolbar.
public struct BrowserApprovalPolicy: Sendable {
  /// Every browser tool the page may invoke through the embedded browser host.
  public static let allowedToolNames: Set<String> = [
    "browser_open",
    "browser_read",
    "browser_click",
    "browser_type",
    "browser_scroll",
    "browser_back",
  ]

  public enum Decision: Equatable, Sendable {
    case refuse(reason: String)
    case allow
  }

  public init() {}

  /// Normalizes a URL to its `scheme://host[:port]` origin, dropping default
  /// ports (80 for HTTP, 443 for HTTPS). Returns nil for non-HTTP(S) URLs.
  public static func origin(of url: URL) -> String? {
    guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" else {
      return nil
    }
    guard let host = url.host?.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "[].")), !host.isEmpty else {
      return nil
    }
    let formattedHost = host.contains(":") ? "[\(host)]" : host
    if let port = url.port {
      let isDefaultPort = (scheme == "http" && port == 80) || (scheme == "https" && port == 443)
      if !isDefaultPort {
        return "\(scheme)://\(formattedHost):\(port)"
      }
    }
    return "\(scheme)://\(formattedHost)"
  }

  /// Decides whether `toolName` may run against `origin` in `conversationID`.
  public static func decision(toolName: String, origin: String, conversationID: String) -> Decision {
    guard !conversationID.isEmpty else {
      return .refuse(reason: "no conversation is open")
    }
    guard allowedToolNames.contains(toolName) else {
      return .refuse(reason: "this browser tool is not available")
    }
    guard !origin.isEmpty else {
      return .refuse(reason: "no valid web origin was provided")
    }
    return .allow
  }
}
