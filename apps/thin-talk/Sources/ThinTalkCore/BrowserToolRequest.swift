import Foundation

/// Validation error surfaced back to the model when a browser tool call passes
/// missing or malformed arguments.
public struct BrowserToolRequestError: Error, LocalizedError, Equatable, Sendable {
  public let message: String

  public init(_ message: String) {
    self.message = message
  }

  public var errorDescription: String? { message }
}

/// Vertical scroll direction for `browser_scroll`.
public enum BrowserScrollDirection: String, Equatable, Sendable {
  case up
  case down
}

/// One validated embedded-browser tool request decoded from the bridge payload.
public enum BrowserToolRequest: Equatable, Sendable {
  public static let defaultReadMaxCharacters = 12_000
  public static let minReadMaxCharacters = 1_000
  public static let maxReadMaxCharacters = 24_000
  public static let defaultScrollPixels = 600
  public static let minScrollPixels = 100
  public static let maxScrollPixels = 4_000

  case open(url: URL)
  case read(maxCharacters: Int)
  case click(reference: String)
  case type(reference: String, text: String, pressEnter: Bool)
  case scroll(direction: BrowserScrollDirection, amountPixels: Int)
  case back

  /// Validates reference labels produced by `BrowserPageScripts` (`e1`..`e9999`).
  private static func isValidReference(_ reference: String) -> Bool {
    guard reference.first == "e", (2...5).contains(reference.count) else { return false }
    return reference.dropFirst().allSatisfy { $0.isASCII && $0.isNumber }
  }

  public init(toolName: String, arguments: [String: Any]) throws {
    switch toolName {
    case "browser_open":
      let rawURL = try Self.requireNonEmptyString(arguments, key: "url")
      guard let url = URL(string: rawURL), let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" else {
        throw BrowserToolRequestError("url must be a valid http:// or https:// address.")
      }
      self = .open(url: url)
    case "browser_read":
      let requested = Self.optionalInt(arguments, key: "max_characters") ?? Self.defaultReadMaxCharacters
      let clamped = min(Self.maxReadMaxCharacters, max(Self.minReadMaxCharacters, requested))
      self = .read(maxCharacters: clamped)
    case "browser_click":
      let reference = try Self.requireReference(arguments)
      self = .click(reference: reference)
    case "browser_type":
      let reference = try Self.requireReference(arguments)
      guard let text = arguments["text"] as? String else {
        throw BrowserToolRequestError("text must be a string.")
      }
      let pressEnter = arguments["press_enter"] as? Bool ?? false
      self = .type(reference: reference, text: text, pressEnter: pressEnter)
    case "browser_scroll":
      let rawDirection = (arguments["direction"] as? String)?.lowercased() ?? "down"
      guard let direction = BrowserScrollDirection(rawValue: rawDirection) else {
        throw BrowserToolRequestError("direction must be \"up\" or \"down\".")
      }
      let requested = Self.optionalInt(arguments, key: "amount_pixels") ?? Self.defaultScrollPixels
      let clamped = min(Self.maxScrollPixels, max(Self.minScrollPixels, requested))
      self = .scroll(direction: direction, amountPixels: clamped)
    case "browser_back":
      self = .back
    default:
      throw BrowserToolRequestError("Unknown browser tool \"\(toolName)\".")
    }
  }

  /// Parses an address typed directly into the native browser URL bar, adding
  /// `https://` when the user omits the scheme.
  public static func userEnteredURL(from rawInput: String) -> URL? {
    let trimmed = rawInput.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty, !trimmed.contains(" ") else { return nil }
    let hasScheme = trimmed.contains("://")
    let candidate = hasScheme ? trimmed : "https://\(trimmed)"
    guard let url = URL(string: candidate), let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" else {
      return nil
    }
    guard let host = url.host, !host.isEmpty else { return nil }
    return url
  }

  private static func requireNonEmptyString(_ arguments: [String: Any], key: String) throws -> String {
    guard let value = arguments[key] as? String else {
      throw BrowserToolRequestError("\(key) must be a string.")
    }
    let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else {
      throw BrowserToolRequestError("\(key) must not be empty.")
    }
    return trimmed
  }

  private static func requireReference(_ arguments: [String: Any]) throws -> String {
    let reference = try requireNonEmptyString(arguments, key: "ref")
    guard Self.isValidReference(reference) else {
      throw BrowserToolRequestError("ref must be an element reference such as \"e1\" returned by browser_read.")
    }
    return reference
  }

  private static func optionalInt(_ arguments: [String: Any], key: String) -> Int? {
    if let intValue = arguments[key] as? Int {
      return intValue
    }
    if let doubleValue = arguments[key] as? Double, doubleValue.isFinite {
      return Int(doubleValue.rounded())
    }
    return nil
  }
}
