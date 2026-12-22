import Foundation

/// Canonical bundle `Info.plist` keys, channel defaults, and loopback URL builder
/// shared by every Astronomical macOS executable (`astronomical-app`,
/// `astronomical-menu`, and standalone `ThinTalk`).
///
/// Kept in its own Foundation-only target so the menu-bar login-item agent and
/// the chat window read identical bundle metadata without linking UI frameworks
/// into the agent process.
public struct BundledApplicationMetadata: Equatable, Sendable {
  /// Mirrors `STABLE_LOOPBACK_PORT` in
  /// `crates/foundation/config/src/astronomical_runtime_instance.rs`.
  public static let stableDaemonPort = 6732
  /// Mirrors `DEVELOPMENT_LOOPBACK_PORT` in
  /// `crates/foundation/config/src/astronomical_runtime_instance.rs`.
  public static let developmentDaemonPort = 6733
  public static let stableStateDirectoryName = ".astronomical"
  public static let developmentStateDirectoryName = ".astronomical-dev"

  public let rawChannel: String?
  public let configuredDaemonPort: Int?
  public let configuredStateDirectoryName: String?
  public let version: String
  public let buildNumber: String
  public let commit: String
  public let isDirty: Bool
  public let applicationGroupIdentifier: String?

  public static func read(from bundle: Bundle) -> BundledApplicationMetadata {
    BundledApplicationMetadata(
      rawChannel: bundle.object(forInfoDictionaryKey: "AstronomicalChannel") as? String,
      configuredDaemonPort: bundle.object(forInfoDictionaryKey: "AstronomicalDaemonPort") as? Int,
      configuredStateDirectoryName: bundle.object(
        forInfoDictionaryKey: "AstronomicalStateDirectoryName") as? String,
      version: (bundle.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String)
        ?? "unknown",
      buildNumber: (bundle.object(forInfoDictionaryKey: "CFBundleVersion") as? String) ?? "0",
      commit: (bundle.object(forInfoDictionaryKey: "AstronomicalBuildCommit") as? String)
        ?? "unknown",
      isDirty: (bundle.object(forInfoDictionaryKey: "AstronomicalBuildDirty") as? Bool) ?? false,
      applicationGroupIdentifier: bundle.object(
        forInfoDictionaryKey: "AstronomicalApplicationGroupIdentifier") as? String
    )
  }

  public static func daemonEndpointURL(
    daemonPort: Int,
    path: String,
    requiresLeadingSlash: Bool = false
  ) -> URL? {
    if requiresLeadingSlash, !path.hasPrefix("/") {
      return nil
    }
    return URL(string: "http://127.0.0.1:\(daemonPort)\(path)")
  }
}
