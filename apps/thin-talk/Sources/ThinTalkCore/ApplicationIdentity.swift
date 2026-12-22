import AstronomicalApplicationIdentity
import Foundation

/// The runtime channel a thin chat app is built for. Each channel talks to an
/// isolated daemon state directory and a distinct local port.
public enum ThinTalkChannel: String, Equatable, Sendable {
  case stable
  case development

  /// The Stable build connects to the production channel; the Development build
  /// to the isolated test channel.
  public var displayName: String { self == .development ? "Development" : "Stable" }

  /// The state directory this channel owns under the home directory.
  public var stateDirectoryName: String {
    self == .development
      ? BundledApplicationMetadata.developmentStateDirectoryName
      : BundledApplicationMetadata.stableStateDirectoryName
  }

  /// The default daemon port for this channel.
  public var defaultDaemonPort: Int {
    self == .development
      ? BundledApplicationMetadata.developmentDaemonPort
      : BundledApplicationMetadata.stableDaemonPort
  }
}

/// Immutable application identity injected by the app bundle and shared by every
/// local boundary. It is built from the Info.plist, never from the host machine,
/// so channel, daemon port, and state directory share one bundled identity.
public struct ThinTalkApplicationIdentity: Equatable, Sendable {
  public let channel: ThinTalkChannel
  public let daemonPort: Int
  public let stateDirectoryName: String
  public let version: String
  public let buildNumber: String
  public let commit: String
  public let isDirty: Bool
  /// A privacy-safe, home-relative label for the connected channel's state
  /// directory, never the caller's absolute home directory. The chat client
  /// compares it with what the engine reports. A direct build's engine keeps
  /// its state in the home dot-folder this identity names; a store build's
  /// keeps it in an app group container, which the host application knows
  /// and passes in.
  public let expectedServerStateDirectory: String

  public static func current(bundle: Bundle = .main) -> ThinTalkApplicationIdentity {
    let bundledMetadata = BundledApplicationMetadata.read(from: bundle)
    let channel =
      bundledMetadata.rawChannel.flatMap(ThinTalkChannel.init(rawValue:)) ?? .development
    return ThinTalkApplicationIdentity(
      channel: channel,
      daemonPort: bundledMetadata.configuredDaemonPort ?? channel.defaultDaemonPort,
      stateDirectoryName: bundledMetadata.configuredStateDirectoryName ?? channel.stateDirectoryName,
      version: bundledMetadata.version,
      buildNumber: bundledMetadata.buildNumber,
      commit: bundledMetadata.commit,
      isDirty: bundledMetadata.isDirty
    )
  }

  /// Designated initializer covering every identity field.
  public init(
    channel: ThinTalkChannel,
    daemonPort: Int,
    stateDirectoryName: String,
    version: String,
    buildNumber: String,
    commit: String,
    isDirty: Bool,
    expectedServerStateDirectory: String? = nil
  ) {
    self.channel = channel
    self.daemonPort = daemonPort
    self.stateDirectoryName = stateDirectoryName
    if let expectedServerStateDirectory {
      self.expectedServerStateDirectory = expectedServerStateDirectory
    } else {
      self.expectedServerStateDirectory = "~/\(stateDirectoryName)"
    }
    self.version = version
    self.buildNumber = buildNumber
    self.commit = commit
    self.isDirty = isDirty
  }

  /// Builds an identity from a bare port, primarily for tests.
  public init(channel: ThinTalkChannel, daemonPort: Int) {
    self.init(
      channel: channel,
      daemonPort: daemonPort,
      stateDirectoryName: channel.stateDirectoryName,
      version: "0.1.0",
      buildNumber: "1",
      commit: "test",
      isDirty: false
    )
  }

  /// Resolves the public endpoint URL for one REST path on this channel's
  /// daemon. Public endpoints need no authentication.
  public func endpointURL(path: String) throws -> URL {
    guard let endpointURL = BundledApplicationMetadata.daemonEndpointURL(
      daemonPort: daemonPort,
      path: path,
      requiresLeadingSlash: true
    ) else {
      throw ThinTalkEndpointError.invalidEndpoint
    }
    return endpointURL
  }

  /// Names the channel on screen, because the two channels' windows otherwise look
  /// identical and it was impossible to tell which instance a chat was talking to.
  /// Stable keeps the plain name, since it is the product people install.
  /// The name is the product's, not this module's: "Thin Talk" is never
  /// introduced to the person, so a window carrying it in the Window menu
  /// and Mission Control read as some other program (issue #2204).
  public var windowTitle: String { channel == .development ? "Astronomical Development" : "Astronomical" }
}

/// An endpoint path the identity cannot turn into a daemon URL.
public enum ThinTalkEndpointError: Error, Equatable, Sendable {
  case invalidEndpoint
}
