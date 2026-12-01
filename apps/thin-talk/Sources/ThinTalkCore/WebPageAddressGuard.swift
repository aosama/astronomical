import Foundation

/// Decides whether the `fetch` tool may open an address: only pages on the
/// public internet.
///
/// A model that was handed a hostile page or file could otherwise use
/// `fetch` to reach what sits behind the person's router (a printer's admin
/// page, a home server, the Mac's own services) or a cloud machine's
/// metadata address. The name is checked first, then every address it
/// resolves to, so a public-looking name that points inside is refused too.
///
/// The check resolves the name once and URLSession resolves it again when
/// it connects, so a name server that answers differently the second time
/// could still slip through. Connecting to the checked address directly
/// would close that, but breaks certificate checks for HTTPS, which matters
/// more for a student reading documentation.
public enum WebPageAddressGuard {
  /// Names that never leave the Mac or the local network.
  static let localNameSuffixes = [".localhost", ".local", ".home.arpa", ".internal", ".lan"]

  /// Why the address may not be opened, or nil when it may.
  public static func reasonNotToOpen(_ pageURL: URL) -> String? {
    guard let scheme = pageURL.scheme?.lowercased(), ["http", "https"].contains(scheme) else {
      return "Only http:// and https:// pages can be opened."
    }
    guard let hostName = pageURL.host?.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "[].")), !hostName.isEmpty else {
      return "That address names no site."
    }
    let localRefusal = "\(hostName) is on this Mac or its local network, and fetch opens only pages on the public internet."
      + " To check a program running on this Mac, run curl in a command instead."
    // A name with no dot (`router`, `nas`) is looked up on the local network.
    let isSingleLabelName = !hostName.contains(".") && !hostName.contains(":")
    if hostName == "localhost" || isSingleLabelName || localNameSuffixes.contains(where: { hostName.hasSuffix($0) }) {
      return localRefusal
    }
    let resolvedAddresses = internetAddresses(of: hostName)
    guard !resolvedAddresses.isEmpty else {
      return "\(hostName) could not be found. Check the address is spelled right and the Mac is online."
    }
    return resolvedAddresses.allSatisfy(isPublic) ? nil : localRefusal
  }

  /// Every address the name resolves to, each as its raw bytes: 4 for
  /// IPv4, 16 for IPv6. An address written out (1.2.3.4 or ::1) comes back
  /// as itself without asking a name server.
  static func internetAddresses(of hostName: String) -> [[UInt8]] {
    var lookupHints = addrinfo()
    lookupHints.ai_socktype = SOCK_STREAM
    var firstAddressInfo: UnsafeMutablePointer<addrinfo>?
    guard getaddrinfo(hostName, nil, &lookupHints, &firstAddressInfo) == 0 else { return [] }
    defer { freeaddrinfo(firstAddressInfo) }
    var resolvedAddresses: [[UInt8]] = []
    var currentAddressInfo = firstAddressInfo
    while let addressInfo = currentAddressInfo?.pointee {
      if let socketAddress = addressInfo.ai_addr {
        if addressInfo.ai_family == AF_INET {
          var ipv4Address = socketAddress.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee.sin_addr }
          resolvedAddresses.append(withUnsafeBytes(of: &ipv4Address) { Array($0) })
        } else if addressInfo.ai_family == AF_INET6 {
          var ipv6Address = socketAddress.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee.sin6_addr }
          resolvedAddresses.append(withUnsafeBytes(of: &ipv6Address) { Array($0) })
        }
      }
      currentAddressInfo = addressInfo.ai_next
    }
    return resolvedAddresses
  }

  /// Whether an address is on the public internet. Everything else is
  /// refused: this Mac, private networks, link-local (where cloud metadata
  /// lives), carrier-grade NAT, multicast and reserved ranges.
  public static func isPublic(_ addressBytes: [UInt8]) -> Bool {
    if addressBytes.count == 4 { return isPublicIPv4(addressBytes) }
    guard addressBytes.count == 16 else { return false }
    // IPv4 carried inside IPv6 (::ffff:a.b.c.d, or the NAT64 prefix
    // 64:ff9b::/96) reaches the IPv4 address it carries.
    let carriedIPv4Prefixes: [[UInt8]] = [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF], [0, 0x64, 0xFF, 0x9B, 0, 0, 0, 0, 0, 0, 0, 0]]
    if carriedIPv4Prefixes.contains(Array(addressBytes.prefix(12))) {
      return isPublicIPv4(Array(addressBytes.suffix(4)))
    }
    let firstByte = addressBytes[0]
    // Global unicast is 2000::/3; everything outside it (::1, ::, fc00::/7
    // unique-local, fe80::/10 link-local, ff00::/8 multicast) stays inside.
    return firstByte & 0xE0 == 0x20
  }

  static func isPublicIPv4(_ addressBytes: [UInt8]) -> Bool {
    let (first, second) = (addressBytes[0], addressBytes[1])
    switch first {
    case 0, 10, 127: return false
    case 100 where (64...127).contains(second): return false
    case 169 where second == 254: return false
    case 172 where (16...31).contains(second): return false
    case 192 where second == 168: return false
    case 192 where second == 0 && addressBytes[2] == 0: return false
    case 198 where second == 18 || second == 19: return false
    case 224...255: return false
    default: return true
    }
  }
}

/// Checks each redirect a page asks for against the same rule as the first
/// address, so a public page cannot send `fetch` to one inside the network.
final class WebPageRedirectGuard: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
  private let lock = NSLock()
  private var storedRefusal: String?

  /// Why a redirect was refused, once one was.
  var refusal: String? {
    lock.lock()
    defer { lock.unlock() }
    return storedRefusal
  }

  func urlSession(
    _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest
  ) async -> URLRequest? {
    guard let redirectURL = request.url else { return nil }
    guard let reasonNotToFollow = WebPageAddressGuard.reasonNotToOpen(redirectURL) else { return request }
    lock.withLock {
      storedRefusal = "The page sent fetch on to \(redirectURL.absoluteString), which was not opened: \(reasonNotToFollow)"
    }
    return nil
  }
}
