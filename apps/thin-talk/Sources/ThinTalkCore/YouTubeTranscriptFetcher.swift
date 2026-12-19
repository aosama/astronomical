import Foundation

/// Cached caption cues for one video and language so paginated follow-up calls
/// (`offset_characters > 0`) return immediately without re-hitting YouTube or
/// risking HTTP 429 rate limits mid-read.
private final class YouTubeTranscriptCache: @unchecked Sendable {
  struct Entry {
    let metadata: YouTubePlayerMetadata
    let track: YouTubeCaptionTrack
    let cues: [YouTubeCaptionCue]
    let storedAt: Date
  }

  static let shared = YouTubeTranscriptCache()
  private static let timeToLiveSeconds: TimeInterval = 10 * 60
  private static let maximumEntries = 16

  private let lock = NSLock()
  private var entriesByKey: [String: Entry] = [:]
  private var keyOrder: [String] = []

  func lookup(videoID: String, preferredLanguage: String?) -> Entry? {
    let key = cacheKey(videoID: videoID, preferredLanguage: preferredLanguage)
    lock.lock()
    defer { lock.unlock() }
    guard let entry = entriesByKey[key] else { return nil }
    if Date().timeIntervalSince(entry.storedAt) > Self.timeToLiveSeconds {
      entriesByKey.removeValue(forKey: key)
      keyOrder.removeAll { $0 == key }
      return nil
    }
    return entry
  }

  func store(_ entry: Entry, videoID: String, preferredLanguage: String?) {
    let key = cacheKey(videoID: videoID, preferredLanguage: preferredLanguage)
    lock.lock()
    defer { lock.unlock() }
    entriesByKey[key] = entry
    keyOrder.removeAll { $0 == key }
    keyOrder.append(key)
    while keyOrder.count > Self.maximumEntries {
      let oldestKey = keyOrder.removeFirst()
      entriesByKey.removeValue(forKey: oldestKey)
    }
  }

  private func cacheKey(videoID: String, preferredLanguage: String?) -> String {
    "\(videoID)|\(preferredLanguage?.lowercased() ?? "")"
  }
}

/// Downloads a YouTube video's public caption track using only Foundation's
/// `URLSession` (no external CLIs, Python, or third-party packages).
///
/// Reuses `WebPageAddressGuard` and `WebPageRedirectGuard`, caps every HTTP
/// response body, and runs against an ephemeral session so no cookies are
/// persisted.
public struct YouTubeTranscriptFetcher: Sendable {
  public static let maximumPayloadBytes = 4 * 1024 * 1024
  private static let timeoutSeconds: TimeInterval = 20
  private static let playerEndpoint = URL(string: "https://www.youtube.com/youtubei/v1/player?prettyPrint=false")!

  private struct ClientProfile: Sendable {
    let clientName: String
    let clientVersion: String
    let userAgent: String
    let extraClientFields: [String: String]
    let extraHeaders: [String: String]
  }

  private static let clientProfiles: [ClientProfile] = [
    ClientProfile(
      clientName: "IOS",
      clientVersion: "20.10.4",
      userAgent: "com.google.ios.youtube/20.10.4 (iPhone16,2; U; CPU iOS 18_3_2 like Mac OS X;)",
      extraClientFields: ["deviceMake": "Apple", "deviceModel": "iPhone16,2", "hl": "en"],
      extraHeaders: [:]),
    ClientProfile(
      clientName: "ANDROID",
      clientVersion: "20.10.38",
      userAgent: "com.google.android.youtube/20.10.38 (Linux; U; Android 11) gzip",
      extraClientFields: ["hl": "en"],
      extraHeaders: ["X-YouTube-Client-Name": "3", "X-YouTube-Client-Version": "20.10.38"]),
  ]

  private let session: URLSession

  public init(session: URLSession = URLSession(configuration: .ephemeral)) {
    self.session = session
  }

  /// Fetches and formats the transcript described by `request`.
  public func fetchTranscript(for request: YouTubeTranscriptRequest) async throws -> String {
    if let cached = YouTubeTranscriptCache.shared.lookup(videoID: request.videoID, preferredLanguage: request.preferredLanguage) {
      return YouTubeTranscript.formatTranscript(
        videoID: request.videoID,
        metadata: cached.metadata,
        track: cached.track,
        cues: cached.cues,
        includeTimestamps: request.includeTimestamps,
        offsetCharacters: request.offsetCharacters,
        maxCharacters: request.maxCharacters)
    }
    var lastError: Error = YouTubeTranscriptError("Could not load captions for this video.")
    for profile in Self.clientProfiles {
      do {
        if let formatted = try await fetchUsingProfile(profile, request: request) {
          return formatted
        }
      } catch let error as YouTubeTranscriptError {
        lastError = error
      } catch {
        lastError = YouTubeTranscriptError("Network error while fetching transcript: \(error.localizedDescription)")
      }
    }
    throw lastError
  }

  private func fetchUsingProfile(_ profile: ClientProfile, request: YouTubeTranscriptRequest) async throws -> String? {
    let metadata = try await fetchPlayerMetadata(videoID: request.videoID, profile: profile)
    guard !metadata.tracks.isEmpty else {
      throw YouTubeTranscriptError("This video has no caption tracks available.")
    }
    guard let track = YouTubeTranscript.selectTrack(from: metadata.tracks, preferredLanguage: request.preferredLanguage) else {
      let available = metadata.tracks.map(\.languageCode).joined(separator: ", ")
      throw YouTubeTranscriptError("No captions found for language \"\(request.preferredLanguage ?? "")\". Available languages: \(available).")
    }
    guard YouTubeTranscript.isAllowedTrackURL(track.baseURL) else {
      throw YouTubeTranscriptError("Refused to download captions from an unexpected host.")
    }
    let cues = try await fetchCues(from: track.baseURL, userAgent: profile.userAgent)
    guard !cues.isEmpty else {
      return nil
    }
    YouTubeTranscriptCache.shared.store(
      YouTubeTranscriptCache.Entry(metadata: metadata, track: track, cues: cues, storedAt: Date()),
      videoID: request.videoID,
      preferredLanguage: request.preferredLanguage)
    return YouTubeTranscript.formatTranscript(
      videoID: request.videoID,
      metadata: metadata,
      track: track,
      cues: cues,
      includeTimestamps: request.includeTimestamps,
      offsetCharacters: request.offsetCharacters,
      maxCharacters: request.maxCharacters)
  }

  private func fetchPlayerMetadata(videoID: String, profile: ClientProfile) async throws -> YouTubePlayerMetadata {
    var clientFields: [String: Any] = [
      "clientName": profile.clientName,
      "clientVersion": profile.clientVersion,
    ]
    for (key, value) in profile.extraClientFields {
      clientFields[key] = value
    }
    let bodyObject: [String: Any] = [
      "context": ["client": clientFields],
      "videoId": videoID,
    ]
    var urlRequest = URLRequest(url: Self.playerEndpoint)
    urlRequest.httpMethod = "POST"
    urlRequest.timeoutInterval = Self.timeoutSeconds
    urlRequest.httpBody = try JSONSerialization.data(withJSONObject: bodyObject)
    urlRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
    urlRequest.setValue(profile.userAgent, forHTTPHeaderField: "User-Agent")
    for (header, value) in profile.extraHeaders {
      urlRequest.setValue(value, forHTTPHeaderField: header)
    }
    let data = try await sendGuardedRequest(urlRequest)
    return try YouTubeTranscript.parsePlayerResponse(data)
  }

  private func fetchCues(from baseURL: URL, userAgent: String) async throws -> [YouTubeCaptionCue] {
    for candidateURL in candidateTrackURLs(from: baseURL) {
      var trackRequest = URLRequest(url: candidateURL)
      trackRequest.timeoutInterval = Self.timeoutSeconds
      trackRequest.setValue(userAgent, forHTTPHeaderField: "User-Agent")
      let data = try await sendGuardedRequest(trackRequest)
      if data.isEmpty { continue }
      let cues = try YouTubeTranscript.parseCaptionPayload(data)
      if !cues.isEmpty { return cues }
    }
    return []
  }

  private func candidateTrackURLs(from baseURL: URL) -> [URL] {
    guard var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: false) else {
      return [baseURL]
    }
    var items = (components.queryItems ?? []).filter { $0.name != "fmt" }
    items.append(URLQueryItem(name: "fmt", value: "json3"))
    components.queryItems = items
    if let json3URL = components.url, json3URL != baseURL {
      return [json3URL, baseURL]
    }
    return [baseURL]
  }

  private func sendGuardedRequest(_ request: URLRequest) async throws -> Data {
    guard let url = request.url else {
      throw YouTubeTranscriptError("Missing request URL.")
    }
    if let refusal = WebPageAddressGuard.reasonNotToOpen(url) {
      throw YouTubeTranscriptError(refusal)
    }
    let redirectGuard = WebPageRedirectGuard()
    let (byteStream, response) = try await session.bytes(for: request, delegate: redirectGuard)
    if let redirectRefusal = redirectGuard.refusal {
      throw YouTubeTranscriptError(redirectRefusal)
    }
    let statusCode = (response as? HTTPURLResponse)?.statusCode ?? 0
    if statusCode == 429 {
      throw YouTubeTranscriptError("YouTube rate-limited this request (HTTP 429). Wait a moment and try again.")
    }
    guard (200..<300).contains(statusCode) else {
      throw YouTubeTranscriptError("YouTube returned HTTP \(statusCode) while loading the transcript.")
    }
    var collected = Data()
    for try await byte in byteStream {
      collected.append(byte)
      if collected.count >= Self.maximumPayloadBytes { break }
    }
    return collected
  }
}
