import Foundation

/// Cached caption cues for one video and language so paginated follow-up calls
/// (`offset_characters > 0`) return immediately without re-hitting YouTube or
/// risking HTTP 429 rate limits mid-read.
public struct CachedYouTubeTranscriptEntry: Sendable {
  public let metadata: YouTubePlayerMetadata
  public let track: YouTubeCaptionTrack
  public let cues: [YouTubeCaptionCue]

  public init(metadata: YouTubePlayerMetadata, track: YouTubeCaptionTrack, cues: [YouTubeCaptionCue]) {
    self.metadata = metadata
    self.track = track
    self.cues = cues
  }

  var estimatedCostBytes: Int {
    cues.reduce(metadata.title.utf8.count + metadata.author.utf8.count + 256) { partialCost, cue in
      partialCost + cue.text.utf8.count + 16
    }
  }
}

/// Downloads a YouTube video's public caption track using only Foundation's
/// `URLSession` (no external CLIs, Python, or third-party packages).
///
/// Reuses `BoundedHTTPDataLoader`, enforces `YouTubeTranscript.isAllowedTrackURL`
/// on both initial URLs and redirects, caps every HTTP response body, and caches
/// parsed cues in an injected byte-capped true-LRU `BoundedMemoryCache`.
public struct YouTubeTranscriptFetcher: Sendable {
  public static let maximumPayloadBytes = 4 * 1024 * 1024
  private static let timeoutSeconds: TimeInterval = 20
  private static let playerEndpoint = URL(string: "https://www.youtube.com/youtubei/v1/player?prettyPrint=false")!

  public static let defaultCache = BoundedMemoryCache<String, CachedYouTubeTranscriptEntry>(
    maximumEntries: 16,
    maximumBytes: 8 * 1024 * 1024,
    timeToLiveSeconds: 10 * 60,
    evictsOnMemoryPressure: true)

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
  private let cache: BoundedMemoryCache<String, CachedYouTubeTranscriptEntry>
  private let addressValidator: @Sendable (URL) -> String?
  private let maximumResponseBytes: Int

  public init(
    session: URLSession = BoundedHTTPDataLoader.sharedEphemeralSession,
    cache: BoundedMemoryCache<String, CachedYouTubeTranscriptEntry> = YouTubeTranscriptFetcher.defaultCache,
    addressValidator: @escaping @Sendable (URL) -> String? = WebPageAddressGuard.reasonNotToOpen,
    maximumResponseBytes: Int = YouTubeTranscriptFetcher.maximumPayloadBytes
  ) {
    self.session = session
    self.cache = cache
    self.addressValidator = addressValidator
    self.maximumResponseBytes = maximumResponseBytes
  }

  /// Fetches and formats the transcript described by `request`.
  public func fetchTranscript(for request: YouTubeTranscriptRequest) async throws -> String {
    let cacheKey = Self.cacheKey(videoID: request.videoID, preferredLanguage: request.preferredLanguage)
    if let cached = cache.lookup(cacheKey) {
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
      try Task.checkCancellation()
      do {
        if let formatted = try await fetchUsingProfile(profile, request: request, cacheKey: cacheKey) {
          return formatted
        }
      } catch is CancellationError {
        throw CancellationError()
      } catch let error as YouTubeTranscriptError {
        lastError = error
      } catch {
        if Task.isCancelled {
          throw CancellationError()
        }
        lastError = YouTubeTranscriptError("Network error while fetching transcript: \(error.localizedDescription)")
      }
    }
    throw lastError
  }

  private func fetchUsingProfile(
    _ profile: ClientProfile,
    request: YouTubeTranscriptRequest,
    cacheKey: String
  ) async throws -> String? {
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
    let cacheEntry = CachedYouTubeTranscriptEntry(metadata: metadata, track: track, cues: cues)
    cache.store(cacheEntry, for: cacheKey, costBytes: cacheEntry.estimatedCostBytes)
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
    let responseData = try await sendGuardedRequest(urlRequest)
    return try YouTubeTranscript.parsePlayerResponse(responseData)
  }

  private func fetchCues(from baseURL: URL, userAgent: String) async throws -> [YouTubeCaptionCue] {
    for candidateURL in candidateTrackURLs(from: baseURL) {
      var trackRequest = URLRequest(url: candidateURL)
      trackRequest.timeoutInterval = Self.timeoutSeconds
      trackRequest.setValue(userAgent, forHTTPHeaderField: "User-Agent")
      let responseData = try await sendGuardedRequest(trackRequest)
      if responseData.isEmpty { continue }
      let cues = try YouTubeTranscript.parseCaptionPayload(responseData)
      if !cues.isEmpty { return cues }
    }
    return []
  }

  private func candidateTrackURLs(from baseURL: URL) -> [URL] {
    guard var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: false) else {
      return [baseURL]
    }
    var queryItems = (components.queryItems ?? []).filter { $0.name != "fmt" }
    queryItems.append(URLQueryItem(name: "fmt", value: "json3"))
    components.queryItems = queryItems
    if let json3URL = components.url, json3URL != baseURL {
      return [json3URL, baseURL]
    }
    return [baseURL]
  }

  private func sendGuardedRequest(_ request: URLRequest) async throws -> Data {
    let loadedResponse: BoundedHTTPDataLoader.Response
    do {
      loadedResponse = try await BoundedHTTPDataLoader.load(
        request: request,
        using: session,
        maximumBytes: maximumResponseBytes,
        truncatesAtLimit: false,
        addressValidator: addressValidator,
        redirectURLValidator: Self.validateYouTubeHost)
    } catch let loaderFailure as BoundedHTTPDataLoader.Failure {
      throw YouTubeTranscriptError(loaderFailure.message)
    }
    let statusCode = loadedResponse.httpResponse.statusCode
    if statusCode == 429 {
      throw YouTubeTranscriptError("YouTube rate-limited this request (HTTP 429). Wait a moment and try again.")
    }
    guard (200..<300).contains(statusCode) else {
      throw YouTubeTranscriptError("YouTube returned HTTP \(statusCode) while loading the transcript.")
    }
    return loadedResponse.data
  }

  private static func validateYouTubeHost(_ url: URL) -> String? {
    YouTubeTranscript.isAllowedTrackURL(url) ? nil : "Refused to load YouTube transcript data from an unexpected host."
  }

  private static func cacheKey(videoID: String, preferredLanguage: String?) -> String {
    "\(videoID)|\(preferredLanguage?.lowercased() ?? "")"
  }
}
