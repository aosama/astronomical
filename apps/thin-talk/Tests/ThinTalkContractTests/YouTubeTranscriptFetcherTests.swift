import Foundation
import ThinTalkCore
import XCTest

private final class StubYouTubeURLProtocol: URLProtocol, @unchecked Sendable {
  enum StubAction {
    case response(statusCode: Int, headers: [String: String], body: Data)
    case redirect(to: URL)
  }

  private static let lock = NSLock()
  nonisolated(unsafe) private static var handler: ((URLRequest) -> StubAction)?
  nonisolated(unsafe) private static var recordedURLs: [URL] = []

  static func configure(_ newHandler: @escaping (URLRequest) -> StubAction) {
    lock.withLock {
      handler = newHandler
      recordedURLs = []
    }
  }

  static func reset() {
    lock.withLock {
      handler = nil
      recordedURLs = []
    }
  }

  static var requestedURLs: [URL] {
    lock.withLock { recordedURLs }
  }

  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

  override func startLoading() {
    guard let requestURL = request.url, let currentHandler = Self.lock.withLock({ Self.handler }) else {
      client?.urlProtocol(self, didFailWithError: URLError(.badURL))
      return
    }
    Self.lock.withLock { Self.recordedURLs.append(requestURL) }
    switch currentHandler(request) {
    case .response(let statusCode, let headers, let body):
      let response = HTTPURLResponse(url: requestURL, statusCode: statusCode, httpVersion: "HTTP/1.1", headerFields: headers)!
      client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
      client?.urlProtocol(self, didLoad: body)
      client?.urlProtocolDidFinishLoading(self)
    case .redirect(let targetURL):
      let redirectResponse = HTTPURLResponse(
        url: requestURL,
        statusCode: 302,
        httpVersion: "HTTP/1.1",
        headerFields: ["Location": targetURL.absoluteString])!
      client?.urlProtocol(self, wasRedirectedTo: URLRequest(url: targetURL), redirectResponse: redirectResponse)
    }
  }

  override func stopLoading() {}
}

final class YouTubeTranscriptFetcherTests: XCTestCase {
  override func tearDown() {
    StubYouTubeURLProtocol.reset()
    super.tearDown()
  }

  private func makeStubSession() -> URLSession {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [StubYouTubeURLProtocol.self]
    return URLSession(configuration: configuration)
  }

  private static let samplePlayerJSON = Data(#"""
  {"playabilityStatus":{"status":"OK"},
   "videoDetails":{"title":"Orbit Lecture","author":"Astro Lab","lengthSeconds":"125"},
   "captions":{"playerCaptionsTracklistRenderer":{"captionTracks":[
     {"languageCode":"en","vssId":".en","baseUrl":"https://www.youtube.com/api/timedtext?v=RsK_2eLVZH8&lang=en","name":{"simpleText":"English"}}
   ]}}}
  """#.utf8)

  private static let sampleCaptionJSON3: Data = {
    let firstParagraph = "First sentence. " + String(repeating: "alpha ", count: 200)
    let secondParagraph = "Second sentence. " + String(repeating: "beta ", count: 80)
    let payload: [String: Any] = [
      "events": [
        ["tStartMs": 1000, "segs": [["utf8": firstParagraph]]],
        ["tStartMs": 4000, "segs": [["utf8": secondParagraph]]],
      ],
    ]
    return try! JSONSerialization.data(withJSONObject: payload)
  }()

  func test_should_fetch_cache_and_paginate_transcript_without_repeat_network_calls() async throws {
    StubYouTubeURLProtocol.configure { request in
      if request.url?.path.contains("youtubei/v1/player") == true {
        return .response(statusCode: 200, headers: ["Content-Type": "application/json"], body: Self.samplePlayerJSON)
      }
      return .response(statusCode: 200, headers: ["Content-Type": "application/json"], body: Self.sampleCaptionJSON3)
    }

    let cache = BoundedMemoryCache<String, CachedYouTubeTranscriptEntry>(maximumEntries: 4, maximumBytes: 1_024 * 1_024)
    let fetcher = YouTubeTranscriptFetcher(session: makeStubSession(), cache: cache, addressValidator: { _ in nil })

    let page1 = try await fetcher.fetchTranscript(
      for: try YouTubeTranscriptRequest(arguments: [
        "url_or_id": "RsK_2eLVZH8",
        "offset_characters": 0,
        "max_characters": YouTubeTranscriptRequest.minMaxCharacters,
      ]))
    XCTAssertTrue(page1.contains("First sentence."), page1)
    XCTAssertTrue(page1.contains("INCOMPLETE"), page1)
    let requestsAfterFirstFetch = StubYouTubeURLProtocol.requestedURLs.count
    XCTAssertEqual(requestsAfterFirstFetch, 2)

    let page2 = try await fetcher.fetchTranscript(
      for: try YouTubeTranscriptRequest(arguments: [
        "url_or_id": "RsK_2eLVZH8",
        "offset_characters": YouTubeTranscriptRequest.minMaxCharacters,
        "max_characters": 2_000,
      ]))
    XCTAssertTrue(page2.contains("Second sentence."), page2)
    XCTAssertTrue(page2.contains("COMPLETE"), page2)
    XCTAssertEqual(
      StubYouTubeURLProtocol.requestedURLs.count,
      requestsAfterFirstFetch,
      "paginated follow-up reads must hit the in-memory LRU cache")
  }

  func test_should_surface_http_429_rate_limit_errors() async throws {
    StubYouTubeURLProtocol.configure { _ in
      .response(statusCode: 429, headers: [:], body: Data("Too Many Requests".utf8))
    }
    let cache = BoundedMemoryCache<String, CachedYouTubeTranscriptEntry>(maximumEntries: 4, maximumBytes: 1_024 * 1_024)
    let fetcher = YouTubeTranscriptFetcher(session: makeStubSession(), cache: cache, addressValidator: { _ in nil })

    do {
      _ = try await fetcher.fetchTranscript(for: try YouTubeTranscriptRequest(arguments: ["url_or_id": "RsK_2eLVZH8"]))
      XCTFail("Expected HTTP 429 to throw")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("429"), error.localizedDescription)
    }
  }

  func test_should_block_redirects_to_non_youtube_hosts() async throws {
    StubYouTubeURLProtocol.configure { request in
      if request.url?.path.contains("youtubei/v1/player") == true {
        return .response(statusCode: 200, headers: [:], body: Self.samplePlayerJSON)
      }
      return .redirect(to: URL(string: "https://evil.example.com/steal-captions")!)
    }
    let cache = BoundedMemoryCache<String, CachedYouTubeTranscriptEntry>(maximumEntries: 4, maximumBytes: 1_024 * 1_024)
    let fetcher = YouTubeTranscriptFetcher(session: makeStubSession(), cache: cache, addressValidator: { _ in nil })

    do {
      _ = try await fetcher.fetchTranscript(for: try YouTubeTranscriptRequest(arguments: ["url_or_id": "RsK_2eLVZH8"]))
      XCTFail("Expected off-host redirect to be rejected")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("unexpected host"), error.localizedDescription)
    }
    XCTAssertFalse(StubYouTubeURLProtocol.requestedURLs.contains { $0.host == "evil.example.com" })
  }

  func test_should_reject_oversized_responses_during_chunked_download() async throws {
    StubYouTubeURLProtocol.configure { _ in
      .response(statusCode: 200, headers: [:], body: Data(repeating: 0x41, count: 512))
    }
    let cache = BoundedMemoryCache<String, CachedYouTubeTranscriptEntry>(maximumEntries: 4, maximumBytes: 1_024 * 1_024)
    let fetcher = YouTubeTranscriptFetcher(
      session: makeStubSession(),
      cache: cache,
      addressValidator: { _ in nil },
      maximumResponseBytes: 128)

    do {
      _ = try await fetcher.fetchTranscript(for: try YouTubeTranscriptRequest(arguments: ["url_or_id": "RsK_2eLVZH8"]))
      XCTFail("Expected oversized response to throw")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("128-byte limit"), error.localizedDescription)
    }
  }

  func test_should_abort_immediately_when_fetch_task_is_cancelled() async throws {
    StubYouTubeURLProtocol.configure { _ in
      .response(statusCode: 200, headers: [:], body: Self.samplePlayerJSON)
    }
    let cache = BoundedMemoryCache<String, CachedYouTubeTranscriptEntry>(maximumEntries: 4, maximumBytes: 1_024 * 1_024)
    let fetcher = YouTubeTranscriptFetcher(session: makeStubSession(), cache: cache, addressValidator: { _ in nil })
    let request = try YouTubeTranscriptRequest(arguments: ["url_or_id": "RsK_2eLVZH8"])

    let cancelledTask = Task {
      try await fetcher.fetchTranscript(for: request)
    }
    cancelledTask.cancel()
    do {
      _ = try await cancelledTask.value
      XCTFail("Expected cancelled fetch to throw CancellationError")
    } catch is CancellationError {
      // Expected
    } catch {
      XCTFail("Expected CancellationError, got \(error)")
    }
  }

  func test_should_truncate_at_byte_limit_when_truncates_at_limit_is_enabled() async throws {
    StubYouTubeURLProtocol.configure { _ in
      .response(statusCode: 200, headers: [:], body: Data(repeating: 0x42, count: 512))
    }
    let urlRequest = URLRequest(url: URL(string: "https://example.com/large")!)
    let response = try await BoundedHTTPDataLoader.load(
      request: urlRequest,
      using: makeStubSession(),
      maximumBytes: 64,
      truncatesAtLimit: true,
      addressValidator: { _ in nil })
    XCTAssertEqual(response.data.count, 64)
    XCTAssertEqual(response.httpResponse.statusCode, 200)
  }
}
