import Foundation

/// Chunked, byte-capped HTTP loader shared by `WebPageFetcher` and
/// `YouTubeTranscriptFetcher`.
///
/// Accumulates OS-sized data chunks via `URLSessionDataDelegate` instead of
/// iterating single bytes through `AsyncBytes` (which previously ran millions of
/// async steps per response), stops immediately once `maximumBytes` is reached,
/// and validates every HTTP redirect against `WebPageAddressGuard` plus any
/// caller-supplied host allowlist (such as YouTube caption hosts).
public enum BoundedHTTPDataLoader {
  public struct Response: Sendable {
    public let data: Data
    public let httpResponse: HTTPURLResponse
  }

  public struct Failure: Error, LocalizedError, Sendable {
    public let message: String
    public let isRedirectRefusal: Bool

    public init(message: String, isRedirectRefusal: Bool = false) {
      self.message = message
      self.isRedirectRefusal = isRedirectRefusal
    }

    public var errorDescription: String? { message }
  }

  /// Shared ephemeral session reused when a caller does not inject its own,
  /// preventing per-request `URLSession(configuration: .ephemeral)` leaks.
  public static let sharedEphemeralSession = URLSession(configuration: .ephemeral)

  public static func load(
    request: URLRequest,
    using session: URLSession,
    maximumBytes: Int,
    truncatesAtLimit: Bool = true,
    addressValidator: @escaping @Sendable (URL) -> String? = WebPageAddressGuard.reasonNotToOpen,
    redirectURLValidator: (@Sendable (URL) -> String?)? = nil
  ) async throws -> Response {
    guard let requestURL = request.url else {
      throw Failure(message: "Missing request URL.")
    }
    if let refusal = addressValidator(requestURL) {
      throw Failure(message: refusal)
    }
    if let extraRefusal = redirectURLValidator?(requestURL) {
      throw Failure(message: extraRefusal)
    }
    let delegate = ChunkedTransferDelegate(
      maximumBytes: maximumBytes,
      truncatesAtLimit: truncatesAtLimit,
      addressValidator: addressValidator,
      redirectURLValidator: redirectURLValidator)
    let dataTask = session.dataTask(with: request)
    dataTask.delegate = delegate
    return try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        delegate.start(task: dataTask, continuation: continuation)
      }
    } onCancel: {
      delegate.cancel(task: dataTask)
    }
  }
}

private final class ChunkedTransferDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
  private let lock = NSLock()
  private let maximumBytes: Int
  private let truncatesAtLimit: Bool
  private let addressValidator: @Sendable (URL) -> String?
  private let redirectURLValidator: (@Sendable (URL) -> String?)?
  private var collectedData = Data()
  private var receivedResponse: HTTPURLResponse?
  private var redirectRefusal: String?
  private var nonHTTPResponseFailure: String?
  private var didReachByteCap = false
  private var didExceedByteCap = false
  private var isCancelled = false
  private var completedResult: Result<BoundedHTTPDataLoader.Response, Error>?
  private var continuation: CheckedContinuation<BoundedHTTPDataLoader.Response, Error>?

  init(
    maximumBytes: Int,
    truncatesAtLimit: Bool,
    addressValidator: @escaping @Sendable (URL) -> String?,
    redirectURLValidator: (@Sendable (URL) -> String?)?
  ) {
    self.maximumBytes = max(1, maximumBytes)
    self.truncatesAtLimit = truncatesAtLimit
    self.addressValidator = addressValidator
    self.redirectURLValidator = redirectURLValidator
  }

  func start(task: URLSessionDataTask, continuation: CheckedContinuation<BoundedHTTPDataLoader.Response, Error>) {
    enum StartAction {
      case resumeNow(Result<BoundedHTTPDataLoader.Response, Error>)
      case startTask
    }
    let action = lock.withLock { () -> StartAction in
      if let completedResult {
        self.completedResult = nil
        return .resumeNow(completedResult)
      }
      if isCancelled {
        return .resumeNow(.failure(CancellationError()))
      }
      self.continuation = continuation
      return .startTask
    }
    switch action {
    case .resumeNow(let result):
      continuation.resume(with: result)
    case .startTask:
      task.resume()
    }
  }

  func cancel(task: URLSessionDataTask) {
    let pending = lock.withLock { () -> CheckedContinuation<BoundedHTTPDataLoader.Response, Error>? in
      isCancelled = true
      let current = continuation
      continuation = nil
      return current
    }
    task.cancel()
    pending?.resume(throwing: CancellationError())
  }

  func urlSession(
    _ session: URLSession,
    task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse,
    newRequest request: URLRequest
  ) async -> URLRequest? {
    guard let redirectURL = request.url else {
      recordRedirectRefusal("Redirect was missing a destination URL.")
      task.cancel()
      return nil
    }
    if let addressRefusal = addressValidator(redirectURL) {
      recordRedirectRefusal("Redirect to \(redirectURL.absoluteString) was blocked: \(addressRefusal)")
      task.cancel()
      return nil
    }
    if let customRefusal = redirectURLValidator?(redirectURL) {
      recordRedirectRefusal(customRefusal)
      task.cancel()
      return nil
    }
    return request
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse) async -> URLSession.ResponseDisposition {
    let isRefused = lock.withLock { redirectRefusal != nil }
    guard !isRefused else {
      return .cancel
    }
    guard let httpResponse = response as? HTTPURLResponse else {
      lock.withLock { nonHTTPResponseFailure = "The server sent no HTTP response." }
      return .cancel
    }
    lock.withLock { receivedResponse = httpResponse }
    return .allow
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive chunkData: Data) {
    let shouldCancelForCap = lock.withLock { () -> Bool in
      guard !didReachByteCap else { return true }
      let remainingCapacity = maximumBytes - collectedData.count
      if chunkData.count > remainingCapacity {
        if truncatesAtLimit {
          collectedData.append(chunkData.prefix(remainingCapacity))
        } else {
          didExceedByteCap = true
        }
        didReachByteCap = true
        return true
      }
      collectedData.append(chunkData)
      if collectedData.count == maximumBytes && truncatesAtLimit {
        didReachByteCap = true
        return true
      }
      return false
    }
    if shouldCancelForCap {
      dataTask.cancel()
    }
  }

  func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
    let settled: (CheckedContinuation<BoundedHTTPDataLoader.Response, Error>?, Result<BoundedHTTPDataLoader.Response, Error>) = lock.withLock {
      let outcome: Result<BoundedHTTPDataLoader.Response, Error>
      if let refusal = redirectRefusal {
        outcome = .failure(BoundedHTTPDataLoader.Failure(message: refusal, isRedirectRefusal: true))
      } else if let nonHTTPResponseFailure {
        outcome = .failure(BoundedHTTPDataLoader.Failure(message: nonHTTPResponseFailure))
      } else if didExceedByteCap {
        outcome = .failure(BoundedHTTPDataLoader.Failure(message: "Response exceeded the \(maximumBytes)-byte limit."))
      } else if didReachByteCap, let httpResponse = receivedResponse {
        outcome = .success(BoundedHTTPDataLoader.Response(data: collectedData, httpResponse: httpResponse))
      } else if isCancelled {
        outcome = .failure(CancellationError())
      } else if let error {
        outcome = .failure(error)
      } else if let httpResponse = receivedResponse {
        outcome = .success(BoundedHTTPDataLoader.Response(data: collectedData, httpResponse: httpResponse))
      } else {
        outcome = .failure(BoundedHTTPDataLoader.Failure(message: "The server sent no HTTP response."))
      }

      if let pending = continuation {
        continuation = nil
        return (pending, outcome)
      }
      // Buffer outcome when completion fires before `start` installs `continuation`.
      completedResult = outcome
      return (nil, outcome)
    }
    settled.0?.resume(with: settled.1)
  }

  private func recordRedirectRefusal(_ reason: String) {
    lock.withLock { redirectRefusal = reason }
  }
}
