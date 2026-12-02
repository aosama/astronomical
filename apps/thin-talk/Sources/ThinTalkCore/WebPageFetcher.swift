import Foundation

/// Fetches one web page for the `fetch` tool and returns its readable text.
///
/// It reads at most a fixed number of bytes as they arrive and then stops,
/// so an address that serves gigabytes cannot fill the memory of a 16 GB
/// Mac. It runs wherever it is called; the window calls it off its main
/// thread, so reducing a large page never freezes it, and cancelling the
/// task (the person pressing Stop) ends the download.
public struct WebPageFetcher: Sendable {
  /// The most of a page that is read. Readable text is far smaller.
  public static let maximumPageBytes = 2 * 1024 * 1024
  private static let timeoutSeconds: TimeInterval = 20

  private let session: URLSession

  /// No cookies or stored state: a page is read as a stranger would see it.
  public init(session: URLSession = URLSession(configuration: .ephemeral)) {
    self.session = session
  }

  public func readableText(ofPageAt pageURL: URL) async throws -> String {
    if let reasonNotToOpen = WebPageAddressGuard.reasonNotToOpen(pageURL) {
      throw WorkFolderToolError(reasonNotToOpen)
    }
    var pageRequest = URLRequest(url: pageURL)
    pageRequest.timeoutInterval = Self.timeoutSeconds
    let redirectGuard = WebPageRedirectGuard()
    let (byteStream, response) = try await session.bytes(for: pageRequest, delegate: redirectGuard)
    if let redirectRefusal = redirectGuard.refusal {
      throw WorkFolderToolError(redirectRefusal)
    }
    let statusCode = (response as? HTTPURLResponse)?.statusCode ?? 0
    guard (200..<300).contains(statusCode) else {
      throw WorkFolderToolError("The page answered with status \(statusCode), so there is nothing to read.")
    }
    var pageData = Data()
    for try await pageByte in byteStream {
      pageData.append(pageByte)
      if pageData.count >= Self.maximumPageBytes { break }
    }
    let contentType = (response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Type")?.lowercased() ?? ""
    return try Self.readableText(of: pageData, contentType: contentType)
  }

  /// What a model reads of what the page sent.
  public static func readableText(of pageData: Data, contentType: String) throws -> String {
    let pageText = String(decoding: pageData, as: UTF8.self)
    if contentType.contains("html") || pageText.range(of: "<html", options: .caseInsensitive) != nil {
      return WebPageText.readableText(fromHTML: pageText)
    }
    guard contentType.hasPrefix("text/") || contentType.contains("json") || contentType.contains("xml") else {
      throw WorkFolderToolError("That address holds \(contentType.isEmpty ? "something that is not text" : contentType), which cannot be read as a page.")
    }
    return WebPageText.cut(pageText)
  }
}
