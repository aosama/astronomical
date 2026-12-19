import Foundation
import ThinTalkCore
import WebKit

/// Serves HTML and SVG artifacts to sandboxed `<iframe>` elements inside the
/// canvas pane over a separate `thintalk-artifact://` scheme.
///
/// Using a separate scheme (rather than `srcdoc`) avoids inheriting the chat
/// shell's `script-src 'self'` while keeping the chat shell free of
/// `'unsafe-inline'`. Every response carries a strict CSP with
/// `connect-src 'none'` (blocking network and local-daemon access) and
/// `frame-src 'none'`; the iframe itself uses `sandbox="allow-scripts"` without
/// `allow-same-origin`, and `CanvasCoordinator` rejects all non-main-frame
/// bridge messages.
@MainActor
public final class ArtifactSchemeHandler: NSObject, WKURLSchemeHandler {
  private struct StoredArtifact: Sendable {
    let htmlData: Data
    let contentSecurityPolicy: String
  }

  private static let maxStoredArtifacts = 16
  private static let maxStoredArtifactBytes = 8 * 1024 * 1024
  private static let htmlCSP =
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; font-src data:; connect-src 'none'; frame-src 'none'; form-action 'none'; base-uri 'none'"
  private static let svgCSP =
    "default-src 'none'; script-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:; connect-src 'none'; frame-src 'none'; form-action 'none'; base-uri 'none'"

  private let artifactCache = BoundedMemoryCache<String, StoredArtifact>(
    maximumEntries: maxStoredArtifacts,
    maximumBytes: maxStoredArtifactBytes,
    evictsOnMemoryPressure: true)

  public override init() {
    super.init()
  }

  /// Releases every cached artifact snapshot when the hosting window tears down.
  public func clear() {
    artifactCache.clear()
  }

  /// Stores one artifact snapshot and returns its `thintalk-artifact://render/<token>` URL.
  public func register(content: String, kind: String) -> String {
    let isSVG = kind == "svg"
    let csp = isSVG ? Self.svgCSP : Self.htmlCSP
    let documentHTML = Self.wrappedHTML(content: content, isSVG: isSVG, csp: csp)
    let htmlData = Data(documentHTML.utf8)
    let token = UUID().uuidString.lowercased()
    artifactCache.store(
      StoredArtifact(htmlData: htmlData, contentSecurityPolicy: csp),
      for: token,
      costBytes: htmlData.count)
    return "\(CanvasSecurityPolicy.artifactScheme)://\(CanvasSecurityPolicy.artifactHost)/\(token)"
  }

  /// Wraps raw HTML or SVG in a full UTF-8 document with an explicit CSP meta tag.
  public static func wrappedHTML(content: String, isSVG: Bool, csp: String) -> String {
    let cspMeta = "<meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><meta http-equiv=\"Content-Security-Policy\" content=\"\(csp)\">"
    if isSVG {
      return "<!DOCTYPE html><html><head>\(cspMeta)<style>html,body{margin:0;padding:16px;min-height:100vh;box-sizing:border-box;display:flex;align-items:center;justify-content:center;background:#fff;}svg{max-width:100%;height:auto;}</style></head><body>\(content)</body></html>"
    }
    let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
    if let headRange = trimmed.range(of: "<head>", options: .caseInsensitive) {
      var copy = trimmed
      copy.insert(contentsOf: cspMeta, at: headRange.upperBound)
      return copy
    }
    let loweredPrefix = trimmed.prefix(16).lowercased()
    if loweredPrefix.hasPrefix("<!doctype") || loweredPrefix.hasPrefix("<html") {
      if let htmlStart = trimmed.range(of: "<html", options: .caseInsensitive),
         let htmlEnd = trimmed[htmlStart.lowerBound...].firstIndex(of: ">")
      {
        var copy = trimmed
        copy.insert(contentsOf: "<head>\(cspMeta)</head>", at: copy.index(after: htmlEnd))
        return copy
      }
    }
    return "<!DOCTYPE html><html><head>\(cspMeta)<style>body{margin:0;padding:16px;font-family:-apple-system,BlinkMacSystemFont,sans-serif;box-sizing:border-box;background:#fff;color:#1c1b19;}</style></head><body>\(content)</body></html>"
  }

  public func webView(_ webView: WKWebView, start urlSchemeTask: any WKURLSchemeTask) {
    guard let url = urlSchemeTask.request.url,
          let token = CanvasSecurityPolicy.artifactToken(from: url),
          let artifact = artifactCache.lookup(token)
    else {
      if let url = urlSchemeTask.request.url,
         let notFound = HTTPURLResponse(url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: nil)
      {
        urlSchemeTask.didReceive(notFound)
      }
      urlSchemeTask.didFinish()
      return
    }
    let headers = [
      "Content-Type": "text/html; charset=utf-8",
      "Content-Security-Policy": artifact.contentSecurityPolicy,
      "Cache-Control": "no-store",
    ]
    if let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: headers) {
      urlSchemeTask.didReceive(response)
      urlSchemeTask.didReceive(artifact.htmlData)
    }
    urlSchemeTask.didFinish()
  }

  public func webView(_ webView: WKWebView, stop urlSchemeTask: any WKURLSchemeTask) {}
}
