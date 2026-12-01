import Foundation

/// Turns a web page's HTML into the text a person would read on it.
///
/// A model reading a page needs its words, not its markup, scripts or
/// styling, which are most of the bytes and none of the meaning. This is a
/// plain reduction, not a browser: it keeps what is in the HTML as sent.
public enum WebPageText {
  public static let maximumReturnedBytes = 15 * 1024

  /// Elements whose content is never something to read.
  private static let unreadElements = ["script", "style", "noscript", "svg", "head", "template", "iframe"]
  /// Elements that end a line where they close or stand.
  private static let lineBreakingTags =
    "p|div|br|li|ul|ol|tr|table|h[1-6]|section|article|header|footer|nav|blockquote|pre|hr|dt|dd|figcaption|title"
  private static let namedEntities = [
    "amp": "&", "lt": "<", "gt": ">", "quot": "\"", "apos": "'", "nbsp": " ", "mdash": "—", "ndash": "–", "hellip": "…",
    "rsquo": "’", "lsquo": "‘", "rdquo": "”", "ldquo": "“", "copy": "©",
  ]

  public static func readableText(fromHTML html: String) -> String {
    let pageTitle = firstMatch(of: "<title[^>]*>(.*?)</title>", in: html).map { decodingEntities(in: $0).trimmingCharacters(in: .whitespacesAndNewlines) }
    var remainingMarkup = html
    for unreadElement in unreadElements {
      remainingMarkup = removingSpans(from: remainingMarkup, opening: "<\(unreadElement)", closing: "</\(unreadElement)")
    }
    remainingMarkup = removingSpans(from: remainingMarkup, opening: "<!--", closing: "-->")
    remainingMarkup = replacing("</?(?:\(lineBreakingTags))\\b[^>]*>", in: remainingMarkup, with: "\n")
    remainingMarkup = replacing("<[^>]+>", in: remainingMarkup, with: "")
    var readableLines: [String] = []
    for markupLine in decodingEntities(in: remainingMarkup).components(separatedBy: .newlines) {
      let readableLine = markupLine.split(whereSeparator: \.isWhitespace).joined(separator: " ")
      // One blank line is kept between paragraphs; runs of them are not.
      if !readableLine.isEmpty || readableLines.last?.isEmpty == false {
        readableLines.append(readableLine)
      }
    }
    let bodyText = readableLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    let pageText = [pageTitle.flatMap { $0.isEmpty ? nil : "# \($0)" }, bodyText.isEmpty ? nil : bodyText].compactMap { $0 }.joined(separator: "\n\n")
    return cut(pageText.isEmpty ? "(The page has no readable text. It may build its content with scripts, which cannot be run here.)" : pageText)
  }

  /// The markup with every span from an opening to its closing removed,
  /// in one pass. A pattern with a lazy `.*?` did this before, and on a page
  /// with many unclosed `<script` tags it searched to the end from each one,
  /// which froze the window on a large page. An opening with no closing
  /// takes the rest of the page with it, as a browser would.
  static func removingSpans(from markup: String, opening: String, closing: String) -> String {
    var keptMarkup = ""
    var searchStart = markup.startIndex
    while let openingRange = markup.range(of: opening, options: .caseInsensitive, range: searchStart..<markup.endIndex) {
      keptMarkup += markup[searchStart..<openingRange.lowerBound]
      keptMarkup += " "
      guard let closingRange = markup.range(of: closing, options: .caseInsensitive, range: openingRange.upperBound..<markup.endIndex) else {
        return keptMarkup
      }
      searchStart = markup[closingRange.upperBound...].firstIndex(of: ">").map { markup.index(after: $0) } ?? closingRange.upperBound
      if closing == "-->" { searchStart = closingRange.upperBound }
    }
    return keptMarkup + markup[searchStart...]
  }

  /// Plain text and other non-HTML answers are returned as they are, cut to
  /// the same limit.
  public static func cut(_ pageText: String) -> String {
    guard pageText.utf8.count > maximumReturnedBytes else { return pageText }
    return String(decoding: Array(pageText.utf8.prefix(maximumReturnedBytes)), as: UTF8.self) + "\n\n[The page is longer; this is its beginning.]"
  }

  static func decodingEntities(in text: String) -> String {
    guard text.contains("&"), let entityPattern = try? NSRegularExpression(pattern: "&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);") else { return text }
    var decodedText = ""
    var copiedUpTo = text.startIndex
    for entityMatch in entityPattern.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
      guard let entityRange = Range(entityMatch.range, in: text), let nameRange = Range(entityMatch.range(at: 1), in: text) else { continue }
      decodedText += text[copiedUpTo..<entityRange.lowerBound]
      decodedText += character(forEntityNamed: String(text[nameRange])) ?? String(text[entityRange])
      copiedUpTo = entityRange.upperBound
    }
    return decodedText + text[copiedUpTo...]
  }

  private static func character(forEntityNamed entityName: String) -> String? {
    if entityName.hasPrefix("#x") || entityName.hasPrefix("#X") {
      return UInt32(entityName.dropFirst(2), radix: 16).flatMap(Unicode.Scalar.init).map { String(Character($0)) }
    }
    if entityName.hasPrefix("#") {
      return UInt32(entityName.dropFirst()).flatMap(Unicode.Scalar.init).map { String(Character($0)) }
    }
    return namedEntities[entityName]
  }

  private static func replacing(_ pattern: String, in text: String, with replacement: String) -> String {
    guard let expression = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive, .dotMatchesLineSeparators]) else { return text }
    return expression.stringByReplacingMatches(in: text, range: NSRange(text.startIndex..., in: text), withTemplate: replacement)
  }

  private static func firstMatch(of pattern: String, in text: String) -> String? {
    guard let expression = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive, .dotMatchesLineSeparators]),
      let match = expression.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
      let capturedRange = Range(match.range(at: 1), in: text)
    else { return nil }
    return String(text[capturedRange])
  }
}
