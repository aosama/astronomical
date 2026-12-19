import AppKit
import PDFKit

/// Caches extracted plain text for PDF/Word documents keyed by path, size, and
/// modification timestamp so multi-page `read(offset=...)` loops parse PDFKit or
/// NSAttributedString only once per document instead of on every page call.
private final class ExtractedDocumentTextCache: @unchecked Sendable {
  struct Key: Hashable {
    let standardizedPath: String
    let fileSize: Int64
    let modificationTimeInterval: TimeInterval
  }

  static let shared = ExtractedDocumentTextCache()
  private static let maximumEntries = 8

  private let lock = NSLock()
  private var textByKey: [Key: String] = [:]
  private var keyOrder: [Key] = []

  func lookup(_ key: Key) -> String? {
    lock.lock()
    defer { lock.unlock() }
    return textByKey[key]
  }

  func store(_ text: String, for key: Key) {
    lock.lock()
    defer { lock.unlock() }
    textByKey[key] = text
    keyOrder.removeAll { $0 == key }
    keyOrder.append(key)
    while keyOrder.count > Self.maximumEntries {
      let oldestKey = keyOrder.removeFirst()
      textByKey.removeValue(forKey: oldestKey)
    }
  }
}

/// Reads the text out of documents that are not plain text, using what
/// macOS already knows how to open: PDF, Word, RTF and OpenDocument text.
///
/// Course material is mostly PDF and Word, so a student pointing Astro at a
/// lecture handout or an assignment brief must get its words, not a
/// refusal. Scanned pages with no text layer yield nothing; that is
/// reported as "cannot be read", not as an empty document.
enum DocumentTextReader {
  private static let attributedTextExtensions: Set<String> = ["docx", "doc", "rtf", "rtfd", "odt"]

  /// Every extension read here, which `DocumentFormat` must refuse to change:
  /// a document read as its words alone would be spoiled by writing them back.
  static var readExtensions: Set<String> { attributedTextExtensions.union(["pdf"]) }

  static func text(of documentURL: URL, useCache: Bool = true) -> String? {
    let cacheKey = useCache ? cacheKey(for: documentURL) : nil
    if let cacheKey, let cachedText = ExtractedDocumentTextCache.shared.lookup(cacheKey) {
      return cachedText
    }
    let fileExtension = documentURL.pathExtension.lowercased()
    let documentText: String?
    if fileExtension == "pdf" {
      documentText = PDFDocument(url: documentURL)?.string
    } else if attributedTextExtensions.contains(fileExtension) {
      documentText = (try? NSAttributedString(url: documentURL, options: [:], documentAttributes: nil))?.string
    } else {
      documentText = nil
    }
    guard let documentText, !documentText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
    if let cacheKey {
      ExtractedDocumentTextCache.shared.store(documentText, for: cacheKey)
    }
    return documentText
  }

  private static func cacheKey(for documentURL: URL) -> ExtractedDocumentTextCache.Key? {
    let standardizedPath = documentURL.standardizedFileURL.path
    guard let attributes = try? FileManager.default.attributesOfItem(atPath: standardizedPath),
      let fileSize = (attributes[.size] as? NSNumber)?.int64Value,
      let modifiedAt = attributes[.modificationDate] as? Date
    else {
      return nil
    }
    return ExtractedDocumentTextCache.Key(
      standardizedPath: standardizedPath,
      fileSize: fileSize,
      modificationTimeInterval: modifiedAt.timeIntervalSinceReferenceDate)
  }
}
