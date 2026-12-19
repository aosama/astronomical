import AppKit
import PDFKit
import ThinTalkCore

struct DocumentTextCacheKey: Hashable, Sendable {
  let standardizedPath: String
  let fileSize: Int64
  let modificationTimeInterval: TimeInterval
}

/// Reads the text out of documents that are not plain text, using what
/// macOS already knows how to open: PDF, Word, RTF and OpenDocument text.
///
/// Course material is mostly PDF and Word, so a student pointing Astro at a
/// lecture handout or an assignment brief must get its words, not a
/// refusal. Scanned pages with no text layer yield nothing; that is
/// reported as "cannot be read", not as an empty document.
enum DocumentTextReader {
  private static let documentTypeByExtension: [String: NSAttributedString.DocumentType] = [
    "docx": .officeOpenXML,
    "doc": .docFormat,
    "rtf": .rtf,
    "rtfd": .rtfd,
    "odt": .openDocument,
  ]
  /// Bounded LRU cache keyed by path, size, and mtime so multi-page `read`
  /// loops parse each document once while capping resident memory at 16 MB.
  static let sharedCache = BoundedMemoryCache<DocumentTextCacheKey, String>(
    maximumEntries: 8,
    maximumBytes: 16 * 1024 * 1024,
    timeToLiveSeconds: 10 * 60,
    evictsOnMemoryPressure: true)

  /// Every extension read here, which `DocumentFormat` must refuse to change:
  /// a document read as its words alone would be spoiled by writing them back.
  static var readExtensions: Set<String> { Set(documentTypeByExtension.keys).union(["pdf"]) }

  static func text(
    of documentURL: URL,
    useCache: Bool = true,
    cache: BoundedMemoryCache<DocumentTextCacheKey, String> = sharedCache
  ) -> String? {
    let fileExtension = documentURL.pathExtension.lowercased()
    // Directory bundles (`.rtfd`) can change interior files without updating the
    // bundle directory's own size/mtime, so skip caching them.
    let cacheKey = (useCache && fileExtension != "rtfd") ? cacheKey(for: documentURL) : nil
    if let cacheKey, let cachedText = cache.lookup(cacheKey) {
      return cachedText
    }
    let documentText: String?
    if fileExtension == "pdf" {
      documentText = PDFDocument(url: documentURL)?.string
    } else if let pinnedDocumentType = documentTypeByExtension[fileExtension] {
      documentText = readAttributedTextOnMainThread(at: documentURL, documentType: pinnedDocumentType)
    } else {
      documentText = nil
    }
    guard let documentText, !documentText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
    if let cacheKey {
      cache.store(documentText, for: cacheKey, costBytes: documentText.utf8.count)
    }
    return documentText
  }

  /// AppKit's `NSAttributedString` document importers require main-thread
  /// execution; pinning `.documentType` prevents AppKit from sniffing disguised
  /// HTML and invoking WebKit's HTML importer.
  private static func readAttributedTextOnMainThread(
    at documentURL: URL,
    documentType: NSAttributedString.DocumentType
  ) -> String? {
    let options: [NSAttributedString.DocumentReadingOptionKey: Any] = [.documentType: documentType]
    if Thread.isMainThread {
      return (try? NSAttributedString(url: documentURL, options: options, documentAttributes: nil))?.string
    }
    return DispatchQueue.main.sync {
      (try? NSAttributedString(url: documentURL, options: options, documentAttributes: nil))?.string
    }
  }

  private static func cacheKey(for documentURL: URL) -> DocumentTextCacheKey? {
    let resolvedPath = documentURL.resolvingSymlinksInPath().standardizedFileURL.path
    guard let attributes = try? FileManager.default.attributesOfItem(atPath: resolvedPath),
      let fileSize = (attributes[.size] as? NSNumber)?.int64Value,
      let modifiedAt = attributes[.modificationDate] as? Date
    else {
      return nil
    }
    return DocumentTextCacheKey(
      standardizedPath: resolvedPath,
      fileSize: fileSize,
      modificationTimeInterval: modifiedAt.timeIntervalSinceReferenceDate)
  }
}
