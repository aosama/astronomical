import AppKit
import PDFKit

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

  static func text(of documentURL: URL) -> String? {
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
    return documentText
  }
}
