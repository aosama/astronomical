import AppKit
import Foundation
@testable import ThinTalkCanvas
import ThinTalkCore
import XCTest

final class DocumentTextExtractionTests: XCTestCase {
  func test_should_extract_text_from_rtf_and_pdf_document_bytes() throws {
    let rtfDocument = NSAttributedString(string: "Quarterly orbit review: perigee lowered by 4 km.")
    let rtfBytes = try rtfDocument.data(
      from: NSRange(location: 0, length: rtfDocument.length),
      documentAttributes: [.documentType: NSAttributedString.DocumentType.rtf])
    XCTAssertEqual(
      DocumentTextExtraction.extract(fileName: "review.rtf", documentBytes: rtfBytes),
      .text("Quarterly orbit review: perigee lowered by 4 km."))

    let pdfBytes = try Self.singlePagePDF(containing: "Telescope maintenance checklist")
    guard case .text(let pdfText) = DocumentTextExtraction.extract(fileName: "checklist.pdf", documentBytes: pdfBytes) else {
      return XCTFail("a text PDF must yield its words")
    }
    XCTAssertTrue(pdfText.contains("Telescope maintenance checklist"), pdfText)
  }

  func test_should_refuse_unsupported_empty_oversized_and_textless_documents() throws {
    XCTAssertEqual(
      DocumentTextExtraction.extract(fileName: "archive.zip", documentBytes: Data([1, 2, 3])),
      .failed(reason: "“archive.zip” is not a PDF, Word, RTF or OpenDocument file."))
    XCTAssertEqual(
      DocumentTextExtraction.extract(fileName: "blank.pdf", documentBytes: Data()),
      .failed(reason: "“blank.pdf” is empty."))
    let oversizedBytes = Data(count: DocumentTextExtraction.maximumDocumentBytes + 1)
    XCTAssertEqual(
      DocumentTextExtraction.extract(fileName: "huge.pdf", documentBytes: oversizedBytes),
      .failed(reason: "“huge.pdf” is larger than 20 MB."))
    guard case .failed(let reason) = DocumentTextExtraction.extract(fileName: "garbage.pdf", documentBytes: Data("not a pdf".utf8)) else {
      return XCTFail("bytes that are not a readable PDF must be refused")
    }
    XCTAssertTrue(reason.contains("garbage.pdf"), reason)
  }

  func test_should_strip_traversal_and_empty_names_from_attached_file_names() {
    XCTAssertEqual(DocumentTextExtraction.safeFileName("../../etc/passwd.pdf"), "passwd.pdf")
    XCTAssertEqual(DocumentTextExtraction.safeFileName("..hidden.docx"), "hidden.docx")
    XCTAssertEqual(DocumentTextExtraction.safeFileName("   "), "attachment")
    XCTAssertEqual(DocumentTextExtraction.safeFileName("a:b.pdf"), "a_b.pdf")
    XCTAssertEqual(
      DocumentTextExtraction.Outcome.failed(reason: "no").bridgeAnswer,
      ["outcome": "failed", "reason": "no"])
    XCTAssertEqual(DocumentTextExtraction.Outcome.text("hi").bridgeAnswer, ["outcome": "done", "text": "hi"])
  }

  func test_should_preserve_extension_when_truncating_overlong_file_names() {
    let longPDFName = String(repeating: "a", count: 150) + ".pdf"
    let sanitizedPDF = DocumentTextExtraction.safeFileName(longPDFName)
    XCTAssertLessThanOrEqual(sanitizedPDF.count, 120)
    XCTAssertTrue(sanitizedPDF.hasSuffix(".pdf"), sanitizedPDF)

    let longDocxName = String(repeating: "b", count: 140) + ".docx"
    let sanitizedDocx = DocumentTextExtraction.safeFileName(longDocxName)
    XCTAssertLessThanOrEqual(sanitizedDocx.utf8.count, 120)
    XCTAssertTrue(sanitizedDocx.hasSuffix(".docx"), sanitizedDocx)

    let multibytePDFName = String(repeating: "🌟", count: 60) + ".pdf"
    let sanitizedMultibyte = DocumentTextExtraction.safeFileName(multibytePDFName)
    XCTAssertLessThanOrEqual(sanitizedMultibyte.utf8.count, 120)
    XCTAssertTrue(sanitizedMultibyte.hasSuffix(".pdf"), sanitizedMultibyte)
  }

  func test_should_reject_oversized_or_malformed_base64_before_decoding() {
    let oversizedBase64 = String(repeating: "A", count: DocumentTextExtraction.maximumEncodedBase64Characters + 1)
    XCTAssertEqual(
      DocumentTextExtraction.extract(fileName: "huge.pdf", base64EncodedDocument: oversizedBase64),
      .failed(reason: "“huge.pdf” is larger than 20 MB."))
    XCTAssertEqual(
      DocumentTextExtraction.extract(fileName: "broken.pdf", base64EncodedDocument: "!!!not-base64!!!"),
      .failed(reason: "The attached document could not be decoded."))
  }

  func test_should_extract_rtf_off_main_thread_and_cache_result() async throws {
    let scratchDir = FileManager.default.temporaryDirectory.appendingPathComponent("doc-reader-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: scratchDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: scratchDir) }

    let rtfURL = scratchDir.appendingPathComponent("brief.rtf")
    let rtfBytes = try NSAttributedString(string: "Off-main-thread RTF extraction test.")
      .data(from: NSRange(location: 0, length: 36), documentAttributes: [.documentType: NSAttributedString.DocumentType.rtf])
    try rtfBytes.write(to: rtfURL)

    let isolatedCache = BoundedMemoryCache<DocumentTextCacheKey, String>(maximumEntries: 4, maximumBytes: 1_024 * 1_024)
    let firstRead = await Task.detached {
      DocumentTextReader.text(of: rtfURL, useCache: true, cache: isolatedCache)
    }.value
    XCTAssertEqual(firstRead, "Off-main-thread RTF extraction test.")
    XCTAssertEqual(isolatedCache.count, 1)

    let cachedRead = DocumentTextReader.text(of: rtfURL, useCache: true, cache: isolatedCache)
    XCTAssertEqual(cachedRead, "Off-main-thread RTF extraction test.")
  }

  /// Draws one line of text into a PDF page in memory, the way Preview's
  /// "Export as PDF" keeps a text layer.
  private static func singlePagePDF(containing pageText: String) throws -> Data {
    let pdfBytes = NSMutableData()
    var mediaBox = CGRect(x: 0, y: 0, width: 612, height: 792)
    let consumer = try XCTUnwrap(CGDataConsumer(data: pdfBytes as CFMutableData))
    let pdfContext = try XCTUnwrap(CGContext(consumer: consumer, mediaBox: &mediaBox, nil))
    pdfContext.beginPDFPage(nil)
    let graphicsContext = NSGraphicsContext(cgContext: pdfContext, flipped: false)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = graphicsContext
    NSAttributedString(string: pageText, attributes: [.font: NSFont.systemFont(ofSize: 18)])
      .draw(at: CGPoint(x: 72, y: 700))
    NSGraphicsContext.restoreGraphicsState()
    pdfContext.endPDFPage()
    pdfContext.closePDF()
    return pdfBytes as Data
  }
}
