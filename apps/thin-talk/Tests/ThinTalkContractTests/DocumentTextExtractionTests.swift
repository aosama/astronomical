import AppKit
import Foundation
import ThinTalkCanvas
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
