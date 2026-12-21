import AppKit
import ApplicationServices
import PDFKit
import XCTest

@testable import ThinTalkCanvas

/// Verifies saddle-stitch and multi-signature US Letter booklet imposition:
/// pure page-order math across edge/boundary counts, cover extraction, duplex
/// print settings, negative payload parsing, and real vector PDF output.
final class BookletImposerTests: XCTestCase {
  private var scratchDirectory: URL!

  override func setUpWithError() throws {
    try super.setUpWithError()
    scratchDirectory = FileManager.default.temporaryDirectory
      .appendingPathComponent("thintalk-booklet-tests-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: scratchDirectory, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    if let scratchDirectory {
      try? FileManager.default.removeItem(at: scratchDirectory)
    }
    scratchDirectory = nil
    try super.tearDownWithError()
  }

  func test_should_impose_six_and_eight_page_single_booklets_in_exact_saddle_stitch_order() {
    let sixPagePlan = BookletImpositionPlanner.plan(logicalPageCount: 6, options: BookletOptions())
    XCTAssertEqual(sixPagePlan.summary.physicalSheetCount, 2)
    XCTAssertEqual(sixPagePlan.summary.paddedPageCount, 8)
    XCTAssertEqual(sixPagePlan.summary.blankPageCount, 2)
    XCTAssertEqual(sixPagePlan.summary.signatureCount, 1)
    let sixPagePairs = sixPagePlan.emittedSides.map { ($0.leftLogicalPage, $0.rightLogicalPage) }
    XCTAssertEqual(sixPagePairs.count, 4)
    XCTAssertEqual(sixPagePairs[0].0, nil)
    XCTAssertEqual(sixPagePairs[0].1, 1)
    XCTAssertEqual(sixPagePairs[1].0, 2)
    XCTAssertEqual(sixPagePairs[1].1, nil)
    XCTAssertEqual(sixPagePairs[2].0, 6)
    XCTAssertEqual(sixPagePairs[2].1, 3)
    XCTAssertEqual(sixPagePairs[3].0, 4)
    XCTAssertEqual(sixPagePairs[3].1, 5)

    let eightPagePlan = BookletImpositionPlanner.plan(logicalPageCount: 8, options: BookletOptions())
    XCTAssertEqual(eightPagePlan.summary.blankPageCount, 0)
    XCTAssertEqual(eightPagePlan.emittedSides.map(\.leftLogicalPage), [8, 2, 6, 4])
    XCTAssertEqual(eightPagePlan.emittedSides.map(\.rightLogicalPage), [1, 7, 3, 5])
  }

  func test_should_split_longer_books_into_signatures_and_pad_only_the_final_pack_to_four() {
    // 18 pages at 4 sheets (16 pages) per signature -> Pack 1 (4 sheets: 1..16), Pack 2 (1 sheet: 17..18 + 2 blanks).
    let plan = BookletImpositionPlanner.plan(
      logicalPageCount: 18,
      options: BookletOptions(sheetsPerSignature: 4))

    XCTAssertEqual(plan.summary.signatureCount, 2)
    XCTAssertEqual(plan.summary.physicalSheetCount, 5)
    XCTAssertEqual(plan.summary.paddedPageCount, 20)
    XCTAssertEqual(plan.summary.blankPageCount, 2)
    XCTAssertEqual(plan.emittedSides.count, 10)

    // Pack 1 Sheet 1 Front = [16 | 1], Pack 1 Sheet 4 Back = [8 | 9]
    XCTAssertEqual(plan.emittedSides[0].leftLogicalPage, 16)
    XCTAssertEqual(plan.emittedSides[0].rightLogicalPage, 1)
    XCTAssertEqual(plan.emittedSides[0].signatureIndex, 1)
    XCTAssertTrue(plan.emittedSides[0].label.hasPrefix("Pack 1 of 2 · Sheet 1 Front"))
    XCTAssertEqual(plan.emittedSides[7].leftLogicalPage, 8)
    XCTAssertEqual(plan.emittedSides[7].rightLogicalPage, 9)

    // Pack 2 Sheet 1 Front = [nil | 17], Back = [18 | nil]
    XCTAssertEqual(plan.emittedSides[8].leftLogicalPage, nil)
    XCTAssertEqual(plan.emittedSides[8].rightLogicalPage, 17)
    XCTAssertEqual(plan.emittedSides[8].signatureIndex, 2)
    XCTAssertTrue(plan.emittedSides[8].label.hasPrefix("Pack 2 of 2 · Sheet 1 Front"))
    XCTAssertEqual(plan.emittedSides[9].leftLogicalPage, 18)
    XCTAssertEqual(plan.emittedSides[9].rightLogicalPage, nil)

    // Boundary: 33 pages with 4-sheet (16-page) packs -> 3 packs (4 + 4 + 1 = 9 sheets).
    let thirtyThreePlan = BookletImpositionPlanner.plan(
      logicalPageCount: 33,
      options: BookletOptions(sheetsPerSignature: 4))
    XCTAssertEqual(thirtyThreePlan.summary.signatureCount, 3)
    XCTAssertEqual(thirtyThreePlan.summary.physicalSheetCount, 9)
    XCTAssertEqual(thirtyThreePlan.emittedSides.last?.leftLogicalPage, nil)
    XCTAssertEqual(thirtyThreePlan.emittedSides[16].rightLogicalPage, 33)
  }

  func test_should_handle_boundary_page_counts_from_zero_through_five() {
    let emptyPlan = BookletImpositionPlanner.plan(logicalPageCount: 0, options: BookletOptions())
    XCTAssertTrue(emptyPlan.emittedSides.isEmpty)
    XCTAssertEqual(emptyPlan.summary.physicalSheetCount, 0)

    let onePagePlan = BookletImpositionPlanner.plan(logicalPageCount: 1, options: BookletOptions())
    XCTAssertEqual(onePagePlan.summary.physicalSheetCount, 1)
    XCTAssertEqual(onePagePlan.emittedSides.map(\.leftLogicalPage), [nil, nil])
    XCTAssertEqual(onePagePlan.emittedSides.map(\.rightLogicalPage), [1, nil])

    let fourPagePlan = BookletImpositionPlanner.plan(logicalPageCount: 4, options: BookletOptions())
    XCTAssertEqual(fourPagePlan.summary.physicalSheetCount, 1)
    XCTAssertEqual(fourPagePlan.emittedSides.map(\.leftLogicalPage), [4, 2])
    XCTAssertEqual(fourPagePlan.emittedSides.map(\.rightLogicalPage), [1, 3])

    let fivePagePlan = BookletImpositionPlanner.plan(logicalPageCount: 5, options: BookletOptions())
    XCTAssertEqual(fivePagePlan.summary.physicalSheetCount, 2)
    XCTAssertEqual(fivePagePlan.summary.blankPageCount, 3)
    XCTAssertEqual(fivePagePlan.emittedSides.map(\.leftLogicalPage), [nil, 2, nil, 4])
    XCTAssertEqual(fivePagePlan.emittedSides.map(\.rightLogicalPage), [1, nil, 3, 5])
  }

  func test_should_extract_separate_cardstock_cover_and_filter_sheet_passes_cleanly() {
    let allPlan = BookletImpositionPlanner.plan(
      logicalPageCount: 6,
      options: BookletOptions(separateCoverSheet: true, sheetPass: .all))
    XCTAssertEqual(allPlan.summary.coverSheetCount, 1)
    XCTAssertEqual(allPlan.summary.interiorSheetCount, 2)
    XCTAssertEqual(allPlan.summary.physicalSheetCount, 3)
    // Combined duplex PDF emits 2 cover sides + 4 interior sides so sheets stay aligned.
    XCTAssertEqual(allPlan.emittedSides.count, 6)
    XCTAssertTrue(allPlan.emittedSides[0].isCoverSheet)
    XCTAssertEqual(allPlan.emittedSides[0].rightLogicalPage, 1)
    XCTAssertTrue(allPlan.emittedSides[1].isCoverSheet)
    XCTAssertEqual(allPlan.emittedSides[1].leftLogicalPage, nil)
    // Interior starts with page 2 on Sheet 1 Front right
    XCTAssertEqual(allPlan.emittedSides[2].rightLogicalPage, 2)

    // Cover-only emits 1 single-sided cardstock sheet (no blank inside pass to jam thick paper).
    let coverOnly = BookletImpositionPlanner.plan(
      logicalPageCount: 6,
      options: BookletOptions(separateCoverSheet: true, sheetPass: .cover))
    XCTAssertEqual(coverOnly.emittedSides.count, 1)
    XCTAssertTrue(coverOnly.emittedSides[0].isCoverSheet)
    XCTAssertEqual(coverOnly.emittedSides[0].rightLogicalPage, 1)

    // Interior-only emits the 4 interior sides (2 sheets).
    let interiorOnly = BookletImpositionPlanner.plan(
      logicalPageCount: 6,
      options: BookletOptions(separateCoverSheet: true, sheetPass: .interior))
    XCTAssertEqual(interiorOnly.emittedSides.count, 4)
    XCTAssertTrue(interiorOnly.emittedSides.allSatisfy { !$0.isCoverSheet })

    // Single-sided Fronts / Backs for separate cover operate on the interior sheets.
    let fronts = BookletImpositionPlanner.plan(
      logicalPageCount: 6,
      options: BookletOptions(separateCoverSheet: true, sheetPass: .fronts))
    let backs = BookletImpositionPlanner.plan(
      logicalPageCount: 6,
      options: BookletOptions(separateCoverSheet: true, sheetPass: .backs))
    XCTAssertEqual(fronts.emittedSides.count, 2)
    XCTAssertEqual(backs.emittedSides.count, 2)
    XCTAssertTrue(fronts.emittedSides.allSatisfy { !$0.isBackSide })
    XCTAssertTrue(backs.emittedSides.allSatisfy { $0.isBackSide })

    // Edge case: 1-page doc with separate cover has 0 interior sheets.
    let onePageInterior = BookletImpositionPlanner.plan(
      logicalPageCount: 1,
      options: BookletOptions(separateCoverSheet: true, sheetPass: .interior))
    XCTAssertTrue(onePageInterior.emittedSides.isEmpty)
  }

  func test_should_rotate_only_back_sides_when_long_edge_flip_is_enabled_and_build_reading_spreads() {
    let plan = BookletImpositionPlanner.plan(
      logicalPageCount: 6,
      options: BookletOptions(flipBackSides180: true))
    XCTAssertEqual(plan.emittedSides.map(\.rotate180), [false, true, false, true])

    XCTAssertEqual(plan.readingSpreads.map(\.leftLogicalPage), [nil, 2, 4, 6])
    XCTAssertEqual(plan.readingSpreads.map(\.rightLogicalPage), [1, 3, 5, nil])

    let separateCoverSpreads = BookletImpositionPlanner.plan(
      logicalPageCount: 5,
      options: BookletOptions(separateCoverSheet: true))
    // Cover [nil|1], Opening [nil|2], Spread [3|4], Back [5|nil]
    XCTAssertEqual(separateCoverSpreads.readingSpreads.map(\.leftLogicalPage), [nil, nil, 3, 5])
    XCTAssertEqual(separateCoverSpreads.readingSpreads.map(\.rightLogicalPage), [1, 2, 4, nil])
  }

  func test_should_parse_booklet_payload_and_reject_invalid_values_safely() throws {
    let validRequest = try XCTUnwrap(
      ExportedFileRequest(payload: [
        "format": "pdf",
        "suggestedName": "Captain Zoe",
        "html": "<p>Story</p>",
        "booklet": [
          "enabled": true,
          "sheetsPerSignature": 5,
          "separateCoverSheet": true,
          "showFoldMarks": false,
          "flipBackSides180": true,
          "sheetPass": "cover",
          "previewMode": "book",
        ],
      ]))
    XCTAssertEqual(
      validRequest.booklet,
      BookletOptions(
        sheetsPerSignature: 5,
        separateCoverSheet: true,
        showFoldMarks: false,
        flipBackSides180: true,
        sheetPass: .cover,
        previewMode: .book))
    XCTAssertEqual(validRequest.suggestedFileName, "Captain Zoe (Cover).pdf")

    // Negative cases: disabled, invalid signature count, boolean number, unknown enums, non-PDF format.
    XCTAssertNil(BookletOptions.parse(from: ["enabled": false, "sheetsPerSignature": 4]))
    XCTAssertEqual(
      BookletOptions.parse(from: [
        "enabled": true,
        "sheetsPerSignature": 99,
        "sheetPass": "bogus",
        "previewMode": "bogus",
      ]),
      BookletOptions(sheetsPerSignature: nil, sheetPass: .all, previewMode: .sheets))
    XCTAssertEqual(
      BookletOptions.parse(from: ["enabled": true, "sheetsPerSignature": true])?.sheetsPerSignature,
      nil)

    let docxRequest = try XCTUnwrap(
      ExportedFileRequest(payload: [
        "format": "docx",
        "suggestedName": "Captain Zoe",
        "base64": Data("PK".utf8).base64EncodedString(),
        "booklet": ["enabled": true, "sheetsPerSignature": 4],
      ]))
    XCTAssertNil(docxRequest.booklet)
    XCTAssertEqual(docxRequest.suggestedFileName, "Captain Zoe.docx")
  }

  @MainActor
  func test_should_configure_landscape_letter_and_matching_duplex_mode_for_booklet_print_info() {
    let shortEdgeDuplex = ExportPDFPrinter.printInfo(forBookletPrint: BookletOptions(sheetPass: .all))
    XCTAssertEqual(shortEdgeDuplex.jobDisposition, .spool)
    XCTAssertEqual(shortEdgeDuplex.orientation, .landscape)
    XCTAssertEqual(shortEdgeDuplex.paperSize.width, 792, accuracy: 2)
    XCTAssertEqual(shortEdgeDuplex.paperSize.height, 612, accuracy: 2)
    XCTAssertEqual(ExportPDFPrinter.duplexMode(of: shortEdgeDuplex), PMDuplexMode(kPMDuplexTumble))

    let longEdgeDuplex = ExportPDFPrinter.printInfo(
      forBookletPrint: BookletOptions(flipBackSides180: true, sheetPass: .interior))
    XCTAssertEqual(ExportPDFPrinter.duplexMode(of: longEdgeDuplex), PMDuplexMode(kPMDuplexNoTumble))

    for singleSidedPass in [BookletSheetPass.cover, .fronts, .backs] {
      let singleSidedInfo = ExportPDFPrinter.printInfo(forBookletPrint: BookletOptions(sheetPass: singleSidedPass))
      XCTAssertEqual(
        ExportPDFPrinter.duplexMode(of: singleSidedInfo), PMDuplexMode(kPMDuplexNone),
        "single-sided pass \(singleSidedPass) must disable duplex")
    }
  }

  @MainActor
  func test_should_impose_real_html_into_vector_landscape_letter_pdf_with_selectable_text_and_preview() async throws {
    let pageBlocks = (1...6).map { pageNumber in
      let pageBreak = pageNumber > 1 ? "page-break-before: always;" : ""
      return "<section style=\"\(pageBreak)\"><h1>BOOKLET_PAGE_\(pageNumber)</h1><p>Classroom story content for chapter \(pageNumber).</p></section>"
    }.joined()
    let html = "<!DOCTYPE html><html><body>\(pageBlocks)</body></html>"
    let imposedURL = scratchDirectory.appendingPathComponent("Story (Booklet).pdf")

    try await ExportPDFPrinter.printBookletPDF(html: html, booklet: BookletOptions(), to: imposedURL)

    let imposedDocument = try XCTUnwrap(PDFDocument(url: imposedURL))
    XCTAssertEqual(imposedDocument.pageCount, 4, "6 logical pages impose onto 2 Letter sheets = 4 sides")

    let sheet1Front = try XCTUnwrap(imposedDocument.page(at: 0))
    XCTAssertEqual(sheet1Front.bounds(for: .mediaBox).width, 792, accuracy: 1)
    XCTAssertEqual(sheet1Front.bounds(for: .mediaBox).height, 612, accuracy: 1)
    XCTAssertTrue(sheet1Front.string?.contains("BOOKLET_PAGE_1") == true, "front cover is on Sheet 1 Front")
    XCTAssertFalse(sheet1Front.string?.contains("BOOKLET_PAGE_2") == true)

    // Verify Sheet 2 Front holds Page 6 on the left and Page 3 on the right!
    let sheet2Front = try XCTUnwrap(imposedDocument.page(at: 2))
    let sheet2Text = try XCTUnwrap(sheet2Front.string)
    XCTAssertTrue(sheet2Text.contains("BOOKLET_PAGE_6"))
    XCTAssertTrue(sheet2Text.contains("BOOKLET_PAGE_3"))
    let page6Bounds = try XCTUnwrap(sheet2Front.selection(for: NSRange(sheet2Text.range(of: "BOOKLET_PAGE_6")!, in: sheet2Text))?.bounds(for: sheet2Front))
    let page3Bounds = try XCTUnwrap(sheet2Front.selection(for: NSRange(sheet2Text.range(of: "BOOKLET_PAGE_3")!, in: sheet2Text))?.bounds(for: sheet2Front))
    XCTAssertLessThan(page6Bounds.maxX, 396, "page 6 must sit cleanly on the left half")
    XCTAssertGreaterThan(page3Bounds.minX, 396, "page 3 must sit cleanly on the right half")

    // Verify native preview renderer returns exact labels & summary in both sheets and book modes.
    let sheetPreview = try await ExportPDFPreviewRenderer.render(
      html: html, paperSize: BookletOptions.letterLandscapeSheetSize,
      booklet: BookletOptions(previewMode: .sheets), targetWidthPixels: 440)
    XCTAssertEqual(sheetPreview.pageCount, 4)
    XCTAssertEqual(sheetPreview.pages.count, 4)
    XCTAssertEqual(sheetPreview.pageLabels?.first, "Sheet 1 Front · Pages Blank | 1")
    XCTAssertEqual(sheetPreview.bookletSummary?.physicalSheetCount, 2)
    XCTAssertEqual(sheetPreview.bookletSummary?.logicalPageCount, 6)

    let bookPreview = try await ExportPDFPreviewRenderer.render(
      html: html, paperSize: BookletOptions.letterLandscapeSheetSize,
      booklet: BookletOptions(previewMode: .book), targetWidthPixels: 440)
    XCTAssertEqual(bookPreview.pageCount, 4)
    XCTAssertEqual(bookPreview.pageLabels, [
      "Front Cover · Page 1",
      "Pages 2 – 3",
      "Pages 4 – 5",
      "Page 6 · Back",
    ])
  }

  func test_should_throw_empty_document_when_imposing_zero_page_pdf() {
    let emptyPDF = PDFDocument()
    let outputURL = scratchDirectory.appendingPathComponent("empty.pdf")
    XCTAssertThrowsError(try BookletPDFImposer.writeImposedPDF(from: emptyPDF, options: BookletOptions(), to: outputURL)) { error in
      XCTAssertEqual(error as? BookletPDFImposer.ImposeError, .emptyDocument)
    }
  }

  @MainActor
  func test_should_write_separate_cover_and_rotated_long_edge_backs_as_landscape_letter_pdfs() async throws {
    let pageBlocks = (1...5).map { pageNumber in
      let pageBreak = pageNumber > 1 ? "page-break-before: always;" : ""
      return "<section style=\"\(pageBreak)\"><h1>COVER_TEST_\(pageNumber)</h1><p>Body \(pageNumber)</p></section>"
    }.joined()
    let html = "<!DOCTYPE html><html><body>\(pageBlocks)</body></html>"

    let coverURL = scratchDirectory.appendingPathComponent("Story (Cover).pdf")
    try await ExportPDFPrinter.printBookletPDF(
      html: html,
      booklet: BookletOptions(separateCoverSheet: true, showFoldMarks: true, sheetPass: .cover),
      to: coverURL)
    let coverDoc = try XCTUnwrap(PDFDocument(url: coverURL))
    XCTAssertEqual(coverDoc.pageCount, 1, "cardstock cover pass emits a single outside wrap page")
    let coverPage = try XCTUnwrap(coverDoc.page(at: 0))
    XCTAssertEqual(coverPage.bounds(for: .mediaBox).width, 792, accuracy: 1)
    XCTAssertEqual(coverPage.bounds(for: .mediaBox).height, 612, accuracy: 1)
    XCTAssertTrue(coverPage.string?.contains("COVER_TEST_1") == true)

    let interiorURL = scratchDirectory.appendingPathComponent("Story (Interior).pdf")
    try await ExportPDFPrinter.printBookletPDF(
      html: html,
      booklet: BookletOptions(separateCoverSheet: true, flipBackSides180: true, sheetPass: .interior),
      to: interiorURL)
    let interiorDoc = try XCTUnwrap(PDFDocument(url: interiorURL))
    XCTAssertEqual(interiorDoc.pageCount, 2, "4 interior pages (2..5) fit on 1 double-sided Letter sheet")
    let interiorBack = try XCTUnwrap(interiorDoc.page(at: 1))
    XCTAssertEqual(interiorBack.bounds(for: .mediaBox).width, 792, accuracy: 1)
    XCTAssertEqual(interiorBack.bounds(for: .mediaBox).height, 612, accuracy: 1)
    XCTAssertTrue(interiorBack.string?.contains("COVER_TEST_3") == true)
    XCTAssertTrue(interiorBack.string?.contains("COVER_TEST_4") == true)
  }
}
