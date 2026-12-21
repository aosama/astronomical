import CoreGraphics
import Foundation
import PDFKit

/// Draws imposed Landscape US Letter booklet PDFs and folded reading-order
/// spread PDFs directly from a logical Half-Letter `PDFDocument` using native
/// vector CoreGraphics drawing so text remains selectable and illustrations
/// stay at full print resolution.
public enum BookletPDFImposer {
  public enum ImposeError: Error, Equatable {
    case emptyDocument
    case couldNotCreatePDFContext
    case couldNotWritePDF
  }

  private static let foldMarkLengthPoints: CGFloat = 12
  private static let foldMarkLineWidthPoints: CGFloat = 0.6
  private static let foldMarkStrokeGray: CGFloat = 0.58
  private static let bookCreaseLineWidthPoints: CGFloat = 0.8
  private static let bookCreaseStrokeGray: CGFloat = 0.80

  /// Imposes `sourceDocument` (paginated at Half Letter) into a crisp vector
  /// Landscape US Letter PDF at `destinationURL`, returning the imposition plan.
  @discardableResult
  public static func writeImposedPDF(
    from sourceDocument: PDFDocument,
    options: BookletOptions,
    to destinationURL: URL
  ) throws -> BookletImpositionPlan {
    let plan = BookletImpositionPlanner.plan(logicalPageCount: sourceDocument.pageCount, options: options)
    guard !plan.emittedSides.isEmpty else {
      throw ImposeError.emptyDocument
    }
    try renderSheetSides(plan.emittedSides, from: sourceDocument, showFoldMarks: options.showFoldMarks, to: destinationURL)
    return plan
  }

  /// Writes a reading-order book-spread PDF (used by the live `Book view`
  /// preview) at `destinationURL` so teachers can inspect spreads before print.
  public static func writeReadingSpreadsPDF(
    from sourceDocument: PDFDocument,
    plan: BookletImpositionPlan,
    to destinationURL: URL
  ) throws {
    guard !plan.readingSpreads.isEmpty else {
      throw ImposeError.emptyDocument
    }
    var sheetRect = CGRect(origin: .zero, size: BookletOptions.letterLandscapeSheetSize)
    guard let context = CGContext(destinationURL as CFURL, mediaBox: &sheetRect, nil) else {
      throw ImposeError.couldNotCreatePDFContext
    }
    for spread in plan.readingSpreads {
      context.beginPDFPage(nil)
      drawWhiteSheetBackground(in: context, rect: sheetRect)
      drawSpreadPages(
        leftPageNumber: spread.leftLogicalPage,
        rightPageNumber: spread.rightLogicalPage,
        from: sourceDocument,
        in: context,
        sheetSize: sheetRect.size,
        applyGutterShift: true)
      drawBookViewSpineCrease(in: context, sheetSize: sheetRect.size)
      context.endPDFPage()
    }
    context.closePDF()
    guard FileManager.default.fileExists(atPath: destinationURL.path) else {
      throw ImposeError.couldNotWritePDF
    }
  }

  private static func renderSheetSides(
    _ sides: [BookletSheetSide],
    from sourceDocument: PDFDocument,
    showFoldMarks: Bool,
    to destinationURL: URL
  ) throws {
    var sheetRect = CGRect(origin: .zero, size: BookletOptions.letterLandscapeSheetSize)
    guard let context = CGContext(destinationURL as CFURL, mediaBox: &sheetRect, nil) else {
      throw ImposeError.couldNotCreatePDFContext
    }
    for side in sides {
      context.beginPDFPage(nil)
      drawWhiteSheetBackground(in: context, rect: sheetRect)
      context.saveGState()
      if side.rotate180 {
        // Long-edge copiers flip Landscape sheets head-to-foot; rotating back
        // sides 180° around the sheet center guarantees right-side-up pages.
        context.translateBy(x: sheetRect.width, y: sheetRect.height)
        context.rotate(by: .pi)
      }
      drawSpreadPages(
        leftPageNumber: side.leftLogicalPage,
        rightPageNumber: side.rightLogicalPage,
        from: sourceDocument,
        in: context,
        sheetSize: sheetRect.size,
        applyGutterShift: true)
      if showFoldMarks {
        drawCenterFoldAndStapleMarks(in: context, sheetSize: sheetRect.size)
      }
      context.restoreGState()
      context.endPDFPage()
    }
    context.closePDF()
    guard FileManager.default.fileExists(atPath: destinationURL.path) else {
      throw ImposeError.couldNotWritePDF
    }
  }

  private static func drawWhiteSheetBackground(in context: CGContext, rect: CGRect) {
    context.saveGState()
    context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
    context.fill(rect)
    context.restoreGState()
  }

  private static func drawSpreadPages(
    leftPageNumber: Int?,
    rightPageNumber: Int?,
    from sourceDocument: PDFDocument,
    in context: CGContext,
    sheetSize: CGSize,
    applyGutterShift: Bool
  ) {
    let halfWidth = sheetSize.width / 2
    let leftSlot = CGRect(x: 0, y: 0, width: halfWidth, height: sheetSize.height)
    let rightSlot = CGRect(x: halfWidth, y: 0, width: halfWidth, height: sheetSize.height)
    let gutterShift = applyGutterShift ? BookletOptions.spineGutterShiftPoints : 0

    if let leftPageNumber, let leftPage = sourceDocument.page(at: leftPageNumber - 1) {
      drawLogicalPage(leftPage, into: leftSlot, horizontalOffset: -gutterShift, in: context)
    }
    if let rightPageNumber, let rightPage = sourceDocument.page(at: rightPageNumber - 1) {
      drawLogicalPage(rightPage, into: rightSlot, horizontalOffset: gutterShift, in: context)
    }
  }

  private static func drawLogicalPage(
    _ page: PDFPage,
    into targetSlot: CGRect,
    horizontalOffset: CGFloat,
    in context: CGContext
  ) {
    let mediaBox = page.bounds(for: .mediaBox)
    guard mediaBox.width > 0, mediaBox.height > 0 else { return }
    let scale = min(targetSlot.width / mediaBox.width, targetSlot.height / mediaBox.height)
    let drawnWidth = mediaBox.width * scale
    let drawnHeight = mediaBox.height * scale
    let originX = targetSlot.minX + (targetSlot.width - drawnWidth) / 2 + horizontalOffset
    let originY = targetSlot.minY + (targetSlot.height - drawnHeight) / 2

    context.saveGState()
    context.clip(to: targetSlot)
    context.translateBy(x: originX, y: originY)
    context.scaleBy(x: scale, y: scale)
    context.translateBy(x: -mediaBox.origin.x, y: -mediaBox.origin.y)
    page.draw(with: .mediaBox, to: context)
    context.restoreGState()
  }

  /// Draws unobtrusive hairline fold ticks at top/bottom of the spine plus two
  /// tiny staple-guide crosses at 1/4 and 3/4 sheet height along the crease.
  private static func drawCenterFoldAndStapleMarks(in context: CGContext, sheetSize: CGSize) {
    let spineX = sheetSize.width / 2
    context.saveGState()
    context.setStrokeColor(gray: foldMarkStrokeGray, alpha: 1)
    context.setLineWidth(foldMarkLineWidthPoints)

    // Top and bottom fold edge ticks
    context.move(to: CGPoint(x: spineX, y: 0))
    context.addLine(to: CGPoint(x: spineX, y: foldMarkLengthPoints))
    context.move(to: CGPoint(x: spineX, y: sheetSize.height - foldMarkLengthPoints))
    context.addLine(to: CGPoint(x: spineX, y: sheetSize.height))

    // Subtle staple position marks at 25% and 75% along the vertical fold
    let stapleMarkHalfSpan: CGFloat = 3
    for stapleRatio in [0.25, 0.75] as [CGFloat] {
      let stapleY = sheetSize.height * stapleRatio
      context.move(to: CGPoint(x: spineX - stapleMarkHalfSpan, y: stapleY))
      context.addLine(to: CGPoint(x: spineX + stapleMarkHalfSpan, y: stapleY))
      context.move(to: CGPoint(x: spineX, y: stapleY - stapleMarkHalfSpan))
      context.addLine(to: CGPoint(x: spineX, y: stapleY + stapleMarkHalfSpan))
    }

    context.strokePath()
    context.restoreGState()
  }

  private static func drawBookViewSpineCrease(in context: CGContext, sheetSize: CGSize) {
    let spineX = sheetSize.width / 2
    context.saveGState()
    context.setStrokeColor(gray: bookCreaseStrokeGray, alpha: 1)
    context.setLineWidth(bookCreaseLineWidthPoints)
    context.setLineDash(phase: 0, lengths: [3, 3])
    context.move(to: CGPoint(x: spineX, y: 0))
    context.addLine(to: CGPoint(x: spineX, y: sheetSize.height))
    context.strokePath()
    context.restoreGState()
  }
}
