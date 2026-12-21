import AppKit
import CoreGraphics
import Foundation
import ImageIO
import PDFKit
import UniformTypeIdentifiers

/// Rendered bitmap pages of a PDF export, matching the exact pagination and
/// margins produced by `ExportPDFPrinter` (or imposed Landscape Letter sheets /
/// book spreads when booklet mode is active).
public struct RenderedPDFPreview: Encodable, Equatable, Sendable {
  public let pageCount: Int
  public let pages: [String]
  public let pageLabels: [String]?
  public let bookletSummary: BookletSummary?

  public init(
    pageCount: Int,
    pages: [String],
    pageLabels: [String]? = nil,
    bookletSummary: BookletSummary? = nil
  ) {
    self.pageCount = pageCount
    self.pages = pages
    self.pageLabels = pageLabels
    self.bookletSummary = bookletSummary
  }
}

/// Prints an export HTML document through `ExportPDFPrinter` to a temporary PDF
/// and rasterizes each page as a crisp white-backed JPEG data URL so the export
/// sheet shows the exact discrete pages that will be saved or printed.
public enum ExportPDFPreviewRenderer {
  /// Caps transferred preview images so unusually long chats stay responsive.
  public static let maximumRenderedPages = 40
  public static let defaultTargetWidthPixels: CGFloat = 1100
  private static let jpegCompressionQuality: CGFloat = 0.85

  @MainActor
  public static func render(
    html: String,
    paperSize: NSSize,
    booklet: BookletOptions? = nil,
    targetWidthPixels: CGFloat = defaultTargetWidthPixels,
    singlePageIndex: Int? = nil
  ) async throws -> RenderedPDFPreview {
    if let booklet {
      return try await renderBooklet(
        html: html, booklet: booklet, targetWidthPixels: targetWidthPixels, singlePageIndex: singlePageIndex)
    }
    let tempURL = FileManager.default.temporaryDirectory
      .appendingPathComponent("thintalk-export-preview-\(UUID().uuidString).pdf")
    try await ExportPDFPrinter(paperSize: paperSize).printPDF(html: html, to: tempURL)
    return await Task.detached(priority: .userInitiated) {
      defer { try? FileManager.default.removeItem(at: tempURL) }
      return rasterizePDF(
        at: tempURL, targetWidthPixels: targetWidthPixels, singlePageIndex: singlePageIndex,
        allLabels: nil, bookletSummary: nil)
    }.value
  }

  @MainActor
  private static func renderBooklet(
    html: String,
    booklet: BookletOptions,
    targetWidthPixels: CGFloat,
    singlePageIndex: Int?
  ) async throws -> RenderedPDFPreview {
    let logicalURL = FileManager.default.temporaryDirectory
      .appendingPathComponent("thintalk-booklet-preview-logical-\(UUID().uuidString).pdf")
    let outputURL = FileManager.default.temporaryDirectory
      .appendingPathComponent("thintalk-booklet-preview-output-\(UUID().uuidString).pdf")
    try await ExportPDFPrinter(
      paperSize: BookletOptions.halfLetterLogicalPageSize,
      marginPoints: BookletOptions.logicalPageMarginPoints
    ).printPDF(html: html, to: logicalURL)
    return await Task.detached(priority: .userInitiated) {
      defer {
        try? FileManager.default.removeItem(at: logicalURL)
        try? FileManager.default.removeItem(at: outputURL)
      }
      guard let logicalDocument = PDFDocument(url: logicalURL), logicalDocument.pageCount > 0 else {
        return RenderedPDFPreview(pageCount: 0, pages: [])
      }
      let plan = BookletImpositionPlanner.plan(logicalPageCount: logicalDocument.pageCount, options: booklet)
      guard let labels = writeBookletPreviewPDF(from: logicalDocument, plan: plan, booklet: booklet, to: outputURL) else {
        return RenderedPDFPreview(pageCount: 0, pages: [], pageLabels: [], bookletSummary: plan.summary)
      }
      return rasterizePDF(
        at: outputURL, targetWidthPixels: targetWidthPixels, singlePageIndex: singlePageIndex,
        allLabels: labels, bookletSummary: plan.summary)
    }.value
  }

  private static func writeBookletPreviewPDF(
    from logicalDocument: PDFDocument,
    plan: BookletImpositionPlan,
    booklet: BookletOptions,
    to outputURL: URL
  ) -> [String]? {
    do {
      if booklet.previewMode == .book {
        try BookletPDFImposer.writeReadingSpreadsPDF(from: logicalDocument, plan: plan, to: outputURL)
        return plan.readingSpreads.map(\.label)
      }
      guard !plan.emittedSides.isEmpty else { return nil }
      try BookletPDFImposer.writeImposedPDF(from: logicalDocument, options: booklet, to: outputURL)
      return plan.emittedSides.map(\.label)
    } catch {
      return nil
    }
  }

  private static func rasterizePDF(
    at pdfURL: URL,
    targetWidthPixels: CGFloat,
    singlePageIndex: Int?,
    allLabels: [String]?,
    bookletSummary: BookletSummary?
  ) -> RenderedPDFPreview {
    guard let document = PDFDocument(url: pdfURL), document.pageCount > 0 else {
      return RenderedPDFPreview(pageCount: 0, pages: [], pageLabels: allLabels.map { _ in [] }, bookletSummary: bookletSummary)
    }
    let totalPages = document.pageCount
    let pageIndices: [Int]
    if let singlePageIndex {
      guard singlePageIndex >= 0, singlePageIndex < totalPages else {
        return RenderedPDFPreview(pageCount: totalPages, pages: [], pageLabels: allLabels.map { _ in [] }, bookletSummary: bookletSummary)
      }
      pageIndices = [singlePageIndex]
    } else {
      pageIndices = Array(0..<min(totalPages, maximumRenderedPages))
    }
    var dataURLs: [String] = []
    var renderedLabels: [String]? = allLabels != nil ? [] : nil
    dataURLs.reserveCapacity(pageIndices.count)
    for pageIndex in pageIndices {
      guard let page = document.page(at: pageIndex),
            let encodedPage = encodePageAsJPEGDataURL(page, targetWidthPixels: targetWidthPixels)
      else { continue }
      dataURLs.append(encodedPage)
      if let allLabels, pageIndex < allLabels.count {
        renderedLabels?.append(allLabels[pageIndex])
      }
    }
    return RenderedPDFPreview(
      pageCount: totalPages, pages: dataURLs, pageLabels: renderedLabels, bookletSummary: bookletSummary)
  }

  private static func encodePageAsJPEGDataURL(_ page: PDFPage, targetWidthPixels: CGFloat) -> String? {
    let mediaBox = page.bounds(for: .mediaBox)
    guard mediaBox.width > 0, mediaBox.height > 0 else { return nil }
    let scale = max(0.5, min(3.0, targetWidthPixels / mediaBox.width))
    let pixelWidth = max(1, Int((mediaBox.width * scale).rounded()))
    let pixelHeight = max(1, Int((mediaBox.height * scale).rounded()))
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(
            data: nil, width: pixelWidth, height: pixelHeight, bitsPerComponent: 8, bytesPerRow: 0,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { return nil }
    context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
    context.fill(CGRect(x: 0, y: 0, width: pixelWidth, height: pixelHeight))
    context.interpolationQuality = .high
    context.scaleBy(x: CGFloat(pixelWidth) / mediaBox.width, y: CGFloat(pixelHeight) / mediaBox.height)
    context.translateBy(x: -mediaBox.origin.x, y: -mediaBox.origin.y)
    page.draw(with: .mediaBox, to: context)
    guard let image = context.makeImage() else { return nil }
    let outputData = NSMutableData()
    guard let destination = CGImageDestinationCreateWithData(outputData, UTType.jpeg.identifier as CFString, 1, nil) else {
      return nil
    }
    let options = [kCGImageDestinationLossyCompressionQuality: jpegCompressionQuality] as CFDictionary
    CGImageDestinationAddImage(destination, image, options)
    guard CGImageDestinationFinalize(destination) else { return nil }
    return "data:image/jpeg;base64,\((outputData as Data).base64EncodedString())"
  }
}
