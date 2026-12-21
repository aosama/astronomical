import CoreGraphics
import Foundation

/// Which subset of physical sheets a booklet export emits.
///
/// Supports both automatic double-sided printers (`all`, `interior`),
/// dedicated single-sided cardstock cover runs (`cover`), and two-pass manual
/// duplexing on single-sided classroom printers (`fronts`, `backs`).
public enum BookletSheetPass: String, CaseIterable, Codable, Sendable {
  case all
  case cover
  case interior
  case fronts
  case backs
}

/// What the live preview renders when booklet mode is active.
public enum BookletPreviewMode: String, CaseIterable, Codable, Sendable {
  /// Actual Landscape Letter sheets as the printer outputs them.
  case sheets
  /// Finished folded book in reading order (cover, interior spreads, back).
  case book
}

/// Complete configuration for US Letter saddle-stitch and multi-signature booklet
/// imposition. Logical pages are paginated at Half Letter (5.5 × 8.5 in) and
/// imposed 1:1 onto Landscape US Letter (11 × 8.5 in) sheets.
public struct BookletOptions: Equatable, Sendable {
  /// US Letter Landscape sheet in PDF points (11 × 8.5 in).
  public static let letterLandscapeSheetSize = CGSize(width: 792, height: 612)
  /// Half Letter / Statement logical page in PDF points (5.5 × 8.5 in).
  public static let halfLetterLogicalPageSize = CGSize(width: 396, height: 612)
  /// Slightly tighter Half-Letter margins (0.75 in) so booklet text and art
  /// breathe naturally while leaving room for the spine gutter shift.
  public static let logicalPageMarginPoints: CGFloat = 54
  /// Horizontal outward shift applied away from the center fold so text and
  /// images stay clear of the staple crease without clipping outer margins.
  public static let spineGutterShiftPoints: CGFloat = 9
  public static let allowedSheetsPerSignature: Set<Int> = [4, 5, 8]

  /// Sheets per folded pack (4 = 16 pages, 5 = 20 pages, 8 = 32 pages), or
  /// `nil` to fold the entire document as one single saddle-stitched booklet.
  public let sheetsPerSignature: Int?
  /// Moves logical page 1 onto a dedicated outer cover sheet for cardstock.
  public let separateCoverSheet: Bool
  /// Draws subtle hairline fold and staple marks at the center spine edge.
  public let showFoldMarks: Bool
  /// Rotates every back side 180° for copiers locked to long-edge duplexing.
  public let flipBackSides180: Bool
  /// Which sheet pass to emit (all sheets, cover, interior, fronts, or backs).
  public let sheetPass: BookletSheetPass
  /// Preview rendering mode; ignored by final PDF save and print.
  public let previewMode: BookletPreviewMode

  public init(
    sheetsPerSignature: Int? = nil,
    separateCoverSheet: Bool = false,
    showFoldMarks: Bool = true,
    flipBackSides180: Bool = false,
    sheetPass: BookletSheetPass = .all,
    previewMode: BookletPreviewMode = .sheets
  ) {
    if let requestedSheets = sheetsPerSignature, Self.allowedSheetsPerSignature.contains(requestedSheets) {
      self.sheetsPerSignature = requestedSheets
    } else {
      self.sheetsPerSignature = nil
    }
    self.separateCoverSheet = separateCoverSheet
    self.showFoldMarks = showFoldMarks
    self.flipBackSides180 = flipBackSides180
    self.sheetPass = sheetPass
    self.previewMode = previewMode
  }

  /// Parses an optional `booklet` dictionary from the web bridge payload.
  public static func parse(from rawObject: Any?) -> BookletOptions? {
    guard let dictionary = rawObject as? [String: Any] else { return nil }
    if let enabled = dictionary["enabled"] as? Bool, !enabled {
      return nil
    }
    let sheetsPerSignature = parseSheetsPerSignature(dictionary["sheetsPerSignature"])
    let separateCoverSheet = (dictionary["separateCoverSheet"] as? Bool) ?? false
    let showFoldMarks = (dictionary["showFoldMarks"] as? Bool) ?? true
    let flipBackSides180 = (dictionary["flipBackSides180"] as? Bool) ?? false
    let sheetPass = (dictionary["sheetPass"] as? String).flatMap(BookletSheetPass.init(rawValue:)) ?? .all
    let previewMode = (dictionary["previewMode"] as? String).flatMap(BookletPreviewMode.init(rawValue:)) ?? .sheets
    return BookletOptions(
      sheetsPerSignature: sheetsPerSignature,
      separateCoverSheet: separateCoverSheet,
      showFoldMarks: showFoldMarks,
      flipBackSides180: flipBackSides180,
      sheetPass: sheetPass,
      previewMode: previewMode)
  }

  private static func parseSheetsPerSignature(_ rawValue: Any?) -> Int? {
    guard !(rawValue is Bool), let number = rawValue as? NSNumber else { return nil }
    let doubleValue = number.doubleValue
    guard doubleValue.isFinite, doubleValue.rounded() == doubleValue, let integerValue = Int(exactly: doubleValue) else {
      return nil
    }
    return allowedSheetsPerSignature.contains(integerValue) ? integerValue : nil
  }

  /// Returns a file-name suffix that distinguishes booklet passes saved side by side.
  public var suggestedFileNameSuffix: String {
    switch sheetPass {
    case .all: return " (Booklet)"
    case .cover: return " (Cover)"
    case .interior: return " (Interior)"
    case .fronts: return " (Fronts)"
    case .backs: return " (Backs)"
    }
  }

  /// True when the selected pass is intended for automatic double-sided printing.
  public var usesDuplexPrinting: Bool {
    sheetPass == .all || sheetPass == .interior
  }
}

/// One printed side (front or back) of a Landscape US Letter sheet.
public struct BookletSheetSide: Equatable, Sendable {
  /// 1-based logical page number drawn on the left half, or `nil` for blank.
  public let leftLogicalPage: Int?
  /// 1-based logical page number drawn on the right half, or `nil` for blank.
  public let rightLogicalPage: Int?
  /// True when this side belongs to the dedicated cardstock cover sheet.
  public let isCoverSheet: Bool
  /// True for the back side of a physical sheet (even PDF page in 2-sided mode).
  public let isBackSide: Bool
  /// 1-based signature (pack) number, or `nil` for the cover sheet.
  public let signatureIndex: Int?
  /// Total number of interior signatures (packs) in the booklet.
  public let signatureCount: Int
  /// 1-based physical sheet number within its signature (or 1 for cover).
  public let sheetIndexInSignature: Int
  /// True when this side must be rotated 180° for long-edge duplex copiers.
  public let rotate180: Bool
  /// Human-readable sheet label displayed beneath preview thumbnails.
  public let label: String
}

/// One finished reading-order spread for the `Book view` preview mode.
public struct BookletReadingSpread: Equatable, Sendable {
  public let leftLogicalPage: Int?
  public let rightLogicalPage: Int?
  public let label: String
}

/// Structured booklet metrics returned to the export UI for live sheet counts
/// and folding instructions.
public struct BookletSummary: Encodable, Equatable, Sendable {
  public let logicalPageCount: Int
  public let paddedPageCount: Int
  public let blankPageCount: Int
  public let physicalSheetCount: Int
  public let interiorSheetCount: Int
  public let coverSheetCount: Int
  public let signatureCount: Int
  public let sheetsPerSignature: Int?
  public let hasSeparateCover: Bool
  public let outputPageCount: Int
  public let sheetPass: String
  public let previewMode: String
}

/// Full imposition plan derived purely from a logical page count and options.
public struct BookletImpositionPlan: Equatable, Sendable {
  public let emittedSides: [BookletSheetSide]
  public let readingSpreads: [BookletReadingSpread]
  public let summary: BookletSummary
}

/// Pure, deterministic saddle-stitch and multi-signature imposition planner.
public enum BookletImpositionPlanner {
  public static func plan(logicalPageCount: Int, options: BookletOptions) -> BookletImpositionPlan {
    guard logicalPageCount > 0 else {
      return emptyPlan(options: options)
    }

    let coverSides = options.separateCoverSheet ? buildCoverSheetSides(options: options) : []
    let interiorPages = options.separateCoverSheet
      ? (logicalPageCount > 1 ? Array(2...logicalPageCount) : [])
      : Array(1...logicalPageCount)

    let signatureChunks = splitIntoSignatures(pages: interiorPages, sheetsPerSignature: options.sheetsPerSignature)
    let signatureCount = signatureChunks.count
    var interiorSides: [BookletSheetSide] = []
    var interiorPaddedPages = 0

    for (chunkOffset, chunkPages) in signatureChunks.enumerated() {
      let paddedCount = paddedMultipleOfFour(chunkPages.count)
      interiorPaddedPages += paddedCount
      let sidesForChunk = imposeSignature(
        pages: chunkPages,
        paddedCount: paddedCount,
        signatureNumber: chunkOffset + 1,
        totalSignatures: signatureCount,
        flipBackSides180: options.flipBackSides180)
      interiorSides.append(contentsOf: sidesForChunk)
    }

    let coverPaddedPages = options.separateCoverSheet ? 4 : 0
    let totalPaddedPages = coverPaddedPages + interiorPaddedPages
    let coverSheetCount = options.separateCoverSheet ? 1 : 0
    let interiorSheetCount = interiorSides.count / 2
    let emittedSides = filterSides(coverSides: coverSides, interiorSides: interiorSides, options: options)
    let readingSpreads = buildReadingSpreads(logicalPageCount: logicalPageCount, options: options)
    let summary = BookletSummary(
      logicalPageCount: logicalPageCount,
      paddedPageCount: totalPaddedPages,
      blankPageCount: max(0, totalPaddedPages - logicalPageCount),
      physicalSheetCount: coverSheetCount + interiorSheetCount,
      interiorSheetCount: interiorSheetCount,
      coverSheetCount: coverSheetCount,
      signatureCount: signatureCount,
      sheetsPerSignature: options.sheetsPerSignature,
      hasSeparateCover: options.separateCoverSheet,
      outputPageCount: emittedSides.count,
      sheetPass: options.sheetPass.rawValue,
      previewMode: options.previewMode.rawValue)

    return BookletImpositionPlan(emittedSides: emittedSides, readingSpreads: readingSpreads, summary: summary)
  }

  private static func emptyPlan(options: BookletOptions) -> BookletImpositionPlan {
    let summary = BookletSummary(
      logicalPageCount: 0,
      paddedPageCount: 0,
      blankPageCount: 0,
      physicalSheetCount: 0,
      interiorSheetCount: 0,
      coverSheetCount: 0,
      signatureCount: 0,
      sheetsPerSignature: options.sheetsPerSignature,
      hasSeparateCover: options.separateCoverSheet,
      outputPageCount: 0,
      sheetPass: options.sheetPass.rawValue,
      previewMode: options.previewMode.rawValue)
    return BookletImpositionPlan(emittedSides: [], readingSpreads: [], summary: summary)
  }

  private static func paddedMultipleOfFour(_ count: Int) -> Int {
    guard count > 0 else { return 0 }
    return ((count + 3) / 4) * 4
  }

  private static func splitIntoSignatures(pages: [Int], sheetsPerSignature: Int?) -> [[Int]] {
    guard !pages.isEmpty else { return [] }
    guard let sheetsPerSignature else { return [pages] }
    let pagesPerSignature = sheetsPerSignature * 4
    var chunks: [[Int]] = []
    var startIndex = 0
    while startIndex < pages.count {
      let endIndex = min(startIndex + pagesPerSignature, pages.count)
      chunks.append(Array(pages[startIndex..<endIndex]))
      startIndex = endIndex
    }
    return chunks
  }

  private static func buildCoverSheetSides(options: BookletOptions) -> [BookletSheetSide] {
    let front = BookletSheetSide(
      leftLogicalPage: nil,
      rightLogicalPage: 1,
      isCoverSheet: true,
      isBackSide: false,
      signatureIndex: nil,
      signatureCount: 0,
      sheetIndexInSignature: 1,
      rotate180: false,
      label: "Cardstock Cover · Outside (Blank | Page 1)")
    let back = BookletSheetSide(
      leftLogicalPage: nil,
      rightLogicalPage: nil,
      isCoverSheet: true,
      isBackSide: true,
      signatureIndex: nil,
      signatureCount: 0,
      sheetIndexInSignature: 1,
      rotate180: options.flipBackSides180,
      label: "Cardstock Cover · Inside (Blank)")
    return [front, back]
  }

  private static func imposeSignature(
    pages: [Int],
    paddedCount: Int,
    signatureNumber: Int,
    totalSignatures: Int,
    flipBackSides180: Bool
  ) -> [BookletSheetSide] {
    let sheetCount = paddedCount / 4
    var sides: [BookletSheetSide] = []
    sides.reserveCapacity(sheetCount * 2)

    func logicalPage(atSlot slotIndex: Int) -> Int? {
      slotIndex < pages.count ? pages[slotIndex] : nil
    }

    for sheetOffset in 0..<sheetCount {
      let frontLeft = logicalPage(atSlot: paddedCount - 1 - 2 * sheetOffset)
      let frontRight = logicalPage(atSlot: 2 * sheetOffset)
      let backLeft = logicalPage(atSlot: 2 * sheetOffset + 1)
      let backRight = logicalPage(atSlot: paddedCount - 2 - 2 * sheetOffset)
      let sheetNumber = sheetOffset + 1
      let packPrefix = totalSignatures > 1 ? "Pack \(signatureNumber) of \(totalSignatures) · " : ""

      sides.append(
        BookletSheetSide(
          leftLogicalPage: frontLeft,
          rightLogicalPage: frontRight,
          isCoverSheet: false,
          isBackSide: false,
          signatureIndex: signatureNumber,
          signatureCount: totalSignatures,
          sheetIndexInSignature: sheetNumber,
          rotate180: false,
          label: "\(packPrefix)Sheet \(sheetNumber) Front · \(spreadPagesLabel(frontLeft, frontRight))"))
      sides.append(
        BookletSheetSide(
          leftLogicalPage: backLeft,
          rightLogicalPage: backRight,
          isCoverSheet: false,
          isBackSide: true,
          signatureIndex: signatureNumber,
          signatureCount: totalSignatures,
          sheetIndexInSignature: sheetNumber,
          rotate180: flipBackSides180,
          label: "\(packPrefix)Sheet \(sheetNumber) Back · \(spreadPagesLabel(backLeft, backRight))"))
    }
    return sides
  }

  private static func filterSides(
    coverSides: [BookletSheetSide],
    interiorSides: [BookletSheetSide],
    options: BookletOptions
  ) -> [BookletSheetSide] {
    switch options.sheetPass {
    case .all:
      return coverSides + interiorSides
    case .cover:
      // Single-sided cover pass prints only the outside wrap so thick cardstock
      // does not need to pass through a printer's duplex rollers.
      if let outsideCover = coverSides.first {
        return [outsideCover]
      }
      return interiorSides.first.map { [$0] } ?? []
    case .interior:
      return interiorSides
    case .fronts:
      let targetSides = options.separateCoverSheet ? interiorSides : (coverSides + interiorSides)
      return targetSides.filter { !$0.isBackSide }
    case .backs:
      let targetSides = options.separateCoverSheet ? interiorSides : (coverSides + interiorSides)
      return targetSides.filter { $0.isBackSide }
    }
  }

  private static func buildReadingSpreads(logicalPageCount: Int, options: BookletOptions) -> [BookletReadingSpread] {
    var spreads: [BookletReadingSpread] = [
      BookletReadingSpread(leftLogicalPage: nil, rightLogicalPage: 1, label: "Front Cover · Page 1"),
    ]
    if options.separateCoverSheet {
      // With a separate cover wrap, page 2 begins on the right-hand opening page
      // facing a clean blank inside-front cover.
      if logicalPageCount >= 2 {
        spreads.append(BookletReadingSpread(leftLogicalPage: nil, rightLogicalPage: 2, label: "Opening · Page 2"))
      }
      appendSequentialSpreads(startingAt: 3, through: logicalPageCount, into: &spreads)
    } else {
      appendSequentialSpreads(startingAt: 2, through: logicalPageCount, into: &spreads)
    }
    return spreads
  }

  private static func appendSequentialSpreads(
    startingAt firstPage: Int,
    through lastPage: Int,
    into spreads: inout [BookletReadingSpread]
  ) {
    var pageNumber = firstPage
    while pageNumber <= lastPage {
      let rightPage = pageNumber + 1 <= lastPage ? pageNumber + 1 : nil
      spreads.append(
        BookletReadingSpread(
          leftLogicalPage: pageNumber,
          rightLogicalPage: rightPage,
          label: readingSpreadLabel(left: pageNumber, right: rightPage)))
      pageNumber += 2
    }
  }

  private static func spreadPagesLabel(_ leftPage: Int?, _ rightPage: Int?) -> String {
    let leftText = leftPage.map(String.init) ?? "Blank"
    let rightText = rightPage.map(String.init) ?? "Blank"
    return "Pages \(leftText) | \(rightText)"
  }

  private static func readingSpreadLabel(left: Int, right: Int?) -> String {
    if let right {
      return "Pages \(left) – \(right)"
    }
    return "Page \(left) · Back"
  }
}
