import AppKit
import ApplicationServices
import PDFKit
import WebKit

/// Prints an exported page to a PDF file, page by page.
///
/// WebKit's own `createPDF` draws the whole page as one tall sheet, which is
/// no use to hand in or print, so the page goes through a print operation
/// instead, saved to the file rather than sent to a printer. The paper is the
/// Mac's default (Letter or A4 by region) with one-inch margins; the page's
/// own stylesheet keeps headings with what follows them and tables, code and
/// pictures whole.
@MainActor
public final class ExportPDFPrinter: NSObject, WKNavigationDelegate {
  public static let pageMarginPoints: CGFloat = 72

  /// The sheet the PDF is cut into: the Mac's default unless a caller names
  /// one, which is how A4 is printed on a Mac set to Letter and the reverse.
  private let paperSize: NSSize
  private let marginPoints: CGFloat
  private let webView: WKWebView
  /// A print operation runs as a sheet on a window; this one is never shown.
  private let offscreenWindow: NSWindow
  private var pageLoaded: CheckedContinuation<Void, Error>?
  private var printFinished: CheckedContinuation<Bool, Never>?

  public init(paperSize: NSSize = NSPrintInfo.shared.paperSize, marginPoints: CGFloat = ExportPDFPrinter.pageMarginPoints) {
    self.paperSize = paperSize
    self.marginPoints = marginPoints
    let configuration = WKWebViewConfiguration()
    // The page is saved data, not the app: it keeps nothing and runs nothing.
    configuration.websiteDataStore = .nonPersistent()
    configuration.defaultWebpagePreferences.allowsContentJavaScript = false
    let pageFrame = NSRect(origin: .zero, size: paperSize)
    webView = WKWebView(frame: pageFrame, configuration: configuration)
    // A panel that does not activate its app: the print job runs as a sheet
    // on this window, and on an ordinary window that sheet brought the whole
    // app to the front, taking the keyboard from whatever the person had
    // moved on to while a long export was still printing.
    offscreenWindow = NSPanel(
      contentRect: NSRect(x: -20_000, y: -20_000, width: paperSize.width, height: paperSize.height),
      styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
    super.init()
    offscreenWindow.isReleasedWhenClosed = false
    offscreenWindow.contentView = webView
    webView.navigationDelegate = self
  }

  public enum PrintError: Error, Equatable {
    case pageDidNotLoad
    case printingFailed
  }

  /// Prints `html` to a PDF at `destinationURL`, replacing a file there.
  public func printPDF(html: String, to destinationURL: URL) async throws {
    // The window goes however the job ends, a page that never loaded included.
    defer { offscreenWindow.close() }
    try await loadHTML(html)
    let printOperation = webView.printOperation(
      with: Self.printInfo(savingTo: destinationURL, paperSize: paperSize, marginPoints: marginPoints))
    printOperation.showsPrintPanel = false
    printOperation.showsProgressPanel = false
    let didPrint = await run(printOperation, on: offscreenWindow)
    guard didPrint else { throw PrintError.printingFailed }
  }

  /// Paginates `html` at Half Letter and imposes it into a vector Landscape US
  /// Letter booklet PDF at `destinationURL`.
  public static func printBookletPDF(html: String, booklet: BookletOptions, to destinationURL: URL) async throws {
    let logicalURL = FileManager.default.temporaryDirectory
      .appendingPathComponent("thintalk-booklet-logical-\(UUID().uuidString).pdf")
    defer { try? FileManager.default.removeItem(at: logicalURL) }
    try await ExportPDFPrinter(
      paperSize: BookletOptions.halfLetterLogicalPageSize,
      marginPoints: BookletOptions.logicalPageMarginPoints
    ).printPDF(html: html, to: logicalURL)
    guard let logicalDocument = PDFDocument(url: logicalURL) else {
      throw PrintError.printingFailed
    }
    try BookletPDFImposer.writeImposedPDF(from: logicalDocument, options: booklet, to: destinationURL)
  }

  /// Presents macOS's native Print sheet (including live multi-page preview,
  /// printer selection, scaling, and the PDF menu) attached to `window`.
  /// Returns true when the person completes the print job, or false if cancelled.
  public func showPrintPanel(html: String, jobTitle: String, from window: NSWindow) async throws -> Bool {
    defer { offscreenWindow.close() }
    // Ensure the hidden host panel has an active backing store so WebKit
    // renders the live thumbnail preview inside macOS's Print sheet.
    offscreenWindow.alphaValue = 0
    offscreenWindow.orderBack(nil)
    try await loadHTML(html)
    let printOperation = webView.printOperation(
      with: Self.printInfo(forInteractivePrintWith: paperSize, marginPoints: marginPoints))
    printOperation.jobTitle = jobTitle
    printOperation.showsPrintPanel = true
    printOperation.showsProgressPanel = true
    printOperation.printPanel.options.formUnion([.showsCopies, .showsPageRange, .showsPaperSize, .showsOrientation, .showsScaling, .showsPreview])
    return await run(printOperation, on: window)
  }

  /// Imposes `html` into a Landscape US Letter booklet PDF and opens macOS's
  /// native Print sheet pre-configured for Landscape Letter + Short-Edge duplex
  /// (or single-sided for Cover / Fronts / Backs passes).
  public static func showBookletPrintPanel(
    html: String,
    jobTitle: String,
    booklet: BookletOptions,
    from window: NSWindow
  ) async throws -> Bool {
    let imposedURL = FileManager.default.temporaryDirectory
      .appendingPathComponent("thintalk-booklet-print-\(UUID().uuidString).pdf")
    defer { try? FileManager.default.removeItem(at: imposedURL) }
    try await printBookletPDF(html: html, booklet: booklet, to: imposedURL)
    guard let imposedDocument = PDFDocument(url: imposedURL) else {
      throw PrintError.printingFailed
    }
    let printInfo = Self.printInfo(forBookletPrint: booklet)
    guard let printOperation = imposedDocument.printOperation(for: printInfo, scalingMode: .pageScaleNone, autoRotate: false) else {
      throw PrintError.printingFailed
    }
    printOperation.jobTitle = "\(jobTitle)\(booklet.suggestedFileNameSuffix)"
    printOperation.showsPrintPanel = true
    printOperation.showsProgressPanel = true
    printOperation.printPanel.options.formUnion([.showsCopies, .showsPageRange, .showsPaperSize, .showsOrientation, .showsScaling, .showsPreview])
    return await runModalPDFPrintOperation(printOperation, on: window)
  }

  private static func runModalPDFPrintOperation(_ printOperation: NSPrintOperation, on hostWindow: NSWindow) async -> Bool {
    let coordinator = PDFPrintOperationDelegate()
    return await withCheckedContinuation { (continuation: CheckedContinuation<Bool, Never>) in
      coordinator.onComplete = { didPrint in
        continuation.resume(returning: didPrint)
      }
      printOperation.runModal(
        for: hostWindow, delegate: coordinator,
        didRun: #selector(PDFPrintOperationDelegate.printOperationDidRun(_:success:contextInfo:)),
        contextInfo: nil)
    }
  }

  private func loadHTML(_ html: String) async throws {
    try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
      pageLoaded = continuation
      webView.loadHTMLString(html, baseURL: nil)
    }
  }

  private func run(_ printOperation: NSPrintOperation, on hostWindow: NSWindow) async -> Bool {
    // WebKit's print view starts with no size of its own; without one the
    // operation lays out nothing.
    printOperation.view?.frame = webView.bounds
    return await withCheckedContinuation { (continuation: CheckedContinuation<Bool, Never>) in
      printFinished = continuation
      printOperation.runModal(
        for: hostWindow, delegate: self,
        didRun: #selector(printOperationDidRun(_:success:contextInfo:)), contextInfo: nil)
    }
  }

  /// WebKit lays the page out this many CSS pixels wide for each point of
  /// text column, then draws it shrunk back to fit.
  static let layoutPixelsPerColumnPoint: CGFloat = 1.25
  /// Room for the print system's own rounding of the sheet: it re-derives a
  /// paper size it is given and can hand back a hair under 612 points for
  /// Letter.
  static let columnSlackPoints: CGFloat = 0.05

  /// The side margin, close to one inch, that makes the text column a whole
  /// number of layout pixels wide.
  ///
  /// WebKit rounds its layout width down to a whole pixel and scales the
  /// drawing by column over layout width. A column that falls just short of
  /// a whole pixel count loses that pixel, and every size on the page grows
  /// to match: Letter's 468-point column, re-derived a hair narrow, was laid
  /// out 584 pixels wide for 585 and printed a 22-point title at 22.04. The
  /// column is widened to the next whole pixel count plus a little slack, at
  /// most four fifths of a point in all, so the scale is 0.8 to four decimal
  /// places on any paper.
  static func trueSizeSideMargin(paperWidthPoints: CGFloat, marginPoints: CGFloat = pageMarginPoints) -> CGFloat {
    let nominalColumnPoints = paperWidthPoints - 2 * marginPoints
    guard nominalColumnPoints > 0 else { return marginPoints }
    let layoutPixels = (nominalColumnPoints * layoutPixelsPerColumnPoint - 0.001).rounded(.up)
    let columnPoints = layoutPixels / layoutPixelsPerColumnPoint + columnSlackPoints
    return (paperWidthPoints - columnPoints) / 2
  }

  static func printInfo(savingTo destinationURL: URL, paperSize: NSSize, marginPoints: CGFloat = pageMarginPoints) -> NSPrintInfo {
    let printInfo = basePrintInfo(paperSize: paperSize, marginPoints: marginPoints)
    printInfo.jobDisposition = .save
    printInfo.dictionary()[NSPrintInfo.AttributeKey.jobSavingURL] = destinationURL
    return printInfo
  }

  static func printInfo(forInteractivePrintWith paperSize: NSSize, marginPoints: CGFloat = pageMarginPoints) -> NSPrintInfo {
    let printInfo = basePrintInfo(paperSize: paperSize, marginPoints: marginPoints)
    printInfo.jobDisposition = .spool
    return printInfo
  }

  /// Pre-configures macOS's Print sheet for Landscape US Letter sheets with
  /// Short-Edge duplex (or Long-Edge when backs are rotated 180°, or single-sided
  /// for Cover / Fronts / Backs passes).
  static func printInfo(forBookletPrint booklet: BookletOptions) -> NSPrintInfo {
    let printInfo = (NSPrintInfo.shared.copy() as? NSPrintInfo) ?? NSPrintInfo()
    printInfo.jobDisposition = .spool
    printInfo.orientation = .landscape
    printInfo.paperSize = BookletOptions.letterLandscapeSheetSize
    printInfo.topMargin = 0
    printInfo.bottomMargin = 0
    printInfo.leftMargin = 0
    printInfo.rightMargin = 0
    printInfo.horizontalPagination = .fit
    printInfo.verticalPagination = .fit
    printInfo.isHorizontallyCentered = true
    printInfo.isVerticallyCentered = true

    let duplexMode: PMDuplexMode
    if booklet.usesDuplexPrinting {
      duplexMode = booklet.flipBackSides180 ? PMDuplexMode(kPMDuplexNoTumble) : PMDuplexMode(kPMDuplexTumble)
    } else {
      duplexMode = PMDuplexMode(kPMDuplexNone)
    }
    let pmSettings = OpaquePointer(printInfo.pmPrintSettings())
    PMSetDuplex(pmSettings, duplexMode)
    printInfo.updateFromPMPrintSettings()
    return printInfo
  }

  static func duplexMode(of printInfo: NSPrintInfo) -> PMDuplexMode {
    var mode = PMDuplexMode(kPMDuplexNone)
    let pmSettings = OpaquePointer(printInfo.pmPrintSettings())
    PMGetDuplex(pmSettings, &mode)
    return mode
  }

  private static func basePrintInfo(paperSize: NSSize, marginPoints: CGFloat) -> NSPrintInfo {
    let printInfo = (NSPrintInfo.shared.copy() as? NSPrintInfo) ?? NSPrintInfo()
    printInfo.paperSize = paperSize
    printInfo.topMargin = marginPoints
    printInfo.bottomMargin = marginPoints
    // Read back from the job: the print system snaps a size it is given to
    // the nearest paper it knows (595 by 842 becomes A4's 595.28 by 841.89).
    let sideMarginPoints = trueSizeSideMargin(paperWidthPoints: printInfo.paperSize.width, marginPoints: marginPoints)
    printInfo.leftMargin = sideMarginPoints
    printInfo.rightMargin = sideMarginPoints
    printInfo.horizontalPagination = .fit
    printInfo.verticalPagination = .automatic
    printInfo.isHorizontallyCentered = false
    printInfo.isVerticallyCentered = false
    return printInfo
  }

  /// AppKit finishes a web view's print job on a thread of its own and calls
  /// back there, so the result is carried to the main thread before it
  /// touches this printer's state.
  @objc nonisolated private func printOperationDidRun(
    _ printOperation: NSPrintOperation, success: Bool, contextInfo: UnsafeMutableRawPointer?
  ) {
    DispatchQueue.main.async {
      MainActor.assumeIsolated {
        self.finishPrinting(success: success)
      }
    }
  }

  private func finishPrinting(success: Bool) {
    printFinished?.resume(returning: success)
    printFinished = nil
  }

  public func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
    pageLoaded?.resume()
    pageLoaded = nil
  }

  public func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
    pageLoaded?.resume(throwing: PrintError.pageDidNotLoad)
    pageLoaded = nil
  }

  public func webView(
    _ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error
  ) {
    pageLoaded?.resume(throwing: PrintError.pageDidNotLoad)
    pageLoaded = nil
  }
}

/// Bridges `NSPrintOperation.runModal`'s ObjC completion selector to async/await
/// for direct `PDFDocument` booklet print operations.
@MainActor
private final class PDFPrintOperationDelegate: NSObject {
  var onComplete: ((Bool) -> Void)?

  @objc nonisolated func printOperationDidRun(
    _ printOperation: NSPrintOperation, success: Bool, contextInfo: UnsafeMutableRawPointer?
  ) {
    DispatchQueue.main.async {
      MainActor.assumeIsolated {
        self.onComplete?(success)
        self.onComplete = nil
      }
    }
  }
}
