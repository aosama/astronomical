import Foundation

/// Turns the bytes of a PDF, Word, RTF or OpenDocument file the person
/// attached with the paperclip into its plain text.
///
/// The web page receives a picked file as bytes only (WebKit never reveals its
/// path), and a browser cannot read PDF or Word by itself, so the page hands
/// the bytes here and macOS's own readers (`DocumentTextReader`) do the work.
/// The bytes are written to a private temporary folder because PDFKit and
/// `NSAttributedString` read documents from a URL; the folder is removed as
/// soon as the text is out, so nothing the person attached lingers on disk.
public enum DocumentTextExtraction {
  /// Matches the largest text file `read` accepts; larger documents are
  /// almost always scans or media-heavy files whose text is a tiny fraction.
  public static let maximumDocumentBytes = 20 * 1024 * 1024

  public enum Outcome: Equatable, Sendable {
    case text(String)
    case failed(reason: String)

    public var bridgeAnswer: [String: String] {
      switch self {
      case .text(let documentText):
        return ["outcome": "done", "text": documentText]
      case .failed(let reason):
        return ["outcome": "failed", "reason": reason]
      }
    }
  }

  public static func extract(fileName rawFileName: String, documentBytes: Data) -> Outcome {
    let fileName = safeFileName(rawFileName)
    let fileExtension = (fileName as NSString).pathExtension.lowercased()
    guard DocumentTextReader.readExtensions.contains(fileExtension) else {
      return .failed(reason: "“\(fileName)” is not a PDF, Word, RTF or OpenDocument file.")
    }
    guard !documentBytes.isEmpty else {
      return .failed(reason: "“\(fileName)” is empty.")
    }
    guard documentBytes.count <= maximumDocumentBytes else {
      return .failed(reason: "“\(fileName)” is larger than 20 MB.")
    }
    let scratchFolder = FileManager.default.temporaryDirectory
      .appendingPathComponent("thin-talk-attachment-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: scratchFolder) }
    do {
      try FileManager.default.createDirectory(at: scratchFolder, withIntermediateDirectories: true)
      let documentURL = scratchFolder.appendingPathComponent(fileName)
      try documentBytes.write(to: documentURL)
      guard let documentText = DocumentTextReader.text(of: documentURL, useCache: false) else {
        return .failed(reason: "“\(fileName)” has no readable text. A scanned document with no text layer cannot be read.")
      }
      return .text(documentText)
    } catch {
      return .failed(reason: "“\(fileName)” could not be opened: \(error.localizedDescription)")
    }
  }

  /// Keeps only the last path component and drops characters a file name
  /// cannot hold, so a crafted name can never write outside the scratch folder.
  public static func safeFileName(_ rawFileName: String) -> String {
    let lastComponent = (rawFileName as NSString).lastPathComponent
    let cleaned = lastComponent
      .replacingOccurrences(of: "/", with: "_")
      .replacingOccurrences(of: ":", with: "_")
      .trimmingCharacters(in: .whitespacesAndNewlines)
    let withoutLeadingDots = String(cleaned.drop(while: { $0 == "." }))
    return withoutLeadingDots.isEmpty ? "attachment" : String(withoutLeadingDots.prefix(120))
  }
}

/// Routes the page's `extractDocumentText` call. Extraction can take a moment
/// for a long PDF, so it runs off the main thread and settles when done.
extension CanvasCoordinator {
  static let documentTextCallOps: Set<String> = ["extractDocumentText"]

  func handleDocumentTextCall(callID: String, payloadObject: [String: Any]?) {
    let fileName = payloadObject?["fileName"] as? String ?? ""
    let encodedDocument = payloadObject?["base64"] as? String ?? ""
    Task { @MainActor [weak self] in
      guard let self else { return }
      let outcome: DocumentTextExtraction.Outcome
      if let documentBytes = Data(base64Encoded: encodedDocument) {
        outcome = await Task.detached {
          DocumentTextExtraction.extract(fileName: fileName, documentBytes: documentBytes)
        }.value
      } else {
        outcome = .failed(reason: "The attached document could not be decoded.")
      }
      let encodedAnswer = Result { try self.encodedJSONString(outcome.bridgeAnswer) }
        .mapError { SessionBridgeFailure(message: "extractDocumentText could not encode its answer: \($0)") }
      self.settleSessionCall(callID: callID, outcome: encodedAnswer.map { Optional($0) })
    }
  }
}
