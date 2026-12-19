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
  /// Base64 length ceiling enforced before decoding so a huge bridge payload
  /// never allocates unbounded `Data` memory on the host process.
  public static let maximumEncodedBase64Characters = ((maximumDocumentBytes + 2) / 3) * 4 + 4_096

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

  public static func extract(fileName rawFileName: String, base64EncodedDocument: String) -> Outcome {
    let fileName = safeFileName(rawFileName)
    guard base64EncodedDocument.utf8.count <= maximumEncodedBase64Characters else {
      return .failed(reason: "“\(fileName)” is larger than 20 MB.")
    }
    guard let documentBytes = Data(base64Encoded: base64EncodedDocument) else {
      return .failed(reason: "The attached document could not be decoded.")
    }
    return extract(fileName: fileName, documentBytes: documentBytes)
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
  /// cannot hold, preserving the file extension while staying well within
  /// APFS's 255-byte filename ceiling even for multi-byte Unicode names.
  public static func safeFileName(_ rawFileName: String) -> String {
    let maximumUTF8Bytes = 120
    let lastComponent = (rawFileName as NSString).lastPathComponent
    let cleaned = lastComponent
      .replacingOccurrences(of: "/", with: "_")
      .replacingOccurrences(of: ":", with: "_")
      .trimmingCharacters(in: .whitespacesAndNewlines)
    let withoutLeadingDots = String(cleaned.drop(while: { $0 == "." }))
    guard !withoutLeadingDots.isEmpty else { return "attachment" }
    guard withoutLeadingDots.utf8.count > maximumUTF8Bytes else { return withoutLeadingDots }
    let fileExtension = (withoutLeadingDots as NSString).pathExtension
    let extensionSuffix = fileExtension.isEmpty ? "" : ".\(fileExtension)"
    guard !extensionSuffix.isEmpty, extensionSuffix.utf8.count < maximumUTF8Bytes else {
      return utf8Prefix(withoutLeadingDots, maxBytes: maximumUTF8Bytes)
    }
    let stem = (withoutLeadingDots as NSString).deletingPathExtension
    let truncatedStem = utf8Prefix(stem, maxBytes: max(1, maximumUTF8Bytes - extensionSuffix.utf8.count))
    return truncatedStem.isEmpty ? "attachment\(extensionSuffix)" : "\(truncatedStem)\(extensionSuffix)"
  }

  private static func utf8Prefix(_ text: String, maxBytes: Int) -> String {
    var collected = ""
    var usedBytes = 0
    for character in text {
      let characterBytes = character.utf8.count
      if usedBytes + characterBytes > maxBytes {
        break
      }
      collected.append(character)
      usedBytes += characterBytes
    }
    return collected
  }
}

/// Routes the page's `extractDocumentText` call. Base64 decoding and document
/// extraction can take a moment for a long PDF, so both run off `@MainActor`.
extension CanvasCoordinator {
  static let documentTextCallOps: Set<String> = ["extractDocumentText"]

  func handleDocumentTextCall(callID: String, payloadObject: [String: Any]?) {
    let fileName = payloadObject?["fileName"] as? String ?? ""
    let encodedDocument = payloadObject?["base64"] as? String ?? ""
    Task { @MainActor [weak self] in
      guard let self else { return }
      let outcome = await Task.detached(priority: .userInitiated) {
        DocumentTextExtraction.extract(fileName: fileName, base64EncodedDocument: encodedDocument)
      }.value
      let encodedAnswer = Result { try self.encodedJSONString(outcome.bridgeAnswer) }
        .mapError { SessionBridgeFailure(message: "extractDocumentText could not encode its answer: \($0)") }
      self.settleSessionCall(callID: callID, outcome: encodedAnswer.map { Optional($0) })
    }
  }
}
