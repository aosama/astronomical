import AppKit
import Foundation

/// Routes action envelopes (`copy`, `openExternal`, generated-image save/copy,
/// `restartEngine`) from the chat shell. Separated from `ConversationCanvasView`
/// to keep the coordinator file compact.
extension CanvasCoordinator {
  static let exportAndSnapshotOps: Set<String> = [
    "saveExport", "printExport", "renderExportPreview", "captureCanvasRect",
  ]

  func handleExportOrSnapshotCall(callID: String, op: String, payloadObject: [String: Any]?) {
    switch op {
    case "saveExport":
      handleSaveExportCall(callID: callID, payloadObject: payloadObject)
    case "printExport":
      handlePrintExportCall(callID: callID, payloadObject: payloadObject)
    case "renderExportPreview":
      handleRenderExportPreviewCall(callID: callID, payloadObject: payloadObject)
    case "captureCanvasRect":
      handleCaptureCanvasRectCall(callID: callID, payloadObject: payloadObject)
    default:
      break
    }
  }

  /// Saving an export shows a save panel and, for a PDF, prints the page, so
  /// it runs on the main thread like the menu and settles when it is done.
  func handleSaveExportCall(callID: String, payloadObject: [String: Any]?) {
    guard let payloadObject, let exportRequest = ExportedFileRequest(payload: payloadObject) else {
      settleSessionCall(callID: callID, outcome: .failure(.init(message: "saveExport requires a format and its content")))
      return
    }
    let unaskedFolder = takeFolderForNextExport()
    Task { @MainActor [weak self] in
      guard let self else { return }
      let encodedOutcome: Result<String?, SessionBridgeFailure>
      do {
        let saveOutcome: ExportedFileSaveOutcome
        if let unaskedFolder {
          saveOutcome = try await ExportedFileSaver.save(exportRequest, into: unaskedFolder)
        } else {
          saveOutcome = try await ExportedFileSaver.save(exportRequest, from: self.webViewProvider()?.window)
        }
        encodedOutcome = .success(try self.encodedJSONString(saveOutcome.bridgePayload))
      } catch {
        NSLog("ThinTalk canvas: the export could not be saved: \(error)")
        encodedOutcome = .failure(.init(message: "saveExport failed: \(error)"))
      }
      self.settleSessionCall(callID: callID, outcome: encodedOutcome)
    }
  }

  func handleAction(_ envelope: [String: Any]) {
    guard let action = envelope["action"] as? String else { return }
    switch action {
    case "copy":
      let copiedDetail = (envelope["detail"] as? String) ?? ""
      NSPasteboard.general.clearContents()
      NSPasteboard.general.setString(copiedDetail, forType: .string)
    case "openExternal":
      guard let rawURL = envelope["detail"] as? String,
            let externalURL = CanvasSecurityPolicy.externalURL(fromRawValue: rawURL)
      else {
        NSLog("ThinTalk canvas: refusing to open unapproved external URL")
        return
      }
      NSWorkspace.shared.open(externalURL)
    case "saveGeneratedImage", "copyGeneratedImage":
      guard let imageName = envelope["detail"] as? String,
            let imageURL = generatedImageStore.fileURL(forImageName: imageName)
      else {
        NSLog("ThinTalk canvas: no stored picture to \(action)")
        return
      }
      if action == "saveGeneratedImage" {
        GeneratedImageSharing.saveCopy(of: imageURL, from: webViewProvider()?.window)
      } else {
        GeneratedImageSharing.copyToPasteboard(imageURL)
      }
    case "restartEngine":
      restartEngine?()
    default:
      NSLog("ThinTalk canvas: ignoring unknown action: \(action)")
    }
  }

  func handleCommandAvailability(_ envelope: [String: Any]) {
    guard let availabilityPayload = envelope["availability"] as? [String: Any],
          JSONSerialization.isValidJSONObject(availabilityPayload),
          let encodedPayload = try? JSONSerialization.data(withJSONObject: availabilityPayload),
          let availability = try? JSONDecoder().decode(ConversationCommandAvailability.self, from: encodedPayload)
    else {
      return
    }
    onCommandAvailabilityChanged(availability)
  }

  func handlePrintExportCall(callID: String, payloadObject: [String: Any]?) {
    guard let payloadObject, let exportRequest = ExportedFileRequest(payload: payloadObject), exportRequest.format == .pdf else {
      settleSessionCall(callID: callID, outcome: .failure(.init(message: "printExport requires a PDF payload")))
      return
    }
    Task { @MainActor [weak self] in
      guard let self else { return }
      let encodedOutcome: Result<String?, SessionBridgeFailure>
      do {
        let didPrint = try await ExportedFileSaver.print(exportRequest, from: self.webViewProvider()?.window)
        encodedOutcome = .success(try self.encodedJSONString(["outcome": didPrint ? "printed" : "cancelled"]))
      } catch {
        NSLog("ThinTalk canvas: the export could not be printed: \(error)")
        encodedOutcome = .failure(.init(message: "printExport failed: \(error)"))
      }
      self.settleSessionCall(callID: callID, outcome: encodedOutcome)
    }
  }

  func handleRenderExportPreviewCall(callID: String, payloadObject: [String: Any]?) {
    guard let payloadObject, let exportRequest = ExportedFileRequest(payload: payloadObject), exportRequest.format == .pdf else {
      settleSessionCall(callID: callID, outcome: .failure(.init(message: "renderExportPreview requires a PDF payload")))
      return
    }
    let requestedPage = Self.jsonInteger(payloadObject["page"])
    let singlePageIndex = requestedPage.map { $0 - 1 }
    Task { @MainActor [weak self] in
      guard let self else { return }
      let encodedOutcome: Result<String?, SessionBridgeFailure>
      do {
        let paperSize = exportRequest.paperSizePoints ?? NSPrintInfo.shared.paperSize
        let preview = try await ExportPDFPreviewRenderer.render(
          html: exportRequest.html ?? "", paperSize: paperSize, booklet: exportRequest.booklet, singlePageIndex: singlePageIndex)
        encodedOutcome = .success(try self.encodedJSONString(preview))
      } catch {
        NSLog("ThinTalk canvas: the export preview could not be rendered: \(error)")
        encodedOutcome = .failure(.init(message: "renderExportPreview failed: \(error)"))
      }
      self.settleSessionCall(callID: callID, outcome: encodedOutcome)
    }
  }

  func handleCaptureCanvasRectCall(callID: String, payloadObject: [String: Any]?) {
    guard let payloadObject,
          let originX = Self.jsonDouble(payloadObject["x"]),
          let originY = Self.jsonDouble(payloadObject["y"]),
          let rectWidth = Self.jsonDouble(payloadObject["width"]),
          let rectHeight = Self.jsonDouble(payloadObject["height"]),
          let webView = webViewProvider()
    else {
      settleSessionCall(callID: callID, outcome: .failure(.init(message: "captureCanvasRect requires x, y, width, height")))
      return
    }
    let maxWidth = Self.jsonDouble(payloadObject["maxWidthPixels"]) ?? Double(CanvasSnapshotCapturer.defaultMaxWidthPixels)
    let captureRect = CGRect(x: originX, y: originY, width: rectWidth, height: rectHeight)
    Task { @MainActor [weak self] in
      guard let self else { return }
      let encodedOutcome: Result<String?, SessionBridgeFailure>
      do {
        let snapshot = try await CanvasSnapshotCapturer.capture(
          webView: webView, rect: captureRect, maxWidthPixels: CGFloat(maxWidth))
        encodedOutcome = .success(try self.encodedJSONString(snapshot))
      } catch {
        NSLog("ThinTalk canvas: snapshot capture failed: \(error)")
        encodedOutcome = .failure(.init(message: "captureCanvasRect failed: \(error)"))
      }
      self.settleSessionCall(callID: callID, outcome: encodedOutcome)
    }
  }

  private static func jsonDouble(_ rawValue: Any?) -> Double? {
    // Reject booleans because Foundation bridges JSON true/false to NSNumber.
    guard !(rawValue is Bool), let number = rawValue as? NSNumber else { return nil }
    let value = number.doubleValue
    return value.isFinite ? value : nil
  }

  private static func jsonInteger(_ rawValue: Any?) -> Int? {
    guard let value = jsonDouble(rawValue), value.rounded() == value else { return nil }
    return Int(exactly: value)
  }
}
