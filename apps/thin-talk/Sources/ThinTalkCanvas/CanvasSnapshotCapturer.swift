import AppKit
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import WebKit

/// A JPEG snapshot of a visible region of the chat/canvas web view, returned
/// to the agent so it can inspect rendered layout, images, and HTML/SVG output.
public struct CanvasSnapshot: Encodable, Equatable, Sendable {
  public let base64: String
  public let mimeType: String
  public let width: Int
  public let height: Int
}

public enum CanvasSnapshotCapturer {
  public static let defaultMaxWidthPixels: CGFloat = 1100
  private static let jpegCompressionQuality: CGFloat = 0.85

  public enum CaptureError: Error, Equatable {
    case emptyRegion
    case encodingFailed
  }

  /// Clamps a DOM-coordinate rectangle (top-left origin, in points) to the web
  /// view's bounds so out-of-bounds or zero-size requests are rejected cleanly.
  public static func clampedRect(_ requested: CGRect, within bounds: CGRect) -> CGRect? {
    guard requested.width.isFinite, requested.height.isFinite,
          requested.origin.x.isFinite, requested.origin.y.isFinite,
          requested.width > 0, requested.height > 0,
          bounds.width > 0, bounds.height > 0
    else { return nil }
    let intersection = requested.intersection(CGRect(origin: .zero, size: bounds.size))
    guard !intersection.isNull, !intersection.isEmpty, intersection.width >= 2, intersection.height >= 2 else {
      return nil
    }
    return intersection
  }

  @MainActor
  public static func capture(
    webView: WKWebView,
    rect: CGRect,
    maxWidthPixels: CGFloat = defaultMaxWidthPixels
  ) async throws -> CanvasSnapshot {
    guard let captureRect = clampedRect(rect, within: webView.bounds) else {
      throw CaptureError.emptyRegion
    }
    let configuration = WKSnapshotConfiguration()
    configuration.rect = captureRect
    let backingScale = max(1, webView.window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2)
    let clampedMaxPixels = maxWidthPixels.isFinite ? max(200, maxWidthPixels) : defaultMaxWidthPixels
    // WKSnapshotConfiguration.snapshotWidth is measured in points, not backing pixels.
    let targetWidthPoints = min(clampedMaxPixels / backingScale, max(1, captureRect.width))
    configuration.snapshotWidth = NSNumber(value: Double(targetWidthPoints.rounded()))
    configuration.afterScreenUpdates = true
    let snapshotImage = try await webView.takeSnapshot(configuration: configuration)
    guard let cgImage = snapshotImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
      throw CaptureError.encodingFailed
    }
    let outputData = NSMutableData()
    guard let destination = CGImageDestinationCreateWithData(outputData, UTType.jpeg.identifier as CFString, 1, nil) else {
      throw CaptureError.encodingFailed
    }
    let options = [kCGImageDestinationLossyCompressionQuality: jpegCompressionQuality] as CFDictionary
    CGImageDestinationAddImage(destination, cgImage, options)
    guard CGImageDestinationFinalize(destination) else {
      throw CaptureError.encodingFailed
    }
    return CanvasSnapshot(
      base64: (outputData as Data).base64EncodedString(),
      mimeType: "image/jpeg",
      width: cgImage.width,
      height: cgImage.height)
  }
}
