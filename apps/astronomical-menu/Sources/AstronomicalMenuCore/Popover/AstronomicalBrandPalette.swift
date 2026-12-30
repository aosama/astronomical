import AppKit
import SwiftUI

/// The one colour that belongs to Astronomical: the violet of the app icon.
///
/// The panel's primary buttons, live-work capsules and progress fills use it
/// so the menu bar panel, Observatory and the chat window share one accent; a
/// system tint here made the panel read as a different product. The values are the same pair as
/// `--accent` in Observatory's console.css and the chat window's tokens.css.
enum AstronomicalBrandPalette {
  /// The icon's exact violet; white text on it holds 6.7:1.
  static let lightAppearanceAccent = NSColor(
    srgbRed: 106 / 255, green: 63 / 255, blue: 196 / 255, alpha: 1)
  /// The icon violet is too dark to read as a fill on a dark panel (2.7:1
  /// against graphite), so dark appearances use a lifted violet.
  static let darkAppearanceAccent = NSColor(
    srgbRed: 166 / 255, green: 140 / 255, blue: 255 / 255, alpha: 1)

  /// Resolves per appearance when drawn, so the panel follows the Mac between
  /// light and dark without the views reading the colour scheme themselves.
  static let accentColor = Color(
    nsColor: NSColor(name: nil, dynamicProvider: resolveAccent(for:)))

  /// Emerald silicon accent matching Observatory's `--ok` token (`#166A3F` light,
  /// `#5FD39A` dark), holding >= 4.5:1 contrast in both appearances.
  static let lightAppearanceNeuralEngine = NSColor(
    srgbRed: 22 / 255, green: 106 / 255, blue: 63 / 255, alpha: 1)
  static let darkAppearanceNeuralEngine = NSColor(
    srgbRed: 95 / 255, green: 211 / 255, blue: 154 / 255, alpha: 1)
  static let neuralEngineColor = Color(
    nsColor: NSColor(name: nil, dynamicProvider: resolveNeuralEngine(for:)))

  /// High-contrast foreground rendered over solid `neuralEngineColor` fills
  /// (white on deep forest emerald in Light, near-black on mint in Dark).
  static let lightAppearanceNeuralEngineInk = NSColor.white
  static let darkAppearanceNeuralEngineInk = NSColor(
    srgbRed: 10 / 255, green: 26 / 255, blue: 18 / 255, alpha: 1)
  static let neuralEngineOnFillColor = Color(
    nsColor: NSColor(name: nil, dynamicProvider: resolveNeuralEngineInk(for:)))

  /// Data-blue storage accent matching Observatory's `--data` token (`#185FA8` light,
  /// `#6CB8F5` dark) for NVMe SSD residency and `astro_ssd_prompt_cache` indicators.
  static let lightAppearanceStorage = NSColor(
    srgbRed: 24 / 255, green: 95 / 255, blue: 168 / 255, alpha: 1)
  static let darkAppearanceStorage = NSColor(
    srgbRed: 108 / 255, green: 184 / 255, blue: 245 / 255, alpha: 1)
  static let storageColor = Color(
    nsColor: NSColor(name: nil, dynamicProvider: resolveStorage(for:)))

  static func resolveAccent(for appearance: NSAppearance) -> NSColor {
    let isDarkAppearance =
      appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
    return isDarkAppearance ? darkAppearanceAccent : lightAppearanceAccent
  }

  static func resolveNeuralEngine(for appearance: NSAppearance) -> NSColor {
    let isDarkAppearance =
      appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
    return isDarkAppearance ? darkAppearanceNeuralEngine : lightAppearanceNeuralEngine
  }

  static func resolveNeuralEngineInk(for appearance: NSAppearance) -> NSColor {
    let isDarkAppearance =
      appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
    return isDarkAppearance ? darkAppearanceNeuralEngineInk : lightAppearanceNeuralEngineInk
  }

  static func resolveStorage(for appearance: NSAppearance) -> NSColor {
    let isDarkAppearance =
      appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
    return isDarkAppearance ? darkAppearanceStorage : lightAppearanceStorage
  }
}
