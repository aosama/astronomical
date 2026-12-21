import SwiftUI
import ThinTalkCanvas
import ThinTalkCore

/// Root of the chat window: wires the dumb-host canvas to the channel's
/// identity and state directory. When the bundled shell is missing the window
/// says so instead of showing a silent blank surface, because a blank
/// conversation is indistinguishable from a broken one.
public struct RootView: View {
  private let applicationIdentity: ThinTalkApplicationIdentity
  private let zoomController: CanvasZoomController?
  private let commandController: CanvasCommandController?
  private let titlebarInset: Int?
  private let toolbarTrailingInset: Int?
  private let restartEngine: (@MainActor () -> Void)?
  private let browserController: BrowserPaneController?
  @ObservedObject private var browserModel: BrowserPaneModel

  public init(
    applicationIdentity: ThinTalkApplicationIdentity,
    zoomController: CanvasZoomController? = nil,
    commandController: CanvasCommandController? = nil,
    titlebarInset: Int? = nil,
    toolbarTrailingInset: Int? = nil,
    restartEngine: (@MainActor () -> Void)? = nil,
    browserController: BrowserPaneController? = nil
  ) {
    self.applicationIdentity = applicationIdentity
    self.zoomController = zoomController
    self.commandController = commandController
    self.titlebarInset = titlebarInset
    self.toolbarTrailingInset = toolbarTrailingInset
    self.restartEngine = restartEngine
    self.browserController = browserController
    self.browserModel = browserController?.model ?? BrowserPaneModel()
  }

  public var body: some View {
    if let webDirectory = CanvasWebResources.bundledDirectory() {
      HStack(spacing: 0) {
        CanvasWebView(
          webDirectory: webDirectory,
          applicationIdentity: applicationIdentity,
          zoomController: zoomController,
          commandController: commandController,
          titlebarInset: titlebarInset,
          toolbarTrailingInset: toolbarTrailingInset,
          isBrowserPaneVisible: browserModel.isVisible,
          restartEngine: restartEngine,
          browserController: browserController
        )
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        if let browserController, browserModel.isVisible {
          BrowserPaneView(controller: browserController, model: browserModel, titlebarInset: titlebarInset ?? 0)
        }
      }
      // The page runs under the transparent title bar and pads itself by
      // `titlebarInset`; respecting the safe area as well would push it down
      // twice and leave the window's grey background showing in the strip.
      .ignoresSafeArea()
    } else {
      CanvasUnavailableView()
    }
  }
}

/// Bridges the canvas NSView into SwiftUI. The canvas installs its web view
/// when it lands in a window, so the representable only has to create it once.
private struct CanvasWebView: NSViewRepresentable {
  let webDirectory: URL
  let applicationIdentity: ThinTalkApplicationIdentity
  let zoomController: CanvasZoomController?
  let commandController: CanvasCommandController?
  let titlebarInset: Int?
  let toolbarTrailingInset: Int?
  let isBrowserPaneVisible: Bool
  let restartEngine: (@MainActor () -> Void)?
  let browserController: BrowserPaneController?

  /// The paper the PDF printer will cut pages to, read from the same place
  /// (`ExportPDFPrinter` defaults to it), so the preview and the print agree.
  static func macPrintedPaper() -> CanvasRuntimeConfig.PrintedPaper {
    let paperSize = NSPrintInfo.shared.paperSize
    return CanvasRuntimeConfig.PrintedPaper(widthPoints: Double(paperSize.width), heightPoints: Double(paperSize.height))
  }

  func makeNSView(context: Context) -> ConversationCanvasView {
    let canvas = ConversationCanvasView(
      webDirectory: webDirectory,
      assetRegistry: TranscriptAssetRegistry(),
      sessionFileStore: SessionFileStore(directory: Self.stateDirectory(for: applicationIdentity)),
      runtimeConfig: CanvasRuntimeConfig(
        applicationIdentity: applicationIdentity, titlebarInset: titlebarInset,
        toolbarTrailingInset: toolbarTrailingInset,
        canRestartEngine: restartEngine != nil, printedPaper: Self.macPrintedPaper()),
      restartEngine: restartEngine,
      browserPaneController: browserController
    )
    canvas.zoomController = zoomController
    canvas.commandController = commandController
    canvas.setBrowserPaneVisible(isBrowserPaneVisible)
    return canvas
  }

  func updateNSView(_ nsView: ConversationCanvasView, context: Context) {
    nsView.setBrowserPaneVisible(isBrowserPaneVisible)
  }

  /// The channel's thin-talk state directory, derived from the identity's state
  /// directory name so Stable and Development never share session files.
  private static func stateDirectory(for identity: ThinTalkApplicationIdentity) -> URL {
    FileManager.default.homeDirectoryForCurrentUser
      .appendingPathComponent(identity.stateDirectoryName, isDirectory: true)
      .appendingPathComponent("thin-talk", isDirectory: true)
  }
}

/// Visible failure for a canvas that cannot load its own shell.
struct CanvasUnavailableView: View {
  var body: some View {
    VStack(spacing: 8) {
      Image(systemName: "rectangle.on.rectangle.slash")
        .font(.title2)
        .accessibilityHidden(true)
      Text("The conversation canvas is unavailable.")
        .font(.headline)
      Text("Its bundled rendering assets are missing from this build.")
        .font(.caption)
        .foregroundColor(.secondary)
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity)
  }
}
