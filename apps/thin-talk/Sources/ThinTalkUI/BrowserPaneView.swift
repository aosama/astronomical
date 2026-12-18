import AppKit
import SwiftUI
import ThinTalkCanvas
import WebKit

/// Native macOS side pane hosting the isolated embedded browser `WKWebView` with
/// navigation chrome, editable address bar, Stop-agent control, and a draggable
/// left-edge divider.
struct BrowserPaneView: View {
  let controller: BrowserPaneController
  @ObservedObject var model: BrowserPaneModel
  let titlebarInset: Int
  @State private var draftAddress = ""
  @State private var dragStartWidth: CGFloat?

  var body: some View {
    HStack(spacing: 0) {
      resizeDivider
      VStack(spacing: 0) {
        headerBar
        Divider()
        if let errorBanner = model.errorBanner {
          errorStrip(errorBanner)
        }
        contentArea
      }
      .padding(.top, CGFloat(max(0, titlebarInset)))
      .background(Color(nsColor: .windowBackgroundColor))
    }
    .frame(width: model.paneWidth)
    .onChange(of: model.currentURLString) { _, updatedURL in
      draftAddress = updatedURL
    }
    .onAppear {
      draftAddress = model.currentURLString
    }
  }

  private var resizeDivider: some View {
    Rectangle()
      .fill(Color(nsColor: .separatorColor))
      .frame(width: 1)
      .padding(.horizontal, 2)
      .contentShape(Rectangle())
      .onHover { isHovering in
        if isHovering { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() }
      }
      .gesture(
        DragGesture(coordinateSpace: .global)
          .onChanged { value in
            let startingWidth = dragStartWidth ?? model.paneWidth
            dragStartWidth = startingWidth
            model.paneWidth = BrowserPaneModel.clampedPaneWidth(startingWidth - value.translation.width)
          }
          .onEnded { _ in
            dragStartWidth = nil
          }
      )
      .onTapGesture(count: 2) {
        model.paneWidth = BrowserPaneModel.defaultPaneWidth
      }
      .accessibilityLabel("Resize the browser pane")
  }

  private var headerBar: some View {
    HStack(spacing: 6) {
      Button(action: controller.goBack) {
        Image(systemName: "chevron.left")
      }
      .buttonStyle(.borderless)
      .disabled(!model.canGoBack)
      .help("Back")
      .accessibilityLabel("Back")

      Button(action: controller.goForward) {
        Image(systemName: "chevron.right")
      }
      .buttonStyle(.borderless)
      .disabled(!model.canGoForward)
      .help("Forward")
      .accessibilityLabel("Forward")

      Button(action: controller.reloadOrStop) {
        Image(systemName: model.isLoading ? "xmark" : "arrow.clockwise")
      }
      .buttonStyle(.borderless)
      .disabled(!model.hasVisitedPage && !model.isLoading)
      .help(model.isLoading ? "Stop loading" : "Reload")
      .accessibilityLabel(model.isLoading ? "Stop loading" : "Reload")

      addressField

      if model.isAgentRunning {
        Button("Stop") {
          controller.onStopAgent?()
        }
        .buttonStyle(.borderedProminent)
        .tint(.red)
        .controlSize(.small)
        .help("Stop assistant browsing")
      }

      Button(action: controller.openInDefaultBrowser) {
        Image(systemName: "safari")
      }
      .buttonStyle(.borderless)
      .disabled(controller.currentURL() == nil)
      .help("Open in default browser")
      .accessibilityLabel("Open in default browser")

      Button(action: controller.closeAndClear) {
        Image(systemName: "xmark")
      }
      .buttonStyle(.borderless)
      .help("Close and clear browser session")
      .accessibilityLabel("Close browser pane")
    }
    .padding(.horizontal, 10)
    .padding(.vertical, 8)
  }

  private var addressField: some View {
    HStack(spacing: 5) {
      if model.isSecureHTTPS {
        Image(systemName: "lock.fill")
          .font(.caption2)
          .foregroundStyle(.secondary)
          .accessibilityHidden(true)
      }
      TextField("Enter a web address", text: $draftAddress)
        .textFieldStyle(.plain)
        .font(.system(size: 12))
        .onSubmit {
          controller.navigateFromUserBar(rawInput: draftAddress)
        }
        .accessibilityLabel("Web address")
    }
    .padding(.horizontal, 8)
    .padding(.vertical, 5)
    .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 6))
    .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color(nsColor: .separatorColor), lineWidth: 1))
  }

  private func errorStrip(_ message: String) -> some View {
    HStack(spacing: 8) {
      Image(systemName: "exclamationmark.triangle.fill")
        .foregroundStyle(.orange)
      Text(message)
        .font(.caption)
        .lineLimit(3)
      Spacer()
      Button("Dismiss") {
        model.errorBanner = nil
      }
      .buttonStyle(.borderless)
      .font(.caption)
    }
    .padding(.horizontal, 10)
    .padding(.vertical, 6)
    .background(Color.orange.opacity(0.12))
  }

  @ViewBuilder
  private var contentArea: some View {
    if model.hasVisitedPage || model.isLoading {
      EmbeddedBrowserWebView(webView: controller.webView)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    } else {
      VStack(spacing: 8) {
        Image(systemName: "globe")
          .font(.title)
          .foregroundStyle(.secondary)
          .accessibilityHidden(true)
        Text("Side Browser")
          .font(.headline)
        Text("Enter an address above or ask Astro to open a public page. Cookies and site data are cleared when you close this pane.")
          .font(.caption)
          .foregroundStyle(.secondary)
          .multilineTextAlignment(.center)
          .frame(maxWidth: 280)
      }
      .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
  }
}

private struct EmbeddedBrowserWebView: NSViewRepresentable {
  let webView: WKWebView

  func makeNSView(context: Context) -> WKWebView {
    webView
  }

  func updateNSView(_ nsView: WKWebView, context: Context) {}
}
