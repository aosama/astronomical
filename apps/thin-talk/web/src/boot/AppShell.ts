import { ChatController } from "../chat/ChatController";
import { TranscriptView } from "../transcript/TranscriptView";
import { ComposerView } from "../composer/ComposerView";
import { SidebarView } from "../sidebar/SidebarView";
import { ChatSurfaceState } from "../chat/ChatSurfaceState";
import { HostChannel } from "../bridge/HostChannel";
import type { SidebarResizer } from "../sidebar/SidebarResizer";
import type { DocumentPaneResizer } from "../documents/DocumentPaneResizer";
import { applyStyleTheme } from "../themes/StyleTheme";
import { applyDeskMode } from "../themes/DeskMode";


/**
 * Wires the views to the controller and the page to its host.
 *
 * This class owns no behaviour: sending, stopping, model choice, and session
 * switching all run in the controller; copying and opening a link leave the page
 * because the host owns the pasteboard and the system link opener. It applies
 * the published surface state to every view and exposes the test entry point.
 */
export class AppShell {
  private readonly controller: ChatController;
  private readonly transcript: TranscriptView;
  private readonly composer: ComposerView;
  private readonly sidebar: SidebarView;
  private readonly host: HostChannel;
  private readonly sidebarResizer: SidebarResizer;
  private readonly documentPaneResizer: DocumentPaneResizer | null;

  public constructor(init: {
    controller: ChatController;
    transcript: TranscriptView;
    composer: ComposerView;
    sidebar: SidebarView;
    host: HostChannel;
    sidebarResizer: SidebarResizer;
    documentPaneResizer?: DocumentPaneResizer;
  }) {
    this.controller = init.controller;
    this.transcript = init.transcript;
    this.composer = init.composer;
    this.sidebar = init.sidebar;
    this.host = init.host;
    this.sidebarResizer = init.sidebarResizer;
    this.documentPaneResizer = init.documentPaneResizer ?? null;
  }

  public start(): void {
    this.controller.subscribe((state) => this.render(state));
    window.addEventListener("error", (event) => {
      this.host.postError(`${event.message} (${event.filename}:${event.lineno})`);
    });
    window.addEventListener("unhandledrejection", (event) => {
      this.host.postError(`unhandled rejection: ${String(event.reason)}`);
    });
    window.__thintalk = {
      messageCount: () => this.transcript.messageCount(),
      renderedText: (messageID: string) => this.transcript.renderedText(messageID),
      diagnostics: () => this.transcript.diagnostics(),
    };
  }

  private render(state: ChatSurfaceState): void {
    applyStyleTheme(document.documentElement, state.styleTheme);
    applyDeskMode(document.documentElement, state.deskMode);
    this.transcript.setDeskMode(state.deskMode);
    this.sidebarResizer.applyWidth(state.sidebarWidthPixels);
    this.documentPaneResizer?.applyWidth(state.documentPaneWidthPixels);
    this.transcript.render(state.transcript);
    this.composer.render(state.composer);
    this.sidebar.render({ sessions: state.sessions, activeSessionID: state.activeSessionID });
  }
}
