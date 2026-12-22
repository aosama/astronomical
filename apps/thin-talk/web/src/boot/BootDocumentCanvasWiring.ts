import { BriefNotice } from "../ui/BriefNotice";
import type { ChatController } from "../chat/ChatController";
import type { DiagramPipeline } from "../transcript/DiagramPipeline";
import type { CanvasDocument } from "../documents/CanvasDocument";
import { DocumentPaneResizer } from "../documents/DocumentPaneResizer";
import { DocumentPaneView } from "../documents/DocumentPaneView";
import { speakableDocumentText } from "../documents/DocumentSpeakButton";
import type { DocumentStore } from "../documents/DocumentStore";
import type { ExportableCanvasDocument } from "../export/ExportEnvironment";
import { ExportFormat } from "../export/ExportFormat";
import type { PaperSize } from "../export/PaperSize";
import { ExportLauncher } from "../export/ExportLauncher";
import type { HostChannel } from "../bridge/HostChannel";
import { MessagePicker } from "../transcript/MessagePicker";
import type { Renderer } from "../transcript/Renderer";
import type { SessionBridge } from "../bridge/SessionBridge";
import { documentSpeakMessageID } from "../speech/SpeechController";
import type { SpeechController } from "../speech/SpeechController";
import type { SpeechState } from "../speech/SpeechState";
import type { TranscriptView } from "../transcript/TranscriptView";

export function requirePageElement<T extends Element>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (!element) {
    throw new Error(`the page is missing its "${selector}" element`);
  }
  return element;
}

function exportArtifactDocument(
  activeDocument: CanvasDocument,
  title: string,
  bridge: SessionBridge,
  exportLauncher: ExportLauncher,
): void {
  const safeTitle = title.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const html =
    activeDocument.kind === "svg"
      ? `<!DOCTYPE html><html><head><meta charset="utf-8"><title>${safeTitle}</title></head><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;">${activeDocument.content}</body></html>`
      : activeDocument.content;
  void bridge
    .saveExport({ format: ExportFormat.WEB_PAGE, suggestedName: title, html, base64: null })
    .then((saveOutcome) => {
      if (saveOutcome.outcome === "saved") {
        exportLauncher.announceSaved(saveOutcome.fileName);
      }
    })
    .catch(() => undefined);
}

/** Wires the right-hand document canvas pane, its resizer, and the composer reopen pill. */
export function wireDocumentCanvas(
  documentStore: DocumentStore,
  renderer: Renderer,
  host: HostChannel,
  bridge: SessionBridge,
  exportLauncher: ExportLauncher,
  controller: ChatController,
  speech: SpeechController,
): {
  resizer: DocumentPaneResizer;
  activeExportableDocument: () => ExportableCanvasDocument | null;
  exportableBodyFor: (targetDocument: CanvasDocument) => HTMLElement;
  showSpeechState: (speechState: SpeechState, isGenerating: boolean) => void;
} {
  const canvasPaneElement = requirePageElement<HTMLElement>("#canvas-pane");
  const documentPaneView = new DocumentPaneView({
    container: canvasPaneElement,
    renderer,
    callbacks: {
      onSelectDocument: (documentID) => documentStore.openDocument(documentID),
      onCreateNew: (kind) => documentStore.createDocument("Untitled document", "", "user", kind, null, "edit"),
      onChangeKind: (documentID, kind) => documentStore.updateDocument({ documentID, kind, editedBy: "user" }),
      onDelete: (documentID) => {
        if (speech.state.messageID === documentSpeakMessageID(documentID)) {
          speech.stop();
        }
        documentStore.deleteDocument(documentID);
      },
      onRestoreRevision: (documentID, version) => documentStore.restoreRevision(documentID, version),
      onSetMode: (mode) => documentStore.setMode(mode),
      onEditContent: (documentID, content) => documentStore.editDocumentByUser(documentID, content),
      onFlushEdits: () => documentStore.flushEdits(),
      onRename: (documentID, title) => documentStore.renameDocument(documentID, title),
      onCopyMarkdown: (markdown) => host.postAction("copy", "", markdown),
      onSpeak: (activeDocument) => {
        const readableText = speakableDocumentText(activeDocument);
        if (readableText.length > 0) {
          speech.speakDocument(activeDocument.id, readableText);
        }
      },
      onStopSpeak: () => speech.stop(),
      onRenderArtifact: (content, kind) => bridge.renderArtifact(content, kind),
      onExport: (title, renderedBody, activeDocument) => {
        if (activeDocument != null && (activeDocument.kind === "html" || activeDocument.kind === "svg")) {
          exportArtifactDocument(activeDocument, title, bridge, exportLauncher);
          return;
        }
        const kindLabel = activeDocument?.kind === "code" ? "Code" : "Markdown";
        void exportLauncher.openDocument(title, renderedBody, kindLabel);
      },
      onOpenExternal: (address) => host.postAction("openExternal", "", address),
      onClose: () => {
        if (speech.state.messageID?.startsWith("document:")) {
          speech.stop();
        }
        documentStore.closePane();
      },
    },
  });
  wireDocumentsComposerPill(documentStore, documentPaneView, bridge);
  const resizer = new DocumentPaneResizer({
    paneElement: canvasPaneElement,
    onResizeEnd: (widthPixels) => controller.setDocumentPaneWidth(widthPixels),
  });
  return {
    resizer,
    activeExportableDocument: () => activeExportableCanvasDocument(documentStore, documentPaneView),
    exportableBodyFor: (targetDocument) => documentPaneView.exportableBody(targetDocument),
    showSpeechState: (speechState, isGenerating) => documentPaneView.showSpeechState(speechState, isGenerating),
  };
}

function wireDocumentsComposerPill(
  documentStore: DocumentStore,
  documentPaneView: DocumentPaneView,
  bridge: SessionBridge,
): void {
  const documentsPillButton = requirePageElement<HTMLButtonElement>("#composer-documents");
  const documentsPillLabel = requirePageElement<HTMLElement>('[data-testid="composer-documents-label"]');
  documentsPillButton.addEventListener("click", () => documentStore.openLatestDocument());
  let wasDocumentPaneOpen = false;
  documentStore.subscribe((paneSnapshot) => {
    documentPaneView.render(paneSnapshot);
    if (paneSnapshot.isOpen && !wasDocumentPaneOpen) {
      // Hide the native side browser when opening a document so the two share the right slot.
      void bridge.setBrowserPaneOpen(false).catch(() => undefined);
    }
    wasDocumentPaneOpen = paneSnapshot.isOpen;
    const documentCount = paneSnapshot.documents.length;
    documentsPillButton.hidden = documentCount === 0 || paneSnapshot.isOpen;
    if (documentCount > 0) {
      documentsPillLabel.textContent = documentCount === 1 ? "Document" : `${documentCount} documents`;
    }
  });
}

function activeExportableCanvasDocument(
  documentStore: DocumentStore,
  documentPaneView: DocumentPaneView,
): ExportableCanvasDocument | null {
  const snapshot = documentStore.snapshot();
  const activeDocument = snapshot.activeDocument;
  if (
    !snapshot.isOpen ||
    activeDocument === null ||
    activeDocument.kind === "html" ||
    activeDocument.kind === "svg"
  ) {
    return null;
  }
  return {
    title: activeDocument.title,
    kindLabel: activeDocument.kind === "code" ? "Code" : "Markdown",
    renderedBody: documentPaneView.exportableBody(activeDocument),
  };
}

/** Wires exporting: the sheet the export script draws in, the message picker
 * and the brief notice that says a file was saved. */
export function wireExport(
  controller: ChatController,
  transcript: TranscriptView,
  bridge: SessionBridge,
  diagrams: DiagramPipeline,
  printedPaper: PaperSize,
  activeCanvasDocument: () => ExportableCanvasDocument | null,
  briefNotice: BriefNotice,
): ExportLauncher {
  const picker = new MessagePicker(
    {
      appRoot: requirePageElement<HTMLElement>("#app"),
      transcriptElement: requirePageElement<HTMLElement>("#transcript"),
      pickBar: requirePageElement<HTMLElement>("#pick-bar"),
      pickCount: requirePageElement<HTMLElement>('[data-testid="pick-count"]'),
      doneButton: requirePageElement<HTMLButtonElement>('[data-testid="pick-done"]'),
      cancelButton: requirePageElement<HTMLButtonElement>('[data-testid="pick-cancel"]'),
    },
    transcript,
  );
  return new ExportLauncher({
    sheetElement: requirePageElement<HTMLElement>("#export-sheet"),
    printedPaper,
    controller,
    transcript,
    bridge,
    picker,
    notice: briefNotice,
    drawDiagramForPaper: (diagramSource) => diagrams.drawForPaper(diagramSource),
    activeCanvasDocument,
  });
}
