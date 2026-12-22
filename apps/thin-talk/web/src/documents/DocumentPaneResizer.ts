import { SessionPreferences } from "../chat/SessionPreferences";
import { PaneResizer } from "../ui/PaneResizer";

const DOCUMENT_PANE_WIDTH_VARIABLE = "--document-pane-width";

/** The conversation keeps at least this much room beside the document pane so a
 * wide drag never squeezes the transcript and composer off screen. */
const MINIMUM_CONVERSATION_WIDTH_PIXELS = 360;

export class DocumentPaneResizer {
  private readonly paneResizer: PaneResizer;

  public constructor(init: { paneElement: HTMLElement; onResizeEnd: (widthPixels: number | null) => void }) {
    this.paneResizer = new PaneResizer({
      paneElement: init.paneElement,
      widthCustomProperty: DOCUMENT_PANE_WIDTH_VARIABLE,
      activeRootClassName: "is-resizing-document-pane",
      handleClassName: "canvas-pane__resize-handle",
      handleID: "canvas-pane-resize-handle",
      handleTestID: "canvas-pane-resize-handle",
      ariaLabel: "Resize the document pane",
      measureRequestedWidth: (paneRect, clientX, windowInnerWidth) =>
        Math.min(paneRect.right - clientX, windowInnerWidth - MINIMUM_CONVERSATION_WIDTH_PIXELS),
      clampWidth: (requestedWidth) => SessionPreferences.clampDocumentPaneWidth(requestedWidth),
      onResizeEnd: init.onResizeEnd,
    });
  }

  public applyWidth(widthPixels: number | null): void {
    this.paneResizer.applyWidth(widthPixels);
  }
}
