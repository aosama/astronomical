import { SessionPreferences } from "../SessionPreferences";

const DOCUMENT_PANE_WIDTH_VARIABLE = "--document-pane-width";

/** The conversation keeps at least this much room beside the document pane so a
 * wide drag never squeezes the transcript and composer off screen. */
const MINIMUM_CONVERSATION_WIDTH_PIXELS = 360;

/**
 * The drag handle on the document pane's left edge, mirroring `SidebarResizer`.
 * While the pointer is down the width follows it directly without a controller
 * round trip per pixel; the final width is persisted once on release, and a
 * double-click restores the stylesheet default.
 */
export class DocumentPaneResizer {
  private readonly paneElement: HTMLElement;
  private readonly onResizeEnd: (widthPixels: number | null) => void;
  private readonly resizeHandle: HTMLElement;
  private draggedWidthPixels: number | null = null;
  private hasMovedDuringDrag = false;

  public constructor(init: { paneElement: HTMLElement; onResizeEnd: (widthPixels: number | null) => void }) {
    this.paneElement = init.paneElement;
    this.onResizeEnd = init.onResizeEnd;
    this.resizeHandle = document.createElement("div");
    this.resizeHandle.className = "canvas-pane__resize-handle";
    this.resizeHandle.id = "canvas-pane-resize-handle";
    this.resizeHandle.dataset.testid = "canvas-pane-resize-handle";
    this.resizeHandle.setAttribute("role", "separator");
    this.resizeHandle.setAttribute("aria-orientation", "vertical");
    this.resizeHandle.setAttribute("aria-label", "Resize the document pane");
    this.paneElement.appendChild(this.resizeHandle);
    this.resizeHandle.addEventListener("pointerdown", (event) => this.beginDrag(event));
    this.resizeHandle.addEventListener("pointermove", (event) => this.followPointer(event));
    this.resizeHandle.addEventListener("pointerup", () => this.endDrag());
    this.resizeHandle.addEventListener("pointercancel", () => this.endDrag());
    this.resizeHandle.addEventListener("lostpointercapture", () => this.endDrag());
    this.resizeHandle.addEventListener("dblclick", () => this.onResizeEnd(null));
  }

  /** Applies the saved width, or clears the custom property for the default.
   * Ignored while dragging so published streaming refreshes do not fight the pointer. */
  public applyWidth(widthPixels: number | null): void {
    if (this.draggedWidthPixels != null) {
      return;
    }
    if (widthPixels != null) {
      document.documentElement.style.setProperty(DOCUMENT_PANE_WIDTH_VARIABLE, `${widthPixels}px`);
    } else {
      document.documentElement.style.removeProperty(DOCUMENT_PANE_WIDTH_VARIABLE);
    }
  }

  private beginDrag(event: PointerEvent): void {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    this.resizeHandle.setPointerCapture?.(event.pointerId);
    this.draggedWidthPixels = this.paneElement.getBoundingClientRect().width;
    this.hasMovedDuringDrag = false;
    document.documentElement.classList.add("is-resizing-document-pane");
  }

  private followPointer(event: PointerEvent): void {
    if (this.draggedWidthPixels == null) {
      return;
    }
    const paneRightEdge = this.paneElement.getBoundingClientRect().right;
    const widestForWindow = window.innerWidth - MINIMUM_CONVERSATION_WIDTH_PIXELS;
    const requestedWidth = Math.min(paneRightEdge - event.clientX, widestForWindow);
    this.draggedWidthPixels = SessionPreferences.clampDocumentPaneWidth(requestedWidth);
    this.hasMovedDuringDrag = true;
    document.documentElement.style.setProperty(DOCUMENT_PANE_WIDTH_VARIABLE, `${this.draggedWidthPixels}px`);
  }

  private endDrag(): void {
    const finalWidthPixels = this.draggedWidthPixels;
    if (finalWidthPixels == null) {
      return;
    }
    this.draggedWidthPixels = null;
    document.documentElement.classList.remove("is-resizing-document-pane");
    if (this.hasMovedDuringDrag) {
      this.onResizeEnd(finalWidthPixels);
    }
  }
}
