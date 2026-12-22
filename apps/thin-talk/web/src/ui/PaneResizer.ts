export interface PaneResizerOptions {
  readonly paneElement: HTMLElement;
  readonly widthCustomProperty: string;
  readonly activeRootClassName: string;
  readonly handleClassName: string;
  readonly handleTestID: string;
  readonly handleID?: string;
  readonly ariaLabel: string;
  readonly measureRequestedWidth: (paneRect: DOMRect, clientX: number, windowInnerWidth: number) => number;
  readonly clampWidth: (requestedWidthPixels: number) => number;
  readonly onResizeEnd: (widthPixels: number | null) => void;
}

/**
 * Shared vertical drag-handle resizer for side panes (`SidebarResizer` on the
 * left and `DocumentPaneResizer` on the right).
 *
 * While the pointer is held, width updates write directly to the root CSS
 * custom property without controller round trips, and incoming state refreshes
 * are ignored so streaming deltas never yank the dragged edge back.
 */
export class PaneResizer {
  private readonly options: PaneResizerOptions;
  private readonly resizeHandle: HTMLElement;
  private draggedWidthPixels: number | null = null;
  private hasMovedDuringDrag = false;

  public constructor(options: PaneResizerOptions) {
    this.options = options;
    this.resizeHandle = document.createElement("div");
    this.resizeHandle.className = options.handleClassName;
    if (options.handleID !== undefined) {
      this.resizeHandle.id = options.handleID;
    }
    this.resizeHandle.dataset.testid = options.handleTestID;
    this.resizeHandle.setAttribute("role", "separator");
    this.resizeHandle.setAttribute("aria-orientation", "vertical");
    this.resizeHandle.setAttribute("aria-label", options.ariaLabel);
    this.options.paneElement.appendChild(this.resizeHandle);
    this.resizeHandle.addEventListener("pointerdown", (event) => this.beginDrag(event));
    this.resizeHandle.addEventListener("pointermove", (event) => this.followPointer(event));
    this.resizeHandle.addEventListener("pointerup", () => this.endDrag());
    this.resizeHandle.addEventListener("pointercancel", () => this.endDrag());
    this.resizeHandle.addEventListener("lostpointercapture", () => this.endDrag());
    this.resizeHandle.addEventListener("dblclick", () => this.options.onResizeEnd(null));
  }

  public applyWidth(widthPixels: number | null): void {
    if (this.draggedWidthPixels != null) {
      return;
    }
    if (widthPixels != null) {
      document.documentElement.style.setProperty(this.options.widthCustomProperty, `${widthPixels}px`);
    } else {
      document.documentElement.style.removeProperty(this.options.widthCustomProperty);
    }
  }

  private beginDrag(event: PointerEvent): void {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    this.resizeHandle.setPointerCapture?.(event.pointerId);
    this.draggedWidthPixels = this.options.paneElement.getBoundingClientRect().width;
    this.hasMovedDuringDrag = false;
    document.documentElement.classList.add(this.options.activeRootClassName);
  }

  private followPointer(event: PointerEvent): void {
    if (this.draggedWidthPixels == null) {
      return;
    }
    const paneRect = this.options.paneElement.getBoundingClientRect();
    const requestedWidth = this.options.measureRequestedWidth(paneRect, event.clientX, window.innerWidth);
    this.draggedWidthPixels = this.options.clampWidth(requestedWidth);
    this.hasMovedDuringDrag = true;
    document.documentElement.style.setProperty(this.options.widthCustomProperty, `${this.draggedWidthPixels}px`);
  }

  private endDrag(): void {
    const finalWidthPixels = this.draggedWidthPixels;
    if (finalWidthPixels == null) {
      return;
    }
    this.draggedWidthPixels = null;
    document.documentElement.classList.remove(this.options.activeRootClassName);
    if (this.hasMovedDuringDrag) {
      this.options.onResizeEnd(finalWidthPixels);
    }
  }
}
