export interface TitlebarInteractiveRect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

const OBSTRUCTING_OVERLAY_SELECTOR =
  '#get-started:not([hidden]), #settings:not([hidden]), #export-sheet:not([hidden]), #model-update-dialog[open]';

function roundRect(x: number, y: number, width: number, height: number): TitlebarInteractiveRect | null {
  const roundedX = Math.round(x * 10) / 10;
  const roundedY = Math.round(y * 10) / 10;
  const roundedWidth = Math.round(width * 10) / 10;
  const roundedHeight = Math.round(height * 10) / 10;
  if (roundedWidth <= 0 || roundedHeight <= 0) {
    return null;
  }
  return { x: roundedX, y: roundedY, width: roundedWidth, height: roundedHeight };
}

function clippedToTitlebar(rect: DOMRect, titlebarHeight: number): TitlebarInteractiveRect | null {
  const top = Math.max(0, rect.top);
  const bottom = Math.min(titlebarHeight, rect.bottom);
  if (bottom <= top || rect.width <= 0) {
    return null;
  }
  return roundRect(rect.left, top, rect.width, bottom - top);
}

/** Measures the interactive canvas-tab controls sitting inside the native
 * titlebar strip so Swift's TitlebarStripView passes clicks and horizontal tab
 * scrolls straight through to the web view while keeping empty strip areas
 * draggable. */
export function collectTitlebarInteractiveRegions(doc: Document): TitlebarInteractiveRect[] {
  const appRoot = doc.getElementById("app");
  const canvasPane = doc.getElementById("canvas-pane");
  if (!appRoot || !appRoot.classList.contains("app--native-titlebar") || !canvasPane || canvasPane.hidden) {
    return [];
  }
  if (doc.querySelector(OBSTRUCTING_OVERLAY_SELECTOR) !== null) {
    return [];
  }
  const titlebarHeight = parseFloat(appRoot.style.getPropertyValue("--titlebar-inset"));
  if (!Number.isFinite(titlebarHeight) || titlebarHeight <= 0) {
    return [];
  }
  const rects: TitlebarInteractiveRect[] = [];
  const tabListRect = visibleTabListContentRect(doc.getElementById("canvas-doc-tabs"), titlebarHeight);
  if (tabListRect !== null) {
    rects.push(tabListRect);
  }
  for (const selector of ["#canvas-doc-new", ".canvas-pane__switcher-wrap", "#canvas-doc-close", ".canvas-pane__resize-handle"]) {
    const control = canvasPane.querySelector<HTMLElement>(selector);
    if (!control || control.hidden) {
      continue;
    }
    const clipped = clippedToTitlebar(control.getBoundingClientRect(), titlebarHeight);
    if (clipped !== null) {
      rects.push(clipped);
    }
  }
  return rects;
}

/** Covers the rendered tabs and the narrow inter-tab gaps inside the tab list
 * so horizontal trackpad scrolling and clicks never stall on gaps, while
 * leaving every pixel past the final tab draggable as window chrome. */
function visibleTabListContentRect(tabList: HTMLElement | null, titlebarHeight: number): TitlebarInteractiveRect | null {
  if (!tabList) {
    return null;
  }
  const listRect = tabList.getBoundingClientRect();
  if (listRect.width <= 0 || listRect.height <= 0) {
    return null;
  }
  const tabs = tabList.querySelectorAll<HTMLElement>(".canvas-pane__tab");
  let rightmostTabEdge = listRect.left;
  for (const tab of tabs) {
    rightmostTabEdge = Math.max(rightmostTabEdge, tab.getBoundingClientRect().right);
  }
  const clippedRight = Math.min(listRect.right, rightmostTabEdge);
  const top = Math.max(0, listRect.top);
  const bottom = Math.min(titlebarHeight, listRect.bottom);
  return roundRect(listRect.left, top, clippedRight - listRect.left, bottom - top);
}

/** Watches canvas tab layout, visibility, scrolling, and window resizes,
 * publishing deduplicated interactive titlebar regions to the Swift host. */
export class TitlebarInteractiveRegionsObserver {
  private readonly doc: Document;
  private readonly win: Window;
  private readonly publish: (rects: readonly TitlebarInteractiveRect[]) => void;
  private mutationObserver: MutationObserver | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private tabListElement: HTMLElement | null = null;
  private scheduledFrame: number | null = null;
  private lastPublishedSignature = "";
  private readonly handleGeometryChange = (): void => {
    this.scheduleRefresh();
  };

  public constructor(doc: Document, win: Window, publish: (rects: readonly TitlebarInteractiveRect[]) => void) {
    this.doc = doc;
    this.win = win;
    this.publish = publish;
  }

  public start(): void {
    const appRoot = this.doc.getElementById("app");
    const canvasPane = this.doc.getElementById("canvas-pane");
    if (!appRoot || !canvasPane) {
      return;
    }
    this.tabListElement = this.doc.getElementById("canvas-doc-tabs");
    this.tabListElement?.addEventListener("scroll", this.handleGeometryChange, { passive: true });
    this.win.addEventListener("resize", this.handleGeometryChange);
    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(this.handleGeometryChange);
      this.resizeObserver.observe(canvasPane);
      if (this.tabListElement) {
        this.resizeObserver.observe(this.tabListElement);
      }
    }
    if (typeof MutationObserver !== "undefined") {
      this.mutationObserver = new MutationObserver(this.handleGeometryChange);
      this.mutationObserver.observe(appRoot, { attributes: true, attributeFilter: ["class", "style"] });
      this.mutationObserver.observe(canvasPane, { attributes: true, attributeFilter: ["hidden", "style"] });
      if (this.tabListElement) {
        this.mutationObserver.observe(this.tabListElement, {
          childList: true,
          subtree: true,
          attributes: true,
          characterData: true,
        });
      }
      const switcherWrap = canvasPane.querySelector(".canvas-pane__switcher-wrap");
      if (switcherWrap) {
        this.mutationObserver.observe(switcherWrap, { attributes: true, attributeFilter: ["hidden"] });
      }
      for (const overlay of this.doc.querySelectorAll("#get-started, #settings, #export-sheet")) {
        this.mutationObserver.observe(overlay, { attributes: true, attributeFilter: ["hidden"] });
      }
      const updateDialog = this.doc.getElementById("model-update-dialog");
      if (updateDialog) {
        this.mutationObserver.observe(updateDialog, { attributes: true, attributeFilter: ["open"] });
      }
    }
    this.refreshNow();
  }

  public refreshNow(): void {
    const rects = collectTitlebarInteractiveRegions(this.doc);
    const signature = JSON.stringify(rects);
    if (signature === this.lastPublishedSignature) {
      return;
    }
    this.lastPublishedSignature = signature;
    this.publish(rects);
  }

  public dispose(): void {
    if (this.scheduledFrame !== null && typeof this.win.cancelAnimationFrame === "function") {
      this.win.cancelAnimationFrame(this.scheduledFrame);
      this.scheduledFrame = null;
    }
    this.tabListElement?.removeEventListener("scroll", this.handleGeometryChange);
    this.win.removeEventListener("resize", this.handleGeometryChange);
    this.resizeObserver?.disconnect();
    this.mutationObserver?.disconnect();
    this.resizeObserver = null;
    this.mutationObserver = null;
    this.tabListElement = null;
  }

  private scheduleRefresh(): void {
    if (this.scheduledFrame !== null) {
      return;
    }
    if (typeof this.win.requestAnimationFrame === "function") {
      this.scheduledFrame = this.win.requestAnimationFrame(() => {
        this.scheduledFrame = null;
        this.refreshNow();
      });
    } else {
      this.refreshNow();
    }
  }
}
