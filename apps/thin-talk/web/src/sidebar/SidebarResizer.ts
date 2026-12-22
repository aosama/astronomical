import { SessionPreferences } from "../chat/SessionPreferences";
import { PaneResizer } from "../ui/PaneResizer";

const SIDEBAR_WIDTH_VARIABLE = "--sidebar-width";

/** The conversation keeps at least this much room beside the sidebar, however
 * far the edge is dragged, so a narrow window never squeezes the transcript
 * away. */
const MINIMUM_CONVERSATION_WIDTH_PIXELS = 360;

export class SidebarResizer {
  private readonly paneResizer: PaneResizer;

  public constructor(init: { sidebarElement: HTMLElement; onResizeEnd: (widthPixels: number | null) => void }) {
    this.paneResizer = new PaneResizer({
      paneElement: init.sidebarElement,
      widthCustomProperty: SIDEBAR_WIDTH_VARIABLE,
      activeRootClassName: "is-resizing-sidebar",
      handleClassName: "sidebar__resize-handle",
      handleTestID: "sidebar-resize-handle",
      ariaLabel: "Resize the conversation list",
      measureRequestedWidth: (paneRect, clientX, windowInnerWidth) =>
        Math.min(clientX - paneRect.left, windowInnerWidth - MINIMUM_CONVERSATION_WIDTH_PIXELS),
      clampWidth: (requestedWidth) => SessionPreferences.clampSidebarWidth(requestedWidth),
      onResizeEnd: init.onResizeEnd,
    });
  }

  public applyWidth(widthPixels: number | null): void {
    this.paneResizer.applyWidth(widthPixels);
  }
}
