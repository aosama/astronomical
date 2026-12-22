/**
 * Coordinates composer popovers (model menu, reasoning menu, conversation
 * tuning panel, and context usage ring) so only one is ever open at a time,
 * Escape consumes the event and restores focus to the trigger instead of
 * aborting an active stream, and global document listeners tear down cleanly.
 */
export interface ManagedComposerPopover {
  readonly id: string;
  readonly anchorElement: HTMLElement;
  readonly triggerElement?: HTMLElement;
  readonly isOpen: () => boolean;
  readonly close: () => void;
}

export class ComposerPopoverCoordinator {
  private readonly hostElement: HTMLElement;
  private readonly popovers = new Map<string, ManagedComposerPopover>();
  private readonly ownerDocument: Document;
  private disposed = false;

  public constructor(hostElement: HTMLElement) {
    this.hostElement = hostElement;
    this.ownerDocument = hostElement.ownerDocument;
    this.ownerDocument.addEventListener("keydown", this.handleDocumentKeyDown);
    this.ownerDocument.addEventListener("click", this.handleDocumentClick);
  }

  public register(popover: ManagedComposerPopover): void {
    this.popovers.set(popover.id, popover);
  }

  /** Closes every other open popover before the named popover opens. */
  public notifyOpening(openingPopoverID: string): void {
    for (const [popoverID, popover] of this.popovers) {
      if (popoverID !== openingPopoverID && popover.isOpen()) {
        popover.close();
      }
    }
  }

  public closeAll(): void {
    for (const popover of this.popovers.values()) {
      if (popover.isOpen()) {
        popover.close();
      }
    }
  }

  public hasOpenPopover(): boolean {
    for (const popover of this.popovers.values()) {
      if (popover.isOpen()) {
        return true;
      }
    }
    return false;
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.ownerDocument.removeEventListener("keydown", this.handleDocumentKeyDown);
    this.ownerDocument.removeEventListener("click", this.handleDocumentClick);
    this.popovers.clear();
  }

  private readonly handleDocumentKeyDown = (event: KeyboardEvent): void => {
    if (
      this.disposed ||
      event.defaultPrevented ||
      !this.hostElement.isConnected ||
      this.hostElement.closest("[inert]") !== null ||
      event.key !== "Escape"
    ) {
      return;
    }
    for (const popover of this.popovers.values()) {
      if (popover.isOpen()) {
        event.preventDefault();
        event.stopImmediatePropagation();
        popover.close();
        popover.triggerElement?.focus();
        return;
      }
    }
  };

  private readonly handleDocumentClick = (event: MouseEvent): void => {
    if (this.disposed || !this.hostElement.isConnected) {
      return;
    }
    const target = event.target;
    for (const popover of this.popovers.values()) {
      if (!popover.isOpen()) {
        continue;
      }
      if (!(target instanceof Node) || !popover.anchorElement.contains(target)) {
        popover.close();
      }
    }
  };
}

/**
 * Installs standard WAI-ARIA menu keyboard navigation (ArrowDown / ArrowUp /
 * Home / End / Tab) on a button-triggered menu whose items are `<button>` elements.
 */
export function wireMenuKeyboardNavigation(
  trigger: HTMLButtonElement,
  menu: HTMLElement,
  options: {
    readonly isOpen: () => boolean;
    readonly open: () => void;
    readonly close: () => void;
  },
): () => void {
  const enabledMenuItems = (): HTMLButtonElement[] =>
    [...menu.querySelectorAll<HTMLButtonElement>("button")].filter((button) => !button.disabled && !button.hidden);

  const onTriggerKeyDown = (event: KeyboardEvent): void => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") {
      return;
    }
    event.preventDefault();
    if (!options.isOpen()) {
      options.open();
    }
    const items = enabledMenuItems();
    const firstOrLast = event.key === "ArrowUp" ? items[items.length - 1] : items[0];
    firstOrLast?.focus();
  };

  const onMenuKeyDown = (event: KeyboardEvent): void => {
    if (!options.isOpen()) {
      return;
    }
    if (event.key === "Tab") {
      options.close();
      return;
    }
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
      return;
    }
    const items = enabledMenuItems();
    if (items.length === 0) {
      return;
    }
    event.preventDefault();
    const activeIndex = items.indexOf(menu.ownerDocument.activeElement as HTMLButtonElement);
    let nextIndex = 0;
    if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = items.length - 1;
    } else if (event.key === "ArrowDown") {
      nextIndex = activeIndex < 0 ? 0 : (activeIndex + 1) % items.length;
    } else {
      nextIndex = activeIndex <= 0 ? items.length - 1 : activeIndex - 1;
    }
    items[nextIndex]?.focus();
  };

  trigger.addEventListener("keydown", onTriggerKeyDown);
  menu.addEventListener("keydown", onMenuKeyDown);
  return () => {
    trigger.removeEventListener("keydown", onTriggerKeyDown);
    menu.removeEventListener("keydown", onMenuKeyDown);
  };
}
