/** Matches TranscriptView's follow-scroll threshold so the button appears
 * exactly when auto-following stops. */
export const FOLLOW_SCROLL_THRESHOLD_PIXELS = 120;

/** Distance in pixels from the bottom edge of a scrollable element. */
export function distanceFromBottom(scrollElement: HTMLElement): number {
  return Math.max(0, scrollElement.scrollHeight - scrollElement.scrollTop - scrollElement.clientHeight);
}

/** True when the reader is close enough to the bottom to keep following new output. */
export function isWithinFollowThreshold(scrollElement: HTMLElement): boolean {
  return distanceFromBottom(scrollElement) < FOLLOW_SCROLL_THRESHOLD_PIXELS;
}

/** Smooth scrolling unless the user prefers reduced motion. */
export function preferredScrollBehavior(): ScrollBehavior {
  return typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ? "auto"
    : "smooth";
}

/**
 * Floating "Jump to latest" pill anchored over the bottom of `#surface`.
 * Appears whenever the reader scrolls away from the bottom of the transcript
 * and pulses subtly while new output is arriving below.
 */
export class JumpToLatestButton {
  public readonly element: HTMLButtonElement;
  private isAway = false;
  private isStreaming = false;

  public constructor(surface: HTMLElement, onJump: () => void) {
    this.element = document.createElement("button");
    this.element.type = "button";
    this.element.id = "jump-to-latest";
    this.element.dataset.testid = "jump-to-latest";
    this.element.className = "jump-to-latest";
    this.element.setAttribute("aria-label", "Jump to latest message");
    this.element.textContent = "↓ Jump to latest";
    this.element.hidden = true;
    this.element.addEventListener("click", onJump);
    surface.appendChild(this.element);
  }

  public update(isAway: boolean, isStreaming: boolean = this.isStreaming): void {
    this.isAway = isAway;
    this.isStreaming = isStreaming;
    this.element.hidden = !this.isAway;
    this.element.classList.toggle("jump-to-latest--streaming", this.isAway && this.isStreaming);
  }
}
