import { ComposerPopoverCoordinator } from "./ComposerPopoverCoordinator";
import { contextUsageLevel } from "../chat/ReplyMetrics";
import type { ContextUsageSnapshot } from "../chat/ReplyMetrics";

const RING_RADIUS = 7.5;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

/**
 * Small circular context-usage ring in the composer (#3236).
 *
 * Updates after each turn from real daemon token counts, turns amber at 80% of
 * the active model's context window, and opens a brief popover explaining
 * automatic trimming when clicked.
 */
export class ContextUsageRing {
  private readonly anchor: HTMLElement;
  private readonly button: HTMLButtonElement;
  private readonly progressCircle: SVGCircleElement;
  private readonly popover: HTMLElement;
  private readonly statsText: HTMLElement;
  private readonly statusNote: HTMLElement;
  private readonly popoverCoordinator: ComposerPopoverCoordinator;
  private readonly ownsPopoverCoordinator: boolean;
  private isOpen = false;

  public constructor(composerElement: HTMLElement, popoverCoordinator?: ComposerPopoverCoordinator) {
    this.anchor = document.createElement("div");
    this.anchor.className = "composer__menu-anchor composer__menu-anchor--context";
    this.anchor.hidden = true;

    this.button = document.createElement("button");
    this.button.type = "button";
    this.button.id = "composer-context-ring";
    this.button.dataset.testid = "composer-context-ring";
    this.button.className = "composer__context-ring";
    this.button.setAttribute("aria-haspopup", "dialog");
    this.button.setAttribute("aria-expanded", "false");
    this.button.setAttribute("aria-label", "Context usage");
    this.button.innerHTML =
      `<svg viewBox="0 0 20 20" aria-hidden="true">` +
      `<circle class="composer__context-track" cx="10" cy="10" r="${RING_RADIUS}" fill="none" stroke-width="2.2"/>` +
      `<circle class="composer__context-progress" cx="10" cy="10" r="${RING_RADIUS}" fill="none" stroke-width="2.2" ` +
      `stroke-dasharray="${RING_CIRCUMFERENCE.toFixed(2)}" stroke-dashoffset="${RING_CIRCUMFERENCE.toFixed(2)}" ` +
      `stroke-linecap="round" transform="rotate(-90 10 10)"/>` +
      `</svg>`;
    this.progressCircle = this.button.querySelector<SVGCircleElement>(".composer__context-progress")!;

    this.popover = document.createElement("div");
    this.popover.id = "context-usage-popover";
    this.popover.dataset.testid = "context-usage-popover";
    this.popover.className = "composer__context-popover";
    this.popover.setAttribute("role", "dialog");
    this.popover.setAttribute("aria-label", "Context window usage");
    this.popover.hidden = true;

    const heading = document.createElement("div");
    heading.className = "composer__context-heading";
    heading.textContent = "Context window";

    this.statsText = document.createElement("div");
    this.statsText.className = "composer__context-stats";
    this.statsText.dataset.testid = "context-usage-stats";

    this.statusNote = document.createElement("p");
    this.statusNote.className = "composer__context-note";
    this.statusNote.textContent =
      "When a conversation approaches the model's context window, older turns are automatically trimmed before sending so your latest messages still fit.";

    this.popover.append(heading, this.statsText, this.statusNote);
    this.anchor.append(this.button, this.popover);

    const rightGroup = composerElement.querySelector(".composer__actions > .composer__group:last-child");
    const firstChild = rightGroup?.firstElementChild ?? null;
    if (rightGroup !== null) {
      rightGroup.insertBefore(this.anchor, firstChild);
    }
    this.ownsPopoverCoordinator = popoverCoordinator === undefined;
    this.popoverCoordinator = popoverCoordinator ?? new ComposerPopoverCoordinator(composerElement);
    this.popoverCoordinator.register({
      id: "context-usage",
      anchorElement: this.anchor,
      triggerElement: this.button,
      isOpen: () => this.isOpen,
      close: () => this.close(),
    });

    this.wireEvents();
  }

  public dispose(): void {
    if (this.ownsPopoverCoordinator) {
      this.popoverCoordinator.dispose();
    }
  }

  public sync(usage: ContextUsageSnapshot | null): void {
    if (usage === null || usage.usedTokens <= 0 || usage.windowTokens <= 0) {
      this.anchor.hidden = true;
      this.close();
      return;
    }
    this.anchor.hidden = false;
    const { ratio, percent, severity } = contextUsageLevel(usage);
    const dashOffset = RING_CIRCUMFERENCE * (1 - ratio);
    this.progressCircle.setAttribute("stroke-dashoffset", dashOffset.toFixed(2));
    this.button.dataset.severity = severity;
    this.button.classList.toggle("composer__context-ring--warning", severity === "warning");
    this.button.classList.toggle("composer__context-ring--critical", severity === "critical");

    const formattedUsed = usage.usedTokens.toLocaleString();
    const formattedWindow = usage.windowTokens.toLocaleString();
    const suffix = severity === "normal" ? "" : " — approaching limit";
    const summary = `${formattedUsed} / ${formattedWindow} tokens (${percent}%)${suffix}`;
    this.button.title = `Context used: ${summary}`;
    this.button.setAttribute("aria-label", `Context used: ${summary}`);
    this.statsText.textContent = summary;
  }

  public close(): void {
    this.isOpen = false;
    this.popover.hidden = true;
    this.button.setAttribute("aria-expanded", "false");
  }

  private wireEvents(): void {
    this.button.addEventListener("click", () => {
      if (this.isOpen) {
        this.close();
      } else {
        this.popoverCoordinator.notifyOpening("context-usage");
        this.isOpen = true;
        this.popover.hidden = false;
        this.button.setAttribute("aria-expanded", "true");
      }
    });
  }
}
