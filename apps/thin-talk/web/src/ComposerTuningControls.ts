import { ComposerPopoverCoordinator, wireMenuKeyboardNavigation } from "./ComposerPopoverCoordinator";
import type { ComposerState } from "./ComposerState";
import {
  hasCustomConversationTuning,
  MAX_TEMPERATURE,
  MIN_TEMPERATURE,
  reasoningEffortLabel,
  resolveReasoningEffort,
} from "./ConversationTuning";

const ICON_REASONING = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a7 7 0 0 0-4.2 12.6c.7.6 1.2 1.4 1.2 2.4h6c0-1 .5-1.8 1.2-2.4A7 7 0 0 0 12 3zM9.5 21h5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const ICON_SLIDERS = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M4 17h16" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/><circle cx="9" cy="7" r="2.2" fill="var(--surface)" stroke="currentColor" stroke-width="1.7"/><circle cx="15" cy="17" r="2.2" fill="var(--surface)" stroke="currentColor" stroke-width="1.7"/></svg>`;

export interface ComposerTuningHost {
  readonly composerElement: HTMLElement;
  readonly popoverCoordinator?: ComposerPopoverCoordinator;
  readonly onSetReasoningEffort: (effort: string) => void;
  readonly onSetTemperature: (temperature: number | null) => void;
  readonly onSetConversationInstructions: (instructions: string) => void;
}

/**
 * Owns the composer's Reasoning effort chip (shown only when the selected model
 * advertises effort levels) and the Conversation settings popover (per-chat
 * temperature and custom instructions).
 */
export class ComposerTuningControls {
  private readonly host: ComposerTuningHost;
  private readonly popoverCoordinator: ComposerPopoverCoordinator;
  private readonly ownsPopoverCoordinator: boolean;
  private readonly disposeReasoningKeyboard: () => void;
  private readonly reasoningAnchor: HTMLElement;
  private readonly reasoningButton: HTMLButtonElement;
  private readonly reasoningLabel: HTMLElement;
  private readonly reasoningMenu: HTMLElement;
  private readonly tuningAnchor: HTMLElement;
  private readonly tuningButton: HTMLButtonElement;
  private readonly tuningPanel: HTMLElement;
  private readonly temperatureValue: HTMLElement;
  private readonly temperatureSlider: HTMLInputElement;
  private readonly temperatureReset: HTMLButtonElement;
  private readonly instructionsInput: HTMLTextAreaElement;
  private readonly globalNote: HTMLElement;
  private latestState: ComposerState | null = null;
  private renderedReasoningSignature = "";
  private isReasoningOpen = false;
  private isTuningOpen = false;

  public constructor(host: ComposerTuningHost) {
    this.host = host;
    const rightGroup = host.composerElement.querySelector(".composer__actions > .composer__group:last-child");
    const modelAnchor = rightGroup?.querySelector(".composer__menu-anchor--model") ?? null;

    this.reasoningAnchor = document.createElement("div");
    this.reasoningAnchor.className = "composer__menu-anchor composer__menu-anchor--reasoning";
    this.reasoningButton = document.createElement("button");
    this.reasoningButton.type = "button";
    this.reasoningButton.id = "composer-reasoning";
    this.reasoningButton.dataset.testid = "composer-reasoning";
    this.reasoningButton.className = "composer__tuning-chip";
    this.reasoningButton.setAttribute("aria-haspopup", "menu");
    this.reasoningButton.setAttribute("aria-expanded", "false");
    this.reasoningButton.title = "Reasoning effort";
    this.reasoningButton.innerHTML = ICON_REASONING;
    this.reasoningLabel = document.createElement("span");
    this.reasoningLabel.dataset.testid = "composer-reasoning-label";
    this.reasoningButton.appendChild(this.reasoningLabel);
    this.reasoningMenu = document.createElement("ul");
    this.reasoningMenu.id = "composer-reasoning-menu";
    this.reasoningMenu.dataset.testid = "composer-reasoning-menu";
    this.reasoningMenu.className = "composer__menu composer__menu--reasoning";
    this.reasoningMenu.setAttribute("role", "menu");
    this.reasoningMenu.setAttribute("aria-label", "Reasoning effort");
    this.reasoningMenu.hidden = true;
    this.reasoningAnchor.append(this.reasoningButton, this.reasoningMenu);

    this.tuningAnchor = document.createElement("div");
    this.tuningAnchor.className = "composer__menu-anchor composer__menu-anchor--tuning";
    this.tuningButton = document.createElement("button");
    this.tuningButton.type = "button";
    this.tuningButton.id = "composer-tuning";
    this.tuningButton.dataset.testid = "composer-tuning";
    this.tuningButton.className = "composer__icon composer__tuning-trigger";
    this.tuningButton.setAttribute("aria-label", "Conversation settings");
    this.tuningButton.title = "Conversation settings (temperature & instructions)";
    this.tuningButton.setAttribute("aria-haspopup", "dialog");
    this.tuningButton.setAttribute("aria-expanded", "false");
    this.tuningButton.innerHTML = ICON_SLIDERS;

    const panelParts = this.buildTuningPanel();
    this.tuningPanel = panelParts.panel;
    this.temperatureValue = panelParts.temperatureValue;
    this.temperatureSlider = panelParts.temperatureSlider;
    this.temperatureReset = panelParts.temperatureReset;
    this.instructionsInput = panelParts.instructionsInput;
    this.globalNote = panelParts.globalNote;
    this.tuningAnchor.append(this.tuningButton, this.tuningPanel);

    if (rightGroup !== null) {
      rightGroup.insertBefore(this.reasoningAnchor, modelAnchor);
      rightGroup.insertBefore(this.tuningAnchor, modelAnchor);
    }
    this.ownsPopoverCoordinator = host.popoverCoordinator === undefined;
    this.popoverCoordinator = host.popoverCoordinator ?? new ComposerPopoverCoordinator(host.composerElement);
    this.popoverCoordinator.register({
      id: "reasoning-menu",
      anchorElement: this.reasoningAnchor,
      triggerElement: this.reasoningButton,
      isOpen: () => this.isReasoningOpen,
      close: () => this.closeReasoningMenu(),
    });
    this.popoverCoordinator.register({
      id: "tuning-panel",
      anchorElement: this.tuningAnchor,
      triggerElement: this.tuningButton,
      isOpen: () => this.isTuningOpen,
      close: () => this.closeTuningPanel(),
    });
    this.disposeReasoningKeyboard = wireMenuKeyboardNavigation(this.reasoningButton, this.reasoningMenu, {
      isOpen: () => this.isReasoningOpen,
      open: () => this.openReasoningMenu(),
      close: () => this.closeReasoningMenu(),
    });
    this.wireEvents();
  }

  public dispose(): void {
    this.disposeReasoningKeyboard();
    if (this.ownsPopoverCoordinator) {
      this.popoverCoordinator.dispose();
    }
  }

  public syncState(state: ComposerState): void {
    this.latestState = state;
    const selectedModel = state.models.find((model) => model.id === state.selectedModelID);
    const efforts = selectedModel?.reasoningEfforts ?? [];
    const activeEffort = resolveReasoningEffort(selectedModel, state.conversationTuning.reasoningEffort);
    this.reasoningAnchor.hidden = efforts.length === 0;
    this.reasoningButton.disabled = state.isStreaming;
    if ((efforts.length === 0 || state.isStreaming) && this.isReasoningOpen) {
      this.closeReasoningMenu();
    }
    if (activeEffort !== null) {
      this.reasoningLabel.textContent = reasoningEffortLabel(activeEffort);
      this.reasoningButton.dataset.effort = activeEffort;
      this.reasoningButton.setAttribute("aria-label", `Reasoning effort: ${reasoningEffortLabel(activeEffort)}`);
      this.renderReasoningOptions(efforts, activeEffort);
    }

    const tuning = state.conversationTuning;
    const isCustomized = hasCustomConversationTuning(tuning);
    this.tuningButton.classList.toggle("composer__tuning-trigger--active", isCustomized);
    this.tuningButton.disabled = !state.acceptsInput;
    if (!state.acceptsInput && this.isTuningOpen) {
      this.closeTuningPanel();
    }
    this.syncTuningPanelFields(tuning.temperature, tuning.customInstructions, state.hasGlobalInstructions);
  }

  public closePopovers(): void {
    this.closeReasoningMenu();
    this.closeTuningPanel();
  }

  private openReasoningMenu(): void {
    this.popoverCoordinator.notifyOpening("reasoning-menu");
    this.isReasoningOpen = true;
    this.reasoningMenu.hidden = false;
    this.reasoningButton.setAttribute("aria-expanded", "true");
  }

  private closeReasoningMenu(): void {
    if (!this.isReasoningOpen && this.reasoningMenu.hidden) {
      return;
    }
    this.isReasoningOpen = false;
    this.reasoningMenu.hidden = true;
    this.reasoningButton.setAttribute("aria-expanded", "false");
  }

  private openTuningPanel(): void {
    this.popoverCoordinator.notifyOpening("tuning-panel");
    this.isTuningOpen = true;
    this.tuningPanel.hidden = false;
    this.tuningButton.setAttribute("aria-expanded", "true");
  }

  private closeTuningPanel(): void {
    if (this.isTuningOpen) {
      this.flushPendingInstructions();
    }
    this.isTuningOpen = false;
    this.tuningPanel.hidden = true;
    this.tuningButton.setAttribute("aria-expanded", "false");
  }

  /** Commits any typed conversation instructions before a send or panel close
   * so pressing Send without blurring never sends stale tuning. */
  public flushPendingInstructions(): void {
    if (this.latestState !== null && this.instructionsInput.value.trim() !== this.latestState.conversationTuning.customInstructions) {
      this.host.onSetConversationInstructions(this.instructionsInput.value);
    }
  }

  private renderReasoningOptions(efforts: readonly string[], activeEffort: string): void {
    // Memoized so per-token streaming renders do not tear down menu buttons
    // between pointerdown and pointerup.
    const nextSignature = JSON.stringify([efforts, activeEffort]);
    if (nextSignature === this.renderedReasoningSignature) {
      return;
    }
    this.renderedReasoningSignature = nextSignature;
    this.reasoningMenu.textContent = "";
    for (const effort of efforts) {
      const row = document.createElement("li");
      row.setAttribute("role", "none");
      const option = document.createElement("button");
      option.type = "button";
      option.className = "composer__reasoning-option";
      option.setAttribute("role", "menuitemradio");
      option.setAttribute("aria-checked", effort === activeEffort ? "true" : "false");
      option.dataset.testid = `reasoning-option-${effort}`;
      option.textContent = reasoningEffortLabel(effort);
      option.addEventListener("click", () => {
        const hadFocusInsideMenu = this.reasoningMenu.contains(this.reasoningMenu.ownerDocument.activeElement);
        this.closeReasoningMenu();
        if (hadFocusInsideMenu) {
          this.reasoningButton.focus();
        }
        this.host.onSetReasoningEffort(effort);
      });
      row.appendChild(option);
      this.reasoningMenu.appendChild(row);
    }
  }

  private syncTuningPanelFields(temperature: number | null, instructions: string, hasGlobal: boolean): void {
    if (temperature === null) {
      this.temperatureValue.textContent = "Model default";
      this.temperatureSlider.value = "0.7";
      this.temperatureReset.hidden = true;
    } else {
      this.temperatureValue.textContent = temperature.toFixed(2);
      this.temperatureSlider.value = String(temperature);
      this.temperatureReset.hidden = false;
    }
    if (document.activeElement !== this.instructionsInput) {
      this.instructionsInput.value = instructions;
    }
    this.globalNote.hidden = !hasGlobal;
  }

  private buildTuningPanel() {
    const panel = document.createElement("div");
    panel.id = "composer-tuning-panel";
    panel.dataset.testid = "composer-tuning-panel";
    panel.className = "composer__tuning-panel";
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", "Conversation settings");
    panel.hidden = true;

    const heading = document.createElement("div");
    heading.className = "composer__tuning-heading";
    heading.textContent = "Conversation settings";

    const tempHeader = document.createElement("div");
    tempHeader.className = "composer__tuning-row";
    const tempLabel = document.createElement("label");
    tempLabel.htmlFor = "tuning-temperature-slider";
    tempLabel.textContent = "Temperature";
    const temperatureValue = document.createElement("span");
    temperatureValue.className = "composer__tuning-value";
    temperatureValue.dataset.testid = "tuning-temperature-value";
    temperatureValue.textContent = "Model default";
    const temperatureReset = document.createElement("button");
    temperatureReset.type = "button";
    temperatureReset.className = "composer__tuning-reset";
    temperatureReset.dataset.testid = "tuning-temperature-reset";
    temperatureReset.textContent = "Reset";
    temperatureReset.hidden = true;
    tempHeader.append(tempLabel, temperatureValue, temperatureReset);

    const temperatureSlider = document.createElement("input");
    temperatureSlider.type = "range";
    temperatureSlider.id = "tuning-temperature-slider";
    temperatureSlider.dataset.testid = "tuning-temperature-slider";
    temperatureSlider.className = "composer__tuning-slider";
    temperatureSlider.min = String(MIN_TEMPERATURE);
    temperatureSlider.max = String(MAX_TEMPERATURE);
    temperatureSlider.step = "0.05";
    temperatureSlider.value = "0.7";

    const instructionsLabel = document.createElement("label");
    instructionsLabel.className = "composer__tuning-label";
    instructionsLabel.htmlFor = "tuning-instructions";
    instructionsLabel.textContent = "Custom instructions";

    const instructionsInput = document.createElement("textarea");
    instructionsInput.id = "tuning-instructions";
    instructionsInput.dataset.testid = "tuning-instructions";
    instructionsInput.className = "composer__tuning-textarea";
    instructionsInput.rows = 3;
    instructionsInput.placeholder = "Guide how the model answers in this conversation…";

    const globalNote = document.createElement("p");
    globalNote.className = "composer__tuning-note";
    globalNote.dataset.testid = "tuning-global-note";
    globalNote.textContent = "Global instructions from Settings are active; anything typed here takes precedence.";
    globalNote.hidden = true;

    panel.append(heading, tempHeader, temperatureSlider, instructionsLabel, instructionsInput, globalNote);
    return { panel, temperatureValue, temperatureSlider, temperatureReset, instructionsInput, globalNote };
  }

  private wireEvents(): void {
    this.reasoningButton.addEventListener("click", () => {
      if (this.isReasoningOpen) {
        this.closeReasoningMenu();
      } else {
        this.openReasoningMenu();
      }
    });
    this.tuningButton.addEventListener("click", () => {
      if (this.isTuningOpen) {
        this.closeTuningPanel();
      } else {
        this.openTuningPanel();
      }
    });
    this.temperatureSlider.addEventListener("input", () => {
      const chosen = Number(this.temperatureSlider.value);
      this.temperatureValue.textContent = chosen.toFixed(2);
      this.temperatureReset.hidden = false;
      this.host.onSetTemperature(chosen);
    });
    this.temperatureReset.addEventListener("click", () => {
      this.host.onSetTemperature(null);
    });
    this.instructionsInput.addEventListener("change", () => {
      this.host.onSetConversationInstructions(this.instructionsInput.value);
    });
    this.instructionsInput.addEventListener("blur", () => {
      this.flushPendingInstructions();
    });
  }
}
