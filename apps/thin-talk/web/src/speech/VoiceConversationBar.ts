import {
  createEndVoiceIcon,
  createMicMutedIcon,
  createMicrophoneIcon,
  createSendNowIcon,
  createVoiceWaveformIcon,
} from "../ui/Icons";

export type VoiceConversationPhase =
  | "idle"
  | "starting"
  | "listening"
  | "muted"
  | "transcribing"
  | "thinking"
  | "speaking";

export interface VoiceBarCallbacks {
  readonly onToggleVoiceMode: () => void;
  readonly onToggleMute: () => void;
  readonly onCommitUtterance: () => void;
  readonly onEndVoiceMode: () => void;
}

export interface VoiceBarRenderState {
  readonly phase: VoiceConversationPhase;
  readonly isMuted: boolean;
  readonly canStart: boolean;
}

export interface VoiceNoticeActionSpec {
  readonly id: string;
  readonly label: string;
  readonly style: "primary" | "secondary" | "dismiss";
  readonly ariaLabel?: string;
  readonly onClick: (button: HTMLButtonElement) => void;
}

/** 7-bar profile gives the waveform a symmetric center peak when audio arrives. */
const WAVEFORM_BAR_WEIGHTS = [0.38, 0.64, 0.88, 1.0, 0.88, 0.64, 0.38] as const;

const PHASE_LABELS: Readonly<Record<VoiceConversationPhase, string>> = {
  idle: "",
  starting: "Starting…",
  listening: "Listening",
  muted: "Muted",
  transcribing: "Transcribing…",
  thinking: "Thinking…",
  speaking: "Speaking",
};

/**
 * Pure DOM view for Voice Mode inside the composer:
 * - `#composer-voice-mode` waveform toggle button beside `#composer-dictate`
 * - `#voice-conversation-bar` compact accessible live toolbar above the input
 * - `#voice-mode-notice` inline actionable notice for permissions and models
 *
 * Uses compositor-only `transform: scaleY` + `opacity` for waveform bars and
 * keeps stable `aria-label` + `aria-pressed` semantics on toggle buttons only.
 */
export class VoiceConversationBar {
  public readonly triggerButton: HTMLButtonElement;
  public readonly toolbar: HTMLElement;
  public readonly statusBadge: HTMLElement;
  public readonly muteButton: HTMLButtonElement;
  public readonly sendNowButton: HTMLButtonElement;
  public readonly endButton: HTMLButtonElement;
  public readonly noticeBar: HTMLElement;
  public readonly noticeText: HTMLElement;
  public readonly noticeActions: HTMLElement;
  private readonly waveformBars: HTMLSpanElement[];
  private readonly muteIconHost: HTMLSpanElement;
  private readonly muteLabelSpan: HTMLSpanElement;
  private renderedMutedIcon: boolean | null = null;

  public constructor(
    composerElement: HTMLElement,
    composerField: HTMLElement,
    callbacks: VoiceBarCallbacks,
  ) {
    const noticeParts = mountVoiceNotice(composerElement, composerField);
    this.noticeBar = noticeParts.noticeBar;
    this.noticeText = noticeParts.noticeText;
    this.noticeActions = noticeParts.noticeActions;

    const toolbarParts = mountVoiceToolbar(composerElement, composerField);
    this.toolbar = toolbarParts.toolbar;
    this.statusBadge = toolbarParts.statusBadge;
    this.waveformBars = toolbarParts.waveformBars;
    this.muteButton = toolbarParts.muteButton;
    this.muteIconHost = toolbarParts.muteIconHost;
    this.muteLabelSpan = toolbarParts.muteLabelSpan;
    this.sendNowButton = toolbarParts.sendNowButton;
    this.endButton = toolbarParts.endButton;

    this.triggerButton = mountVoiceTriggerButton(composerElement);
    this.triggerButton.addEventListener("click", callbacks.onToggleVoiceMode);
    this.muteButton.addEventListener("click", callbacks.onToggleMute);
    this.sendNowButton.addEventListener("click", callbacks.onCommitUtterance);
    this.endButton.addEventListener("click", callbacks.onEndVoiceMode);
  }

  public render(state: VoiceBarRenderState): void {
    const isActive = state.phase !== "idle";
    this.triggerButton.classList.toggle("composer__voice-mode--active", isActive);
    this.triggerButton.disabled = !isActive && !state.canStart;
    // Keep aria-label stable on toggle buttons; convey state solely via aria-pressed.
    this.triggerButton.setAttribute("aria-pressed", isActive ? "true" : "false");
    this.triggerButton.title = isActive
      ? "End voice conversation (Esc)"
      : "Start voice conversation";

    this.toolbar.hidden = !isActive;
    this.toolbar.dataset.phase = state.phase;
    this.statusBadge.textContent = PHASE_LABELS[state.phase];

    this.muteButton.setAttribute("aria-pressed", state.isMuted ? "true" : "false");
    this.muteButton.classList.toggle("voice-bar__btn--muted", state.isMuted);
    this.muteButton.disabled = state.phase === "starting";
    this.muteLabelSpan.textContent = state.isMuted ? "Unmute" : "Mute";
    if (this.renderedMutedIcon !== state.isMuted) {
      this.muteIconHost.replaceChildren(
        state.isMuted ? createMicMutedIcon() : createMicrophoneIcon(),
      );
      this.renderedMutedIcon = state.isMuted;
    }

    const canCommitNow = state.phase === "listening" && !state.isMuted;
    this.sendNowButton.disabled = !canCommitNow;
    this.sendNowButton.hidden = state.phase === "starting";

    if (state.phase === "muted" || state.phase === "idle" || state.phase === "starting") {
      this.setAudioLevel(0, false);
    } else if (state.phase === "speaking") {
      this.setAudioLevel(0.55, true);
    }
  }

  /** Moves keyboard focus back to the trigger button if focus was inside the
   * toolbar that is about to hide, preventing focus from dropping to `document.body`. */
  public restoreFocusIfInsideToolbar(): void {
    const activeElement = document.activeElement;
    if (
      activeElement !== null &&
      this.toolbar.contains(activeElement) &&
      this.triggerButton.isConnected &&
      !this.triggerButton.disabled
    ) {
      this.triggerButton.focus();
    }
  }

  /** Updates the 7-bar compositor waveform via CSS custom properties only. */
  public setAudioLevel(level: number, isSpeech: boolean): void {
    const clampedLevel = Math.max(0, Math.min(1, Number.isFinite(level) ? level : 0));
    const boostedLevel = Math.min(1, Math.pow(clampedLevel, 0.72));
    this.toolbar.dataset.speech = isSpeech ? "true" : "false";
    for (let barIndex = 0; barIndex < this.waveformBars.length; barIndex += 1) {
      const waveformBar = this.waveformBars[barIndex];
      const barWeight = WAVEFORM_BAR_WEIGHTS[barIndex] ?? 0.5;
      if (waveformBar === undefined) {
        continue;
      }
      const barScaleY = Math.max(0.22, Math.min(1, 0.22 + boostedLevel * barWeight * 0.78));
      const barOpacity = isSpeech ? 0.55 + boostedLevel * 0.45 : 0.35 + boostedLevel * 0.35;
      waveformBar.style.setProperty("--bar-scale", barScaleY.toFixed(3));
      waveformBar.style.setProperty("--bar-opacity", barOpacity.toFixed(3));
    }
  }

  public showNotice(message: string, actionSpecs: readonly VoiceNoticeActionSpec[]): void {
    this.noticeText.textContent = message;
    const actionButtons = actionSpecs.map(buildNoticeActionButton);
    this.noticeActions.replaceChildren(...actionButtons);
    this.noticeBar.hidden = false;
  }

  public updateNoticeMessage(message: string): void {
    this.noticeText.textContent = message;
  }

  public clearNotice(): void {
    this.noticeBar.hidden = true;
    this.noticeText.textContent = "";
    this.noticeActions.replaceChildren();
  }

  public dispose(): void {
    this.triggerButton.remove();
    this.toolbar.remove();
    this.noticeBar.remove();
  }
}

function buildNoticeActionButton(actionSpec: VoiceNoticeActionSpec): HTMLButtonElement {
  const actionButton = document.createElement("button");
  actionButton.type = "button";
  actionButton.id = actionSpec.id;
  actionButton.dataset.testid = actionSpec.id;
  actionButton.className =
    actionSpec.style === "primary"
      ? "composer__attachment-notice-action"
      : actionSpec.style === "secondary"
        ? "composer__dictation-secondary-action"
        : "composer__attachment-notice-dismiss";
  if (actionSpec.ariaLabel !== undefined) {
    actionButton.setAttribute("aria-label", actionSpec.ariaLabel);
  }
  actionButton.textContent = actionSpec.label;
  actionButton.addEventListener("click", () => actionSpec.onClick(actionButton));
  return actionButton;
}

function mountVoiceTriggerButton(composerElement: HTMLElement): HTMLButtonElement {
  const voiceTriggerButton = document.createElement("button");
  voiceTriggerButton.type = "button";
  voiceTriggerButton.id = "composer-voice-mode";
  voiceTriggerButton.dataset.testid = "composer-voice-mode";
  voiceTriggerButton.className = "composer__icon composer__voice-mode";
  voiceTriggerButton.setAttribute("aria-label", "Voice conversation");
  voiceTriggerButton.setAttribute("aria-pressed", "false");
  voiceTriggerButton.title = "Start voice conversation";
  voiceTriggerButton.appendChild(createVoiceWaveformIcon());
  const rightGroup = composerElement.querySelector(
    ".composer__actions > .composer__group:last-child",
  );
  const sendButton = rightGroup?.querySelector("#composer-send") ?? null;
  rightGroup?.insertBefore(voiceTriggerButton, sendButton);
  return voiceTriggerButton;
}

function mountVoiceNotice(
  composerElement: HTMLElement,
  composerField: HTMLElement,
): {
  readonly noticeBar: HTMLElement;
  readonly noticeText: HTMLElement;
  readonly noticeActions: HTMLElement;
} {
  const noticeBar = document.createElement("div");
  noticeBar.id = "voice-mode-notice";
  noticeBar.dataset.testid = "voice-mode-notice";
  noticeBar.className = "composer__attachment-notice voice-mode__notice";
  noticeBar.setAttribute("role", "status");
  noticeBar.setAttribute("aria-live", "polite");
  noticeBar.hidden = true;

  const noticeText = document.createElement("span");
  noticeText.className = "composer__attachment-notice-text";
  noticeText.dataset.testid = "voice-mode-notice-text";

  const noticeActions = document.createElement("div");
  noticeActions.className = "composer__dictation-notice-actions";

  noticeBar.append(noticeText, noticeActions);
  composerElement.insertBefore(noticeBar, composerField);
  return { noticeBar, noticeText, noticeActions };
}

function mountVoiceToolbar(
  composerElement: HTMLElement,
  composerField: HTMLElement,
): {
  readonly toolbar: HTMLElement;
  readonly statusBadge: HTMLElement;
  readonly waveformBars: HTMLSpanElement[];
  readonly muteButton: HTMLButtonElement;
  readonly muteIconHost: HTMLSpanElement;
  readonly muteLabelSpan: HTMLSpanElement;
  readonly sendNowButton: HTMLButtonElement;
  readonly endButton: HTMLButtonElement;
} {
  const toolbar = document.createElement("div");
  toolbar.id = "voice-conversation-bar";
  toolbar.dataset.testid = "voice-conversation-bar";
  toolbar.className = "voice-bar";
  toolbar.setAttribute("role", "toolbar");
  toolbar.setAttribute("aria-label", "Voice conversation controls");
  toolbar.hidden = true;

  const { identityGroup, statusBadge, waveformBars } = buildVoiceIdentityGroup();
  const { muteButton, muteIconHost, muteLabelSpan } = buildVoiceMuteButton();
  const sendNowButton = buildVoiceActionButton({
    id: "voice-bar-send-now",
    className: "voice-bar__btn voice-bar__btn--send",
    ariaLabel: "Send spoken message now",
    title: "Send spoken message now",
    text: "Send now",
    icon: createSendNowIcon(),
  });
  const endButton = buildVoiceActionButton({
    id: "voice-bar-end",
    className: "voice-bar__btn voice-bar__btn--end",
    ariaLabel: "End voice conversation",
    title: "End voice conversation (Esc)",
    text: "End",
    icon: createEndVoiceIcon(),
  });

  const controlsGroup = document.createElement("div");
  controlsGroup.className = "voice-bar__controls";
  controlsGroup.append(muteButton, sendNowButton, endButton);
  toolbar.append(identityGroup, controlsGroup);
  composerElement.insertBefore(toolbar, composerField);

  return {
    toolbar,
    statusBadge,
    waveformBars,
    muteButton,
    muteIconHost,
    muteLabelSpan,
    sendNowButton,
    endButton,
  };
}

function buildVoiceIdentityGroup(): {
  readonly identityGroup: HTMLElement;
  readonly statusBadge: HTMLElement;
  readonly waveformBars: HTMLSpanElement[];
} {
  const identityGroup = document.createElement("div");
  identityGroup.className = "voice-bar__identity";

  const statusDot = document.createElement("span");
  statusDot.className = "voice-bar__dot";
  statusDot.setAttribute("aria-hidden", "true");

  const waveformContainer = document.createElement("div");
  waveformContainer.className = "voice-bar__waveform";
  waveformContainer.setAttribute("aria-hidden", "true");
  const waveformBars: HTMLSpanElement[] = [];
  for (let barIndex = 0; barIndex < WAVEFORM_BAR_WEIGHTS.length; barIndex += 1) {
    const waveformBar = document.createElement("span");
    waveformBar.className = "voice-bar__bar";
    waveformBar.style.setProperty("--bar-scale", "0.22");
    waveformBar.style.setProperty("--bar-opacity", "0.4");
    waveformContainer.appendChild(waveformBar);
    waveformBars.push(waveformBar);
  }

  const statusBadge = document.createElement("span");
  statusBadge.id = "voice-bar-status";
  statusBadge.dataset.testid = "voice-bar-status";
  statusBadge.className = "voice-bar__status";
  statusBadge.setAttribute("role", "status");
  statusBadge.setAttribute("aria-live", "polite");

  identityGroup.append(statusDot, waveformContainer, statusBadge);
  return { identityGroup, statusBadge, waveformBars };
}

function buildVoiceMuteButton(): {
  readonly muteButton: HTMLButtonElement;
  readonly muteIconHost: HTMLSpanElement;
  readonly muteLabelSpan: HTMLSpanElement;
} {
  const muteButton = document.createElement("button");
  muteButton.type = "button";
  muteButton.id = "voice-bar-mute";
  muteButton.dataset.testid = "voice-bar-mute";
  muteButton.className = "voice-bar__btn";
  muteButton.setAttribute("aria-label", "Mute microphone");
  muteButton.setAttribute("aria-pressed", "false");

  const muteIconHost = document.createElement("span");
  muteIconHost.className = "voice-bar__btn-icon";
  muteIconHost.setAttribute("aria-hidden", "true");

  const muteLabelSpan = document.createElement("span");
  muteLabelSpan.setAttribute("aria-hidden", "true");
  muteLabelSpan.textContent = "Mute";

  muteButton.append(muteIconHost, muteLabelSpan);
  return { muteButton, muteIconHost, muteLabelSpan };
}

function buildVoiceActionButton(spec: {
  readonly id: string;
  readonly className: string;
  readonly ariaLabel: string;
  readonly title: string;
  readonly text: string;
  readonly icon: SVGSVGElement;
}): HTMLButtonElement {
  const actionButton = document.createElement("button");
  actionButton.type = "button";
  actionButton.id = spec.id;
  actionButton.dataset.testid = spec.id;
  actionButton.className = spec.className;
  actionButton.setAttribute("aria-label", spec.ariaLabel);
  actionButton.title = spec.title;
  const labelSpan = document.createElement("span");
  labelSpan.textContent = spec.text;
  actionButton.append(spec.icon, labelSpan);
  return actionButton;
}
