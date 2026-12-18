import { makeElement } from "./AstroDom";
import { makeRow, makeSection, rowButton } from "./SettingsRows";
import { SpeakPhase } from "../speech/SpeakPhase";
import type { SpeechState } from "../speech/SpeechState";
import { VOICE_PREVIEW_MESSAGE_ID } from "../speech/SpeechController";
import { NATURAL_SPEECH_SPEED, SPEECH_SPEEDS, VoiceChoice } from "../speech/VoiceChoice";
import { voiceLabel } from "../speech/VoiceLabel";
import type { VoiceModelDetails } from "../speech/VoiceModelDetails";

/** What the Voice group needs from the window: the installed voices, the
 * saved choice, and the speech controller that plays a preview. */
export interface VoiceSettingsHost {
  /** The installed voice models; throws when the engine cannot be reached. */
  listVoiceModels(): Promise<VoiceModelDetails[]>;
  currentVoiceChoice(): VoiceChoice | null;
  chooseVoice(voiceChoice: VoiceChoice): void;
  /** Plays, or stops, a short sample in this voice. */
  previewVoice(voiceChoice: VoiceChoice): void;
  /** Stops an active preview when the user picks a different voice or speed. */
  stopPreview?: () => void;
  /** Calls `listener` with every speech state, for the Preview button. */
  onSpeechStateChange(listener: (speechState: SpeechState) => void): void;
  openModelsPage(): void;
}

const PREVIEW_LABELS: Record<SpeakPhase, string> = {
  [SpeakPhase.RESTING]: "Preview",
  [SpeakPhase.PREPARING]: "Preparing…",
  [SpeakPhase.PLAYING]: "Stop",
  [SpeakPhase.PAUSED]: "Stop",
  [SpeakPhase.NO_VOICE]: "Preview",
  [SpeakPhase.BUSY]: "Busy, try again",
  [SpeakPhase.FAILED]: "Couldn't play",
};

/**
 * The page's "Voice" group: which voice reads answers aloud and how fast,
 * with a preview. Every change is saved as it is made, like the rest of the
 * page, and applies from the next press of Speak.
 */
export class SettingsVoice {
  public readonly element: HTMLElement;
  private readonly document: Document;
  private readonly host: VoiceSettingsHost;
  private voiceModels: VoiceModelDetails[] = [];
  private previewButton: HTMLButtonElement | null = null;
  private previewPhase = SpeakPhase.RESTING;
  /** Each refresh counts up; an answer for an older one is dropped. */
  private refreshCount = 0;

  public constructor(document: Document, host: VoiceSettingsHost) {
    this.document = document;
    this.host = host;
    this.element = makeSection(document, "Voice", "settings-voice");
    host.onSpeechStateChange((speechState) => this.showPreviewState(speechState));
  }

  public async refresh(): Promise<void> {
    this.refreshCount += 1;
    const thisRefresh = this.refreshCount;
    this.showRows(makeRow(this.document, null, makeElement(this.document, "span", "settings__row-value--muted", "Checking…"), null));
    let voiceModels: VoiceModelDetails[];
    try {
      voiceModels = await this.host.listVoiceModels();
    } catch {
      if (thisRefresh === this.refreshCount) {
        this.showEngineSilent();
      }
      return;
    }
    if (thisRefresh !== this.refreshCount) {
      return;
    }
    this.voiceModels = voiceModels;
    this.redraw();
  }

  private showEngineSilent(): void {
    const sentence = "The engine isn't answering, so the voices can't be listed right now.";
    const checkAgain = rowButton(this.document, "settings-voice-check-again", "Check again", () => void this.refresh());
    this.showRows(makeRow(this.document, null, sentence, checkAgain));
  }

  /** The voice the rows show: the saved choice while its model is still
   * installed (falling back to the model's default voice if the saved voice
   * name was removed), otherwise the model the engine would pick. */
  private shownChoice(): VoiceChoice | null {
    const savedChoice = this.host.currentVoiceChoice();
    const savedModel = savedChoice !== null ? this.voiceModels.find((voiceModel) => voiceModel.id === savedChoice.voiceModelID) : undefined;
    if (savedChoice !== null && savedModel !== undefined) {
      const voiceExists = savedModel.voices.length === 0 || savedModel.voices.includes(savedChoice.voiceName);
      return voiceExists
        ? savedChoice
        : new VoiceChoice({ voiceModelID: savedModel.id, voiceName: savedModel.defaultVoice, speed: savedChoice.speed });
    }
    const engineModel = this.voiceModels.find((voiceModel) => voiceModel.id.toLowerCase().includes("kokoro")) ?? this.voiceModels[0];
    return engineModel !== undefined ? new VoiceChoice({ voiceModelID: engineModel.id, voiceName: engineModel.defaultVoice }) : null;
  }

  private redraw(): void {
    const shownChoice = this.shownChoice();
    const shownModel = shownChoice !== null ? this.voiceModels.find((voiceModel) => voiceModel.id === shownChoice.voiceModelID) : undefined;
    if (shownChoice === null || shownModel === undefined) {
      const missingVoice = makeElement(this.document, "span", "settings__row-value--muted", "Not installed. Speak needs a voice to read answers aloud.");
      this.showRows(makeRow(this.document, "Voice", missingVoice, rowButton(this.document, "settings-voice-get", "Get a voice", () => this.host.openModelsPage())));
      return;
    }
    const rows: HTMLElement[] = [];
    if (this.voiceModels.length > 1) {
      rows.push(makeRow(this.document, "Voice model", this.modelPicker(shownModel), null));
    }
    rows.push(this.voiceRow(shownModel, shownChoice), this.speedRow(shownModel, shownChoice));
    this.showRows(...rows);
  }

  private modelPicker(shownModel: VoiceModelDetails): HTMLSelectElement {
    const picker = this.makePicker("settings-voice-model", "Voice model");
    for (const voiceModel of this.voiceModels) {
      picker.append(this.makeOption(voiceModel.id, voiceModel.id, voiceModel.id === shownModel.id));
    }
    picker.addEventListener("change", () => {
      const pickedModel = this.voiceModels.find((voiceModel) => voiceModel.id === picker.value);
      if (pickedModel !== undefined) {
        // A new model starts in its own default voice; a speed it cannot
        // change goes back to the natural pace.
        const keptSpeed = pickedModel.supportsSpeed ? (this.shownChoice()?.speed ?? NATURAL_SPEECH_SPEED) : NATURAL_SPEECH_SPEED;
        this.choose(new VoiceChoice({ voiceModelID: pickedModel.id, voiceName: pickedModel.defaultVoice, speed: keptSpeed }));
      }
    });
    return picker;
  }

  private voiceRow(shownModel: VoiceModelDetails, shownChoice: VoiceChoice): HTMLElement {
    this.previewButton = rowButton(this.document, "settings-voice-preview", PREVIEW_LABELS[this.previewPhase], () => this.host.previewVoice(this.shownChoice() ?? shownChoice));
    this.previewButton.classList.add("settings__voice-preview");
    if (shownModel.voices.length === 0) {
      return makeRow(this.document, "Voice", makeElement(this.document, "span", "settings__row-value--muted", "Chosen by the voice model"), this.previewButton);
    }
    const picker = this.makePicker("settings-voice-name", "Voice");
    for (const voiceName of shownModel.voices) {
      picker.append(this.makeOption(voiceName, voiceLabel(voiceName), voiceName === shownChoice.voiceName));
    }
    picker.addEventListener("change", () => {
      this.choose(new VoiceChoice({ voiceModelID: shownModel.id, voiceName: picker.value, speed: shownChoice.speed }));
    });
    return makeRow(this.document, "Voice", picker, this.previewButton);
  }

  /** The speeds as one group of choices (a radio group, so VoiceOver reads
   * which one is chosen). A model that only reads at its natural pace shows
   * why the group is disabled instead of hiding it. */
  private speedRow(shownModel: VoiceModelDetails, shownChoice: VoiceChoice): HTMLElement {
    const speedGroup = makeElement(this.document, "div", "settings__speed");
    speedGroup.setAttribute("role", "radiogroup");
    speedGroup.setAttribute("aria-label", "Speed");
    for (const speed of SPEECH_SPEEDS) {
      speedGroup.append(this.speedButton(speed, shownModel, shownChoice));
    }
    const speedValue = makeElement(this.document, "div", "settings__speed-value");
    speedValue.append(speedGroup);
    if (!shownModel.supportsSpeed) {
      speedValue.append(makeElement(this.document, "span", "settings__row-value--muted settings__speed-note", "This voice reads only at its natural pace."));
    }
    return makeRow(this.document, "Speed", speedValue, null);
  }

  private speedButton(speed: number, shownModel: VoiceModelDetails, shownChoice: VoiceChoice): HTMLButtonElement {
    const isChosen = (shownModel.supportsSpeed ? shownChoice.speed : NATURAL_SPEECH_SPEED) === speed;
    const speedButton = makeElement(this.document, "button", "settings__speed-option", `${speed}×`);
    speedButton.type = "button";
    speedButton.id = speedButton.dataset.testid = `settings-voice-speed-${speed}`;
    speedButton.setAttribute("role", "radio");
    speedButton.setAttribute("aria-checked", String(isChosen));
    speedButton.disabled = !shownModel.supportsSpeed;
    speedButton.addEventListener("click", () => this.choose(shownChoice.withSpeed(speed)));
    return speedButton;
  }

  /** Saves the choice and redraws, keeping keyboard focus on the control that
   * had it, so changing a voice never drops VoiceOver. */
  private choose(voiceChoice: VoiceChoice): void {
    const focusedID = this.document.activeElement instanceof HTMLElement ? this.document.activeElement.id : "";
    if (this.previewPhase !== SpeakPhase.RESTING) {
      this.host.stopPreview?.();
    }
    this.host.chooseVoice(voiceChoice);
    this.redraw();
    if (focusedID.length > 0) {
      this.document.getElementById(focusedID)?.focus();
    }
  }

  private showPreviewState(speechState: SpeechState): void {
    this.previewPhase = speechState.messageID === VOICE_PREVIEW_MESSAGE_ID ? speechState.phase : SpeakPhase.RESTING;
    if (this.previewButton !== null) {
      this.previewButton.textContent = PREVIEW_LABELS[this.previewPhase];
    }
  }

  private makePicker(testID: string, accessibleName: string): HTMLSelectElement {
    const picker = makeElement(this.document, "select", "settings__picker");
    picker.id = picker.dataset.testid = testID;
    picker.setAttribute("aria-label", accessibleName);
    return picker;
  }

  private makeOption(optionValue: string, optionLabel: string, isSelected: boolean): HTMLOptionElement {
    const option = makeElement(this.document, "option", "", optionLabel);
    option.value = optionValue;
    option.selected = isSelected;
    return option;
  }

  private showRows(...rows: HTMLElement[]): void {
    const heading = this.element.querySelector(".settings__section-title");
    this.element.replaceChildren(...(heading !== null ? [heading] : []), ...rows);
  }
}
