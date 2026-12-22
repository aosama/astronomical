import { makeButton, makeElement, setSiblingsInert } from "./AstroDom";
import type { AstroLibrary } from "./AstroLibrary";
import { AstroMoment, astroLine } from "./AstroLines";
import type { AstroProfile } from "./AstroProfile";
import { buildNameForm } from "./NameForm";
import { buildPrivacyNotePanel } from "./PrivacyNote";
import { SettingsJourney, SettingsStep } from "./SettingsJourney";
import { SettingsModels } from "./SettingsModels";
import { SettingsSharing } from "./SettingsSharing";
import { SettingsVoice } from "./SettingsVoice";
import type { VoiceSettingsHost } from "./SettingsVoice";
import { SettingsInstructions } from "./SettingsInstructions";
import type { GlobalInstructionsHost } from "./SettingsInstructions";
import type { AppearanceSettingsHost } from "./SettingsAppearance";
import type { StyleTheme } from "../themes/StyleTheme";
import type { DeskMode } from "../themes/DeskMode";
import type { ProblemReportClient } from "../daemon/ProblemReportClient";
import type { ReportActions } from "../daemon/ProblemReportCard";
import { buildAboutYouSection, buildAppearanceSection, buildPrivacySection } from "./SettingsSections";
import type { SettingsRowActions } from "./SettingsSections";

/**
 * What Settings asks of its owner. AstroCompanion owns the saved profile:
 * the page only reads it through `currentProfile` and asks for changes, so a
 * change made elsewhere while the page is open (View > Show or Hide Astro) is
 * never overwritten by an older copy. Each save answers whether it reached
 * the disk, so a failed save is shown instead of looking saved.
 */
export interface SettingsCallbacks {
  currentProfile(): AstroProfile;
  saveNickname(typedNickname: string): Promise<boolean>;
  toggleShown(): Promise<boolean>;
  /** Saves the profile as it is now, after an earlier save failed. */
  retrySave(): Promise<boolean>;
  /** Shows the get-started journey again; the page has already closed. */
  replay(): void;
  onClosed(): void;
}

/**
 * Settings: the chat window's few settings on one page, each changed on its
 * own. Opened from the app menu's Settings (⌘,). The name and the privacy
 * note open a screen of their own whose Save, Cancel or Back come back here.
 */
export class SettingsView {
  private readonly overlay: HTMLElement;
  private readonly document: Document;
  private readonly callbacks: SettingsCallbacks;
  private readonly line: HTMLElement;
  private readonly models: SettingsModels;
  private readonly sharing: SettingsSharing;
  private readonly voice: SettingsVoice;
  private readonly instructions: SettingsInstructions | null;
  private readonly appearanceSettings: AppearanceSettingsHost | null;
  private readonly journey = new SettingsJourney();
  private answers: HTMLElement | null = null;
  private saveAlert: HTMLElement | null = null;
  private hasFailedSave = false;

  public constructor(init: {
    overlay: HTMLElement;
    library: AstroLibrary;
    problemReports: ProblemReportClient;
    reportActions: ReportActions;
    voiceSettings: VoiceSettingsHost;
    globalInstructions?: GlobalInstructionsHost;
    appearanceSettings?: AppearanceSettingsHost;
    callbacks: SettingsCallbacks;
  }) {
    this.overlay = init.overlay;
    this.document = init.overlay.ownerDocument;
    this.callbacks = init.callbacks;
    this.line = makeElement(this.document, "p", "astro-screen__line");
    this.line.setAttribute("role", "status");
    this.line.dataset.testid = "settings-says";
    this.models = new SettingsModels(this.document, init.library, {
      say: (moment) => this.say(moment),
      sayPageLine: () => this.say(this.hasFailedSave ? AstroMoment.SAVE_FAILED : AstroMoment.SETTINGS),
      isShowing: () => this.journey.step === SettingsStep.PAGE,
    });
    this.sharing = new SettingsSharing(this.document, init.problemReports, init.reportActions);
    this.voice = new SettingsVoice(this.document, init.voiceSettings);
    this.instructions = init.globalInstructions ? new SettingsInstructions(this.document, init.globalInstructions) : null;
    this.appearanceSettings = init.appearanceSettings ?? null;
    this.overlay.addEventListener("keydown", (keyEvent) => {
      if (keyEvent.key === "Escape") {
        this.escape();
      }
    });
  }

  public get isOpen(): boolean {
    return !this.overlay.hidden;
  }

  public open(): void {
    this.journey.open();
    this.hasFailedSave = false;
    this.overlay.hidden = false;
    setSiblingsInert(this.overlay, true);
    this.render();
  }

  /** Opens the page with a problem report already started, for "Report a
   * problem" in the sidebar's corner menu. */
  public openWithProblemReport(): void {
    this.open();
    void this.sharing.startReport();
  }

  /** The profile changed: redraw the answers in place, leaving the model
   * group's download panels running. */
  public refresh(): void {
    if (this.journey.step === SettingsStep.PAGE) {
      this.redrawAnswers();
    }
  }

  /** A model landed: the models and voice groups check again. */
  public refreshModels(): void {
    if (this.journey.step === SettingsStep.PAGE) {
      void this.models.refresh();
      void this.voice.refresh();
    }
  }

  private profile(): AstroProfile {
    return this.callbacks.currentProfile();
  }

  private say(moment: AstroMoment): void {
    this.line.textContent = astroLine(moment, this.profile().nickname);
  }

  private render(): void {
    const step = this.journey.step;
    this.overlay.dataset.step = step;
    this.models.dispose();
    this.answers = this.saveAlert = null;
    switch (step) {
      case SettingsStep.PAGE:
        this.renderPage();
        break;
      case SettingsStep.NAME:
        this.renderName();
        break;
      case SettingsStep.PRIVACY:
        this.renderPrivacy();
        break;
      case SettingsStep.CLOSED:
        this.close();
        return;
    }
    this.overlay.querySelector<HTMLElement>("input, .settings__ways-out button, .settings__list button:not([disabled]), .settings__step button:not([disabled])")?.focus();
  }

  private renderPage(): void {
    this.say(this.hasFailedSave ? AstroMoment.SAVE_FAILED : AstroMoment.SETTINGS);
    const intro = makeElement(this.document, "div", "settings__intro");
    intro.append(makeElement(this.document, "h1", "settings__title", "Settings"), this.line);
    const list = makeElement(this.document, "div", "settings__list");
    this.saveAlert = this.makeSaveAlert();
    this.answers = makeElement(this.document, "div", "settings__answers");
    list.append(this.saveAlert, this.answers);
    const page = makeElement(this.document, "div", "settings__page");
    page.append(intro, list);
    this.overlay.replaceChildren(this.makeWaysOut(), page);
    this.redrawAnswers();
    void this.models.refresh();
    void this.voice.refresh();
    this.instructions?.refresh();
    void this.sharing.refresh();
  }

  /** The two ways back to the chat, where people look for them: a back link
   * at the top left, as on each setting's own screen, and a close button at
   * the top right, in a row of their own above the scrolling page, so they
   * stay in reach however far down the page is. Every change here is saved as it is made, so there is no
   * "Done" to press: that word suggested something was still waiting to be
   * saved, and on its own it left no visible way back or out. */
  private makeWaysOut(): HTMLElement {
    const backLink = makeButton(this.document, "settings-back-to-chat", "‹ Back to chat", true);
    backLink.addEventListener("click", () => this.closeAndReturn());
    const closeButton = makeButton(this.document, "settings-close", "✕", true);
    closeButton.classList.add("settings__close");
    closeButton.setAttribute("aria-label", "Close Settings");
    closeButton.title = "Close Settings (Esc)";
    closeButton.addEventListener("click", () => this.closeAndReturn());
    const waysOut = makeElement(this.document, "div", "settings__ways-out");
    waysOut.append(backLink, closeButton);
    return waysOut;
  }

  /** Rebuilds the answer groups, keeping keyboard focus on the control that
   * had it, so flipping the switch never drops VoiceOver. */
  private redrawAnswers(): void {
    const answers = this.answers;
    if (answers === null) {
      return;
    }
    const focusedID = this.document.activeElement instanceof HTMLElement ? this.document.activeElement.id : "";
    const profile = this.profile();
    const rowActions = this.rowActions();
    const appearance =
      this.appearanceSettings !== null
        ? {
            host: this.appearanceSettings,
            onStyleThemeSelected: (styleTheme: StyleTheme) => this.selectStyleTheme(styleTheme),
            onDeskModeSelected: (deskMode: DeskMode) => this.selectDeskMode(deskMode),
          }
        : undefined;
    answers.replaceChildren(
      buildAboutYouSection(this.document, profile, rowActions),
      this.models.element,
      this.voice.element,
      ...(this.instructions !== null ? [this.instructions.element] : []),
      buildAppearanceSection(this.document, profile, rowActions, appearance),
      this.sharing.element,
      buildPrivacySection(this.document, rowActions),
    );
    if (focusedID.length > 0) {
      this.document.getElementById(focusedID)?.focus();
    }
  }

  private selectStyleTheme(styleTheme: StyleTheme): void {
    this.appearanceSettings?.setStyleTheme(styleTheme);
  }

  private selectDeskMode(deskMode: DeskMode): void {
    this.appearanceSettings?.setDeskMode?.(deskMode);
  }

  private rowActions(): SettingsRowActions {
    return {
      editName: () => this.advance(() => this.journey.editName()),
      toggleShown: () => void this.showSaveOutcome(this.callbacks.toggleShown()),
      readPrivacyNote: () => this.advance(() => this.journey.readPrivacyNote()),
      replay: () => {
        this.journey.close();
        this.hideOverlay();
        this.callbacks.replay();
      },
    };
  }

  private makeSaveAlert(): HTMLElement {
    const saveAlert = makeElement(this.document, "div", "settings__alert");
    saveAlert.setAttribute("role", "alert");
    saveAlert.dataset.testid = "settings-save-failed";
    const retryButton = makeButton(this.document, "settings-retry-save", "Try again", false);
    retryButton.addEventListener("click", () => void this.showSaveOutcome(this.callbacks.retrySave()));
    saveAlert.append(makeElement(this.document, "span", "", "Your last change wasn't saved on this Mac."), retryButton);
    saveAlert.hidden = !this.hasFailedSave;
    return saveAlert;
  }

  /** Shows whether a save reached the disk. The change stays on screen
   * either way; the alert says it is not kept yet and offers to try again. */
  private async showSaveOutcome(saving: Promise<boolean>): Promise<void> {
    const isSaved = await saving;
    this.hasFailedSave = !isSaved;
    if (this.journey.step !== SettingsStep.PAGE) {
      return;
    }
    if (this.saveAlert !== null) {
      this.saveAlert.hidden = isSaved;
    }
    this.say(isSaved ? AstroMoment.SETTINGS : AstroMoment.SAVE_FAILED);
  }

  private renderName(): void {
    this.say(AstroMoment.ASK_NAME);
    const cancelButton = makeButton(this.document, "settings-name-cancel", "Cancel", true);
    cancelButton.addEventListener("click", () => this.advance(() => this.journey.backToPage()));
    const nameForm = buildNameForm(this.document, {
      fieldID: "settings-nickname",
      nickname: this.profile().nickname,
      confirmButton: makeButton(this.document, "settings-name-save", "Save", false),
      secondaryButton: cancelButton,
      onSubmit: (typedNickname) => this.saveAndReturn(this.callbacks.saveNickname(typedNickname)),
    });
    this.showStep(nameForm);
  }

  private renderPrivacy(): void {
    this.say(AstroMoment.PRIVACY);
    const backButton = makeButton(this.document, "settings-privacy-back", "Back to Settings", false);
    backButton.addEventListener("click", () => this.advance(() => this.journey.backToPage()));
    const actionRow = makeElement(this.document, "div", "astro-screen__actions");
    actionRow.append(backButton);
    this.showStep(buildPrivacyNotePanel(this.document), actionRow);
  }

  /** A setting's own screen: the way back, the page's line, and the controls. */
  private showStep(...controls: HTMLElement[]): void {
    const backLink = makeButton(this.document, "settings-back", "‹ Settings", true);
    backLink.classList.add("settings__back");
    backLink.addEventListener("click", () => this.advance(() => this.journey.backToPage()));
    const stage = makeElement(this.document, "div", "astro-screen__stage");
    stage.append(this.line);
    const controlArea = makeElement(this.document, "div", "astro-screen__controls");
    controlArea.append(...controls);
    const step = makeElement(this.document, "div", "settings__step");
    step.append(stage, controlArea);
    this.overlay.replaceChildren(backLink, step);
  }

  private saveAndReturn(saving: Promise<boolean>): void {
    this.advance(() => this.journey.backToPage());
    void this.showSaveOutcome(saving);
  }

  private advance(move: () => void): void {
    move();
    this.render();
  }

  private escape(): void {
    this.journey.escape();
    this.render();
  }

  private closeAndReturn(): void {
    this.journey.close();
    this.render();
  }

  private close(): void {
    this.hideOverlay();
    this.callbacks.onClosed();
  }

  private hideOverlay(): void {
    this.instructions?.flush();
    this.models.dispose();
    void this.sharing.discardReport();
    this.overlay.hidden = true;
    setSiblingsInert(this.overlay, false);
  }
}
