import type { ProblemReportClient } from "../daemon/ProblemReportClient";
import type { ReportActions } from "../daemon/ProblemReportCard";
import type { SessionBridge } from "../bridge/SessionBridge";
import type { AstroLibrary } from "./AstroLibrary";
import { AstroHomeView } from "./AstroHomeView";
import { GROUND_CONTROL_NAME } from "../groundcontrol/GroundControl";
import { AstroProfile } from "./AstroProfile";
import { GetStartedView } from "./GetStartedView";
import { EngineWatch } from "./EngineWatch";
import { SettingsView } from "./SettingsView";
import type { GlobalInstructionsHost } from "./SettingsInstructions";
import type { AppearanceSettingsHost } from "./SettingsAppearance";
import type { VoiceSettingsHost } from "./SettingsVoice";
import { AstroComposerChrome } from "./AstroComposerChrome";
import { TranscriptPersona } from "../transcript/TranscriptPersona";
import type { DeskMode } from "../themes/DeskMode";

/**
 * Astro's place in Thin Talk: loads what Astro remembers, opens the
 * get-started journey for a newcomer, shows Astro's home in empty
 * conversations, opens Settings (⌘,), answers the View menu's "Show or Hide
 * Astro", and fills the message field when a card or idea is picked.
 *
 * It is the one owner of the saved profile: every view asks it for changes,
 * and it redraws all of them from the one copy.
 *
 * Chat itself is untouched: Astro only ever prepares a message, and the
 * controller sends it exactly as if it had been typed.
 */
export class AstroCompanion {
  private readonly bridge: SessionBridge;
  private readonly library: AstroLibrary;
  private readonly composerField: HTMLTextAreaElement;
  private readonly applyPresentation: (persona: TranscriptPersona) => void;
  private readonly composerChrome: AstroComposerChrome;
  private readonly getStarted: GetStartedView;
  private readonly home: AstroHomeView;
  private readonly settings: SettingsView;
  private readonly engineWatch: EngineWatch;
  private profile = AstroProfile.newcomer();
  /** Serializes profile writes so rapid updates land on disk in order. */
  private pendingProfileSave: Promise<void> | null = null;
  /** False until start() has read the saved profile; see openSettings. */
  private hasLoadedProfile = false;
  /** Settings was asked for before the profile was read, as when the menu
   * bar's "Settings…" opens a new chat window; start() opens it then. */
  private opensSettingsAfterLoad = false;
  private isHelperConversationShown = false;
  private readonly nameListeners: Array<(nickname: string) => void> = [];
  private readonly attachHandedOverFile: ((chosenPath: string) => Promise<boolean>) | null;

  public constructor(init: {
    bridge: SessionBridge;
    library: AstroLibrary;
    /** Starts and dismisses the report Settings offers to write. */
    problemReports: ProblemReportClient;
    /** Copies a report or opens the page it is posted on. */
    reportActions: ReportActions;
    /** The voices Settings lists, the saved choice and the preview player. */
    voiceSettings: VoiceSettingsHost;
    /** Optional global custom instructions saved in preferences. */
    globalInstructions?: GlobalInstructionsHost;
    /** Optional Style Theme preference reader and writer for Settings -> Appearance. */
    appearanceSettings?: AppearanceSettingsHost;
    getStartedOverlay: HTMLElement;
    settingsOverlay: HTMLElement;
    emptyState: HTMLElement;
    /** Home's ideas, follow-up area and privacy line, below the message field. */
    homeBelowComposer: HTMLElement;
    composerField: HTMLTextAreaElement;
    skillLaunchers: HTMLElement;
    /** Shows the window classic or with Astro; see applyAstroPresentation. */
    applyPresentation: (persona: TranscriptPersona) => void;
    /** A model Astro downloaded has landed: the chat window re-reads its models. */
    onModelInstalled: () => void;
    /** Asks the host to restart the engine; null where the host cannot. */
    restartEngine: (() => void) | null;
    /** Opens the Models page, where every downloadable model is listed. */
    openModelsPage: () => void;
    /** The conversation the window shows, which a file handed over by the
     * eye or paper button belongs to. */
    shownConversationID: () => string | null;
    /** Reads a handed-over file and attaches it to the message being written;
     * true when attached. Without it, the file's place is typed instead. */
    attachHandedOverFile?: (chosenPath: string) => Promise<boolean>;
  }) {
    this.bridge = init.bridge;
    this.library = init.library;
    this.composerField = init.composerField;
    this.applyPresentation = init.applyPresentation;
    this.attachHandedOverFile = init.attachHandedOverFile ?? null;
    this.engineWatch = new EngineWatch(init.library);
    this.composerChrome = new AstroComposerChrome({
      launchers: init.skillLaunchers,
      chooseFileToHandOver: (kind) => init.bridge.chooseFileToHandOver(init.shownConversationID() ?? "", kind),
      onHandedOverFile: (starterWords, chosenPath) => void this.prepareHandedOverFile(starterWords, chosenPath),
    });
    this.getStarted = new GetStartedView({
      overlay: init.getStartedOverlay,
      library: init.library,
      engineWatch: this.engineWatch,
      restartEngine: init.restartEngine,
      openModelsPage: init.openModelsPage,
      onFinished: () => this.finishGetStarted(),
    });
    this.home = new AstroHomeView({
      emptyState: init.emptyState,
      belowComposer: init.homeBelowComposer,
      library: init.library,
      onStarterPrompt: (prompt) => this.prepareMessage(prompt),
    });
    this.settings = this.makeSettings(
      init.settingsOverlay,
      init.library,
      init.problemReports,
      init.reportActions,
      init.voiceSettings,
      init.globalInstructions,
      init.appearanceSettings,
    );
    init.library.onModelInstalled(() => this.welcomeNewModel(init.onModelInstalled));
  }

  /** The person came back to the window: a model may have been installed
   * somewhere else meanwhile, which the first-run screen needs to hear. */
  public personReturned(): void {
    void this.getStarted.noticeModelInstalledElsewhere();
  }

  /** A new chat or image model changes what home offers, so home is redrawn
   * once the chat window has heard about the model. */
  private welcomeNewModel(onModelInstalled: () => void): void {
    onModelInstalled();
    if (this.profile.isAstroShown) {
      this.home.show(this.profile);
    }
    this.settings.refreshModels();
  }

  /** Reads the saved profile; a newcomer starts the get-started journey. A profile
   * the host cannot read counts as a newcomer, which at worst replays the
   * welcome once. */
  public async start(): Promise<void> {
    try {
      this.profile = AstroProfile.fromPlain(await this.bridge.loadAstroProfile());
    } catch {
      this.profile = AstroProfile.newcomer();
    }
    this.presentProfile();
    void this.followEngineStart();
    if (!this.profile.hasFinishedGetStarted) {
      await this.openGetStarted();
    }
    // Only now: a newcomer's journey is open, so Settings stays ignored.
    this.hasLoadedProfile = true;
    if (this.opensSettingsAfterLoad) {
      this.opensSettingsAfterLoad = false;
      this.openSettings();
    }
  }

  /** Settings (⌘,). Ignored while the get-started journey is open, which
   * covers the window. Before the saved profile is read it waits, because
   * the page would show a newcomer's blank answers and a newcomer's journey
   * could then open underneath it. */
  public openSettings(): void {
    if (!this.hasLoadedProfile) {
      this.opensSettingsAfterLoad = true;
      return;
    }
    if (this.getStarted.isOpen || this.settings.isOpen) {
      return;
    }
    this.settings.open();
  }

  /** Settings with a problem report already started, for "Report a
   * problem" in the sidebar's corner menu. Before the saved profile is read
   * it opens plain Settings the way ⌘, does. */
  public openProblemReport(): void {
    if (!this.hasLoadedProfile || this.getStarted.isOpen || this.settings.isOpen) {
      this.openSettings();
      return;
    }
    this.settings.openWithProblemReport();
  }

  /** The conversation Ground Control answers, or "" before the first one. */
  public get groundControlConversationID(): string {
    return this.profile.groundControlConversationID;
  }

  /** Remembers which conversation is Ground Control's, in this launch and
   * the next, so "Get help" returns to it. */
  public rememberGroundControlConversation(conversationID: string): void {
    void this.remember(this.profile.withGroundControlConversation(conversationID));
  }

  /** The window moved to or from Ground Control's conversation: the name
   * beside each answer, the message field's words and home follow. */
  public showHelperConversation(isHelperConversation: boolean): void {
    if (isHelperConversation === this.isHelperConversationShown) {
      return;
    }
    this.isHelperConversationShown = isHelperConversation;
    this.presentProfile();
  }

  /** Calls `listener` with the person's name now and whenever it changes,
   * for the sidebar's corner. */
  public onNameChange(listener: (nickname: string) => void): void {
    this.nameListeners.push(listener);
    listener(this.profile.nickname);
  }

  /** Refreshes Settings in place when a window preference changes externally
   * (such as preferences finishing initial load while Settings is open). */
  public refreshSettings(): void {
    this.settings.refresh();
  }

  /** Updates Astro's home ideas and prompt when the active Desk Mode changes. */
  public setDeskMode(deskMode: DeskMode): void {
    this.home.setDeskMode(deskMode);
  }

  /** Places a suggested follow-up prompt into the composer field and focuses it. */
  public fillStarterPrompt(prompt: string): void {
    this.prepareMessage(prompt);
  }

  private makeSettings(
    overlay: HTMLElement,
    library: AstroLibrary,
    problemReports: ProblemReportClient,
    reportActions: ReportActions,
    voiceSettings: VoiceSettingsHost,
    globalInstructions?: GlobalInstructionsHost,
    appearanceSettings?: AppearanceSettingsHost,
  ): SettingsView {
    return new SettingsView({
      overlay,
      library,
      problemReports,
      reportActions,
      voiceSettings,
      globalInstructions,
      appearanceSettings,
      callbacks: {
        currentProfile: () => this.profile,
        saveNickname: (typedNickname) => this.remember(this.profile.withNickname(typedNickname)),
        toggleShown: () => this.rememberShown(!this.profile.isAstroShown),
        retrySave: () => this.remember(this.profile),
        replay: () => void this.replayGetStarted(),
        onClosed: () => this.composerField.focus(),
      },
    });
  }

  /** Settings' last row: the welcome from the start, with Astro brought
   * back if hidden. */
  private async replayGetStarted(): Promise<void> {
    void this.rememberShown(true);
    await this.openGetStarted();
  }

  /** The Focus switch. */
  public toggleShown(): void {
    void this.rememberShown(!this.profile.isAstroShown);
  }

  private rememberShown(isAstroShown: boolean): Promise<boolean> {
    return this.remember(this.profile.withAstroShown(isAstroShown));
  }

  private async openGetStarted(): Promise<void> {
    this.getStarted.open(await this.engineWatch.ask());
  }

  /** A window opened while the engine is still starting drew home and
   * Settings without knowing whether a chat model is installed. When the
   * engine first answers they are drawn again, so a Mac without one gets
   * its offer instead of silence. */
  private async followEngineStart(): Promise<void> {
    if ((await this.engineWatch.ask()) !== null) {
      return;
    }
    this.engineWatch.onceAnswered(() => {
      if (this.profile.isAstroShown) {
        this.home.show(this.profile);
      }
      this.settings.refreshModels();
    });
  }

  /** The journey ends in an empty chat with the caret in the message field. */
  private finishGetStarted(): void {
    void this.remember(this.profile.withGetStartedFinished());
    this.composerField.focus();
  }

  private presentProfile(): void {
    this.settings.refresh();
    for (const nameListener of this.nameListeners) {
      nameListener(this.profile.nickname);
    }
    // The helper's conversation always shows who is answering, even for
    // someone who turned Astro off for a plain chat window.
    const helperName = this.isHelperConversationShown ? GROUND_CONTROL_NAME : null;
    this.applyPresentation(
      new TranscriptPersona({ isAstroShown: this.profile.isAstroShown || helperName !== null, nickname: this.profile.nickname, helperName }),
    );
    if (helperName !== null) {
      this.home.showHelper(this.profile, helperName);
      this.composerChrome.hide();
      return;
    }
    if (this.profile.isAstroShown) {
      this.home.show(this.profile);
      this.composerChrome.show();
      return;
    }
    this.home.hide();
    this.composerChrome.hide();
  }

  /** Puts a starter question in the message field the way typing would (the
   * input event lets the composer enable Send), after anything already typed
   * rather than over it, and leaves the caret at the end, ready to edit. */
  /** The picked file is read and attached, so the model answers from its
   * words rather than being handed a path it might refuse to open. Words the
   * person already typed say what to do with it ("Fix the grammar in this"),
   * so the starter words go only into an empty field. A host that cannot
   * attach falls back to typing the file's place, as before. */
  private async prepareHandedOverFile(starterWords: string, chosenPath: string): Promise<void> {
    const hasDraft = this.composerField.value.trim().length > 0;
    if (this.attachHandedOverFile === null) {
      this.prepareMessage(hasDraft ? chosenPath : `${starterWords}: ${chosenPath}`);
      return;
    }
    if (!(await this.attachHandedOverFile(chosenPath))) {
      return;
    }
    if (hasDraft) {
      this.composerField.focus();
      return;
    }
    this.prepareMessage(starterWords);
  }

  private prepareMessage(prompt: string): void {
    const draft = this.composerField.value.trimEnd();
    this.composerField.value = draft.length > 0 ? `${draft} ${prompt}` : prompt;
    const pageWindow = this.composerField.ownerDocument.defaultView;
    if (pageWindow !== null) {
      this.composerField.dispatchEvent(new pageWindow.Event("input", { bubbles: true }));
    }
    this.composerField.focus();
    const caretPosition = this.composerField.value.length;
    this.composerField.setSelectionRange(caretPosition, caretPosition);
  }

  /** Whether the person already answered the one-time community invitation. */
  public get hasAnsweredCommunityInvite(): boolean {
    return this.profile.hasAnsweredCommunityInvite;
  }

  /** Remembers the answer, in this launch and the next. */
  public recordCommunityInviteAnswered(): void {
    void this.remember(this.profile.withCommunityInviteAnswered());
  }

  /** Keeps a change and redraws every view from it at once, then answers
   * whether it reached the disk. Writes start immediately when idle and chain
   * behind any in-flight save so rapid changes never land out of order. */
  private async remember(profile: AstroProfile): Promise<boolean> {
    this.profile = profile;
    this.presentProfile();
    const plainProfile = profile.toPlain();
    let trackedSave: Promise<void> | null = null;
    const runSave = async (): Promise<boolean> => {
      try {
        await this.bridge.saveAstroProfile(plainProfile);
        return true;
      } catch {
        return false;
      } finally {
        if (this.pendingProfileSave === trackedSave) {
          this.pendingProfileSave = null;
        }
      }
    };
    const previousSave = this.pendingProfileSave;
    const writePromise = previousSave === null ? runSave() : previousSave.then(runSave);
    trackedSave = writePromise.then(() => undefined);
    this.pendingProfileSave = trackedSave;
    return writePromise;
  }
}
