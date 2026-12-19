/** The buttons that hand a file over: what the open panel accepts, and the
 * words put before the file's place in the message field. */
const HAND_OVER_BY_LAUNCHER_SKILL: Readonly<Record<string, { kind: "file" | "picture"; words: string }>> = {
  look: { kind: "picture", words: "Describe this photo" },
  read: { kind: "file", words: "Summarise this file" },
};

/**
 * Astro's part of the message field: the skill buttons inside it. Nothing is
 * sent until the person presses Send. Astro itself is not drawn here: the
 * field is where people type, and a figure beside it only crowded the words.
 *
 * The eye and paper buttons open the open panel at once; the picked file is
 * read by the app and attached to the message (AstroCompanion), with starter
 * words ("Summarise this file") in an empty field. Attaching works with any
 * chat model, tools or not, so the buttons are always offered.
 */
export class AstroComposerChrome {
  private readonly launchers: HTMLElement;
  private readonly chooseFileToHandOver: (kind: "file" | "picture") => Promise<Record<string, string>>;
  private readonly onHandedOverFile: (starterWords: string, chosenPath: string) => void;
  private isShown = false;

  public constructor(init: {
    launchers: HTMLElement;
    /** Shows the host's open panel for the shown conversation and answers as
     * `SessionBridge.chooseFileToHandOver` does. */
    chooseFileToHandOver: (kind: "file" | "picture") => Promise<Record<string, string>>;
    /** A file was handed over: its place, and the starter words for an
     * empty field. */
    onHandedOverFile: (starterWords: string, chosenPath: string) => void;
  }) {
    this.launchers = init.launchers;
    this.chooseFileToHandOver = init.chooseFileToHandOver;
    this.onHandedOverFile = init.onHandedOverFile;
    this.launchers.addEventListener("click", (clickEvent) => void this.launch(clickEvent));
  }

  public show(): void {
    this.isShown = true;
    this.launchers.hidden = false;
  }

  public hide(): void {
    this.isShown = false;
    this.launchers.hidden = true;
  }

  private async launch(clickEvent: Event): Promise<void> {
    const launcher = clickEvent.target instanceof Element ? clickEvent.target.closest<HTMLElement>("[data-skill]") : null;
    const launcherSkill = launcher !== null ? launcher.dataset.skill ?? "" : "";
    const handOver = HAND_OVER_BY_LAUNCHER_SKILL[launcherSkill];
    if (this.isShown && handOver !== undefined) {
      await this.handOverFile(handOver.kind, handOver.words);
    }
  }

  /** A cancelled panel, or one the host could not show, leaves the field as
   * it was: nothing was handed over, so there is nothing to ask about. */
  private async handOverFile(kind: "file" | "picture", starterWords: string): Promise<void> {
    const handOverAnswer = await this.chooseFileToHandOver(kind).catch(() => ({}) as Record<string, string>);
    const chosenPath = handOverAnswer["path"];
    if (handOverAnswer["outcome"] === "chosen" && chosenPath !== undefined && chosenPath.length > 0) {
      this.onHandedOverFile(starterWords, chosenPath);
    }
  }
}
