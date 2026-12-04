import { SkillCardKind, skillCard } from "./SkillCard";

/** The launcher buttons' data-skill values and the card each one stands for. */
const CARD_BY_LAUNCHER_SKILL: Readonly<Record<string, SkillCardKind>> = {
  pictures: SkillCardKind.PICTURES,
  look: SkillCardKind.LOOK,
  read: SkillCardKind.READ,
};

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
 * The eye and paper buttons open the open panel at once, and the picked
 * file's place goes into the field after the starter words ("Summarise this
 * file: ~/Documents/essay.docx"), or after the words the person already
 * typed (AstroCompanion), so the person sees exactly what they handed
 * over and the model reads an ordinary message naming a file. They no longer
 * depend on the model choosing to open a picker. Draw fills the field with
 * its starter question (SkillCard.ts).
 */
export class AstroComposerChrome {
  private readonly launchers: HTMLElement;
  private readonly onStarterPrompt: (prompt: string) => void;
  private readonly hasImageModel: () => Promise<boolean>;
  private readonly onNeedsImageModel: () => void;
  private readonly chooseFileToHandOver: (kind: "file" | "picture") => Promise<Record<string, string>>;
  private readonly onHandedOverFile: (starterWords: string, chosenPath: string) => void;
  private isShown = false;

  public constructor(init: {
    launchers: HTMLElement;
    onStarterPrompt: (prompt: string) => void;
    /** Whether an image model is installed, asked before Draw fills the field. */
    hasImageModel: () => Promise<boolean>;
    /** Draw was pressed with no image model: offer its download instead. */
    onNeedsImageModel: () => void;
    /** Shows the host's open panel for the shown conversation and answers as
     * `SessionBridge.chooseFileToHandOver` does. */
    chooseFileToHandOver: (kind: "file" | "picture") => Promise<Record<string, string>>;
    /** A file was handed over: its place, and the starter words for an
     * empty field. */
    onHandedOverFile: (starterWords: string, chosenPath: string) => void;
  }) {
    this.launchers = init.launchers;
    this.onStarterPrompt = init.onStarterPrompt;
    this.hasImageModel = init.hasImageModel;
    this.onNeedsImageModel = init.onNeedsImageModel;
    this.chooseFileToHandOver = init.chooseFileToHandOver;
    this.onHandedOverFile = init.onHandedOverFile;
    this.launchers.addEventListener("click", (clickEvent) => void this.launch(clickEvent));
  }

  /** The eye and paper buttons only make sense when the chosen chat model
   * may use tools: a handed-over file is read by a tool, so without them the
   * model could only say it cannot open files. The same rule decides whether
   * a turn is offered the file tools (`ToolCatalog.toolsForTurn`). */
  public showFileHandOver(canReadHandedOverFiles: boolean): void {
    for (const launcherSkill of Object.keys(HAND_OVER_BY_LAUNCHER_SKILL)) {
      const launcher = this.launchers.querySelector<HTMLElement>(`[data-skill="${launcherSkill}"]`);
      if (launcher !== null) {
        launcher.hidden = !canReadHandedOverFiles;
      }
    }
  }

  public show(): void {
    this.isShown = true;
    this.launchers.hidden = false;
  }

  public hide(): void {
    this.isShown = false;
    this.launchers.hidden = true;
  }

  /** A drawing request with no image model would only make the chat model
   * say it cannot draw, so Draw offers the image model's download instead. */
  private async launch(clickEvent: Event): Promise<void> {
    const launcher = clickEvent.target instanceof Element ? clickEvent.target.closest<HTMLElement>("[data-skill]") : null;
    const launcherSkill = launcher !== null ? launcher.dataset.skill ?? "" : "";
    const handOver = HAND_OVER_BY_LAUNCHER_SKILL[launcherSkill];
    if (this.isShown && handOver !== undefined) {
      await this.handOverFile(handOver.kind, handOver.words);
      return;
    }
    const cardKind = CARD_BY_LAUNCHER_SKILL[launcherSkill];
    if (!this.isShown || cardKind === undefined) {
      return;
    }
    if (cardKind === SkillCardKind.PICTURES && !(await this.hasImageModel())) {
      this.onNeedsImageModel();
      return;
    }
    const starterPrompt = skillCard(cardKind).starterPrompt;
    if (starterPrompt !== null) {
      this.onStarterPrompt(starterPrompt);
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
