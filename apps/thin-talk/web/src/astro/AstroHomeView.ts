import { makeElement } from "./AstroDom";
import type { AstroLibrary } from "./AstroLibrary";
import { AstroMoment, HomeIdeaKind, astroLine, homeIdeasForDeskMode, homePromptForDeskMode } from "./AstroLines";
import type { HomeIdea } from "./AstroLines";
import type { AstroProfile } from "./AstroProfile";
import { DEFAULT_DESK_MODE } from "../themes/DeskMode";
import type { DeskMode } from "../themes/DeskMode";
import { ChatModelDownloadPanel } from "./ChatModelDownloadPanel";
import { ImageModelOffer } from "./ImageModelOffer";
import { SkillCardKind } from "./SkillCard";
import { SKILL_GLYPH_PATHS, WORK_FOLDER_GLYPH_PATH } from "./SkillGlyphs";

/** Prefix for home's control ids, distinct from the get-started journey's "astro". */
const ID_PREFIX = "astro-home";

/** The line under the ideas. It is the reason people install Astronomical,
 * so it sits where they type rather than in Settings alone. */
const PRIVACY_LINE = "Runs on this Mac. Nothing you type leaves it.";

/** Each idea is drawn with its skill glyph, matching the composer button
 * wherever one exists (Look, Read, and the work folder). */
const GLYPH_PATH_BY_IDEA_KIND: Readonly<Record<HomeIdeaKind, string>> = {
  [HomeIdeaKind.WRITE]: SKILL_GLYPH_PATHS[SkillCardKind.CHAT],
  [HomeIdeaKind.PICTURES]: SKILL_GLYPH_PATHS[SkillCardKind.PICTURES],
  [HomeIdeaKind.LOOK]: SKILL_GLYPH_PATHS[SkillCardKind.LOOK],
  [HomeIdeaKind.READ]: SKILL_GLYPH_PATHS[SkillCardKind.READ],
  [HomeIdeaKind.FOLDER]: WORK_FOLDER_GLYPH_PATH,
};

/** What people most often ask the helper, each one a question it can answer
 * by reading the guide and looking at the app. */
const HELPER_IDEAS: readonly HomeIdea[] = [
  { kind: HomeIdeaKind.WRITE, prompt: "Is everything working as it should?", needsImageModel: false },
  { kind: HomeIdeaKind.WRITE, prompt: "Which model is best for this Mac?", needsImageModel: false },
  { kind: HomeIdeaKind.READ, prompt: "Help me connect a coding tool to Astronomical", needsImageModel: false },
  { kind: HomeIdeaKind.WRITE, prompt: "Replies are slow. What can I do?", needsImageModel: false },
];

/**
 * Astro's home: what an empty conversation looks like once Astro is shown.
 *
 * The greeting sits in Thin Talk's empty-state section, above the message
 * field; the ideas, the follow-up area and the privacy line sit in the slot
 * below the field. While home shows, the stylesheet lifts the field to the
 * middle of the window between the two (astro.css), so the eye goes from the
 * greeting straight to where the person types. Every idea only fills the
 * message field, so the person always sends.
 */
export class AstroHomeView {
  private readonly emptyState: HTMLElement;
  private readonly belowComposer: HTMLElement;
  private readonly document: Document;
  private readonly library: AstroLibrary;
  private readonly onStarterPrompt: (prompt: string) => void;
  private readonly home: HTMLElement;
  private readonly greeting: HTMLElement;
  private readonly prompt: HTMLElement;
  private readonly ideas: HTMLElement;
  private readonly followUp: HTMLElement;
  private profile: AstroProfile | null = null;
  private deskMode: DeskMode = DEFAULT_DESK_MODE;
  private isShowingHelper = false;
  /** The download panel in the follow-up area, stopped when it is replaced. */
  private followUpPanel: { dispose(): void } | null = null;

  public constructor(init: { emptyState: HTMLElement; belowComposer: HTMLElement; library: AstroLibrary; onStarterPrompt: (prompt: string) => void }) {
    this.emptyState = init.emptyState;
    this.belowComposer = init.belowComposer;
    this.document = init.emptyState.ownerDocument;
    this.library = init.library;
    this.onStarterPrompt = init.onStarterPrompt;
    this.home = makeElement(this.document, "div", "astro-home");
    this.home.dataset.testid = "astro-home";
    this.home.hidden = true;
    this.greeting = makeElement(this.document, "h1", "astro-home__greeting");
    this.prompt = makeElement(this.document, "p", "astro-home__prompt");
    this.prompt.dataset.testid = "astro-home-prompt";
    this.ideas = makeElement(this.document, "div", "astro-home__ideas");
    this.ideas.setAttribute("role", "group");
    this.ideas.setAttribute("aria-label", "Ideas to try");
    this.followUp = makeElement(this.document, "div", "astro-home__follow-up");
    this.followUp.setAttribute("role", "status");
    this.home.append(this.greeting, this.prompt);
    this.emptyState.prepend(this.home);
    const privacyNote = makeElement(this.document, "p", "astro-home__privacy", PRIVACY_LINE);
    this.belowComposer.replaceChildren(this.ideas, this.followUp, privacyNote);
    this.belowComposer.hidden = true;
  }

  public setDeskMode(deskMode: DeskMode): void {
    if (deskMode === this.deskMode) {
      return;
    }
    this.deskMode = deskMode;
    if (this.profile !== null && !this.home.hidden && !this.isShowingHelper) {
      this.prompt.textContent = homePromptForDeskMode(this.deskMode);
      this.renderIdeas(homeIdeasForDeskMode(this.deskMode, new Date()));
    }
  }

  public show(profile: AstroProfile): void {
    this.profile = profile;
    this.isShowingHelper = false;
    this.emptyState.classList.add("empty-state--astro");
    this.home.hidden = false;
    this.belowComposer.hidden = false;
    this.greeting.textContent = astroLine(AstroMoment.HOME_GREETING, profile.nickname);
    this.prompt.textContent = homePromptForDeskMode(this.deskMode);
    this.renderIdeas(homeIdeasForDeskMode(this.deskMode, new Date()));
    this.replaceFollowUp(null);
    void this.offerChatModelIfMissing(profile);
  }

  /** Ground Control's home: an empty helper conversation says who the helper
   * is and offers the things people most often need help with. */
  public showHelper(profile: AstroProfile, helperName: string): void {
    this.profile = profile;
    this.isShowingHelper = true;
    this.emptyState.classList.add("empty-state--astro");
    this.home.hidden = false;
    this.belowComposer.hidden = false;
    this.greeting.textContent = helperName;
    this.prompt.textContent = "Help with setting up Astronomical, fixing a problem, or connecting a coding tool.";
    this.renderIdeas(HELPER_IDEAS);
    this.replaceFollowUp(null);
    void this.offerChatModelIfMissing(profile);
  }

  public hide(): void {
    this.profile = null;
    this.isShowingHelper = false;
    this.replaceFollowUp(null);
    this.emptyState.classList.remove("empty-state--astro");
    this.home.hidden = true;
    this.belowComposer.hidden = true;
  }

  /** Puts new content in the follow-up area, stopping the panel it replaces.
   * While home offers a chat model itself, the classic "add one from the
   * Models page" notice under it is hidden (see astro.css), since it would
   * say the same thing twice. */
  private replaceFollowUp(panel: { dispose(): void } | null, ...content: HTMLElement[]): void {
    this.followUpPanel?.dispose();
    this.followUpPanel = panel;
    this.followUp.replaceChildren(...content);
    this.emptyState.classList.toggle("empty-state--astro-offers-chat-model", panel instanceof ChatModelDownloadPanel);
  }

  private renderIdeas(ideas: readonly HomeIdea[]): void {
    this.ideas.replaceChildren(...ideas.map((idea, ideaIndex) => this.ideaChip(idea, ideaIndex)));
  }

  /** A quiet chip: the kind's glyph in the secondary ink, then the request in
   * plain words. The glyph path is a fixed constant from SkillGlyphs, never
   * model or user text, and the words go in through textContent. */
  private ideaChip(idea: HomeIdea, ideaIndex: number): HTMLButtonElement {
    const usesIndexedTestID = !this.isShowingHelper && this.deskMode !== "studio";
    const testID = usesIndexedTestID ? `${ID_PREFIX}-idea-${idea.kind}-${ideaIndex}` : `${ID_PREFIX}-idea-${idea.kind}`;
    const chip = makeElement(this.document, "button", "astro-idea");
    chip.type = "button";
    chip.id = testID;
    chip.dataset.testid = testID;
    chip.dataset.prompt = idea.prompt;
    chip.innerHTML = `<svg class="astro-idea__glyph" viewBox="0 0 24 24" aria-hidden="true"><path d="${GLYPH_PATH_BY_IDEA_KIND[idea.kind]}"/></svg>`;
    chip.append(makeElement(this.document, "span", "astro-idea__words", idea.prompt));
    chip.addEventListener("click", () => void this.chooseIdea(idea));
    return chip;
  }

  /** Fills the message field with the idea, unless it asks for a picture on
   * a Mac with no image model: sent as it is, that prompt ends in a failed
   * drawing, so the chip offers the image model instead. */
  private async chooseIdea(idea: HomeIdea): Promise<void> {
    const profile = this.profile;
    if (profile !== null && idea.needsImageModel && !(await this.library.hasImageModel())) {
      this.offerImageModel(profile, idea.prompt);
      return;
    }
    this.onStarterPrompt(idea.prompt);
  }

  /** A person who skipped the get-started journey on a Mac with no chat
   * model still needs a way to get one, so home offers the download itself. */
  private async offerChatModelIfMissing(profile: AstroProfile): Promise<void> {
    if ((await this.library.hasChatModel()) !== false || this.profile !== profile) {
      return;
    }
    const reply = makeElement(this.document, "p", "astro-home__reply", astroLine(AstroMoment.NEEDS_CHAT_MODEL, profile.nickname));
    const downloadPanel = new ChatModelDownloadPanel(this.document, ID_PREFIX, this.library, {
      canSkip: false,
      openModelsPage: null,
      say: (moment) => {
        reply.textContent = astroLine(moment, profile.nickname);
      },
      isShowing: () => !this.home.hidden,
      // The chat window learns of the new model through AstroLibrary's install
      // notice, which also redraws this home; nothing more to do here.
      onChatModelArrived: () => undefined,
      onContinue: () => this.replaceFollowUp(null),
    });
    this.replaceFollowUp(downloadPanel, reply, downloadPanel.element);
    await downloadPanel.loadOffer();
  }

  /** `promptOnceReady` is what the person was about to ask when the offer
   * interrupted them. It goes into the message field when the image model
   * lands, so the download ends where they left off; without it they came
   * back to an empty field and had to pick the idea a second time. */
  private offerImageModel(profile: AstroProfile, promptOnceReady: string): void {
    const fillPromptOnceReady = (): void => {
      this.onStarterPrompt(promptOnceReady);
    };
    const imageModelOffer = new ImageModelOffer(this.document, ID_PREFIX, this.library, () => this.replaceFollowUp(null), fillPromptOnceReady);
    const reply = makeElement(this.document, "p", "astro-home__reply", astroLine(AstroMoment.NEEDS_IMAGE_MODEL, profile.nickname));
    this.replaceFollowUp(imageModelOffer, reply, imageModelOffer.element);
    void imageModelOffer.loadOffer();
  }
}
