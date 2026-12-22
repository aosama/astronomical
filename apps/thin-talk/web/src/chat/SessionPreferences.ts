import { parseExportChoices } from "../export/ExportOptions";
import type { ExportChoices } from "../export/ExportOptions";
import { VoiceChoice } from "../speech/VoiceChoice";
import { sanitizeCustomInstructions } from "./ConversationTuning";
import { DEFAULT_STYLE_THEME, parseStyleTheme } from "../themes/StyleTheme";
import type { StyleTheme } from "../themes/StyleTheme";
import { DEFAULT_DESK_MODE, parseDeskMode } from "../themes/DeskMode";
import type { DeskMode } from "../themes/DeskMode";

/** The sidebar's width range while dragging its edge, in CSS pixels: narrow
 * enough to give the conversation room, wide enough for long titles. */
export const MIN_SIDEBAR_WIDTH_PIXELS = 180;
export const MAX_SIDEBAR_WIDTH_PIXELS = 520;

/** The right-hand document canvas pane's width range in CSS pixels. */
export const MIN_DOCUMENT_PANE_WIDTH_PIXELS = 360;
export const MAX_DOCUMENT_PANE_WIDTH_PIXELS = 900;

/**
 * The user's durable chat preferences, persisted through the session bridge so a
 * deliberate choice survives a relaunch while a fresh install still starts on
 * the defaults.
 */
export class SessionPreferences {
  /** The chat model the user chose last, or null before any choice. A stored id
   * that no longer appears in the daemon's catalog falls back to the first
   * model at load time. */
  public modelID: string | null;
  /** The image model the user chose last, or null before any choice. A stored
   * id that is no longer installed falls back to the Models page Image Generation pick,
   * then to the first installed image model. */
  public imageModelID: string | null;
  /** The Tools switch. On by default: tools are offered only to models that
   * declare tool support, and the tools offered so far read nothing personal
   * and change nothing. */
  public toolsEnabled: boolean;
  /** The width the user dragged the sidebar to, or null for the stylesheet's
   * default width. */
  public sidebarWidthPixels: number | null;
  /** The width the user dragged the document canvas pane to, or null for the
   * stylesheet's default width. */
  public documentPaneWidthPixels: number | null;
  /** The file type and Include switches of the last export that was saved,
   * or null before the first. */
  public exportChoices: ExportChoices | null;
  /** The voice Speak reads with, or null for the engine's default voice. */
  public voiceChoice: VoiceChoice | null;
  /** Global custom instructions added to every conversation's system prompt. */
  public customInstructions: string;
  /** The chosen visual design language, shared across Daylight and Night. */
  public styleTheme: StyleTheme;
  /** The chosen workflow density mode, orthogonal to Style Theme. */
  public deskMode: DeskMode;

  public constructor(init: {
    modelID?: string | null;
    imageModelID?: string | null;
    toolsEnabled?: boolean;
    sidebarWidthPixels?: number | null;
    documentPaneWidthPixels?: number | null;
    exportChoices?: ExportChoices | null;
    voiceChoice?: VoiceChoice | null;
    customInstructions?: string;
    styleTheme?: StyleTheme;
    deskMode?: DeskMode;
  }) {
    const configuredModelID: string | null | undefined = init.modelID;
    this.modelID = configuredModelID != null ? configuredModelID : null;
    const configuredImageModelID: string | null | undefined = init.imageModelID;
    this.imageModelID = configuredImageModelID != null ? configuredImageModelID : null;
    this.toolsEnabled = init.toolsEnabled !== false;
    const configuredSidebarWidth: number | null | undefined = init.sidebarWidthPixels;
    this.sidebarWidthPixels = configuredSidebarWidth != null ? SessionPreferences.clampSidebarWidth(configuredSidebarWidth) : null;
    const configuredDocumentPaneWidth: number | null | undefined = init.documentPaneWidthPixels;
    this.documentPaneWidthPixels =
      configuredDocumentPaneWidth != null ? SessionPreferences.clampDocumentPaneWidth(configuredDocumentPaneWidth) : null;
    this.exportChoices = init.exportChoices ?? null;
    this.voiceChoice = init.voiceChoice ?? null;
    this.customInstructions = sanitizeCustomInstructions(init.customInstructions);
    this.styleTheme = parseStyleTheme(init.styleTheme ?? DEFAULT_STYLE_THEME);
    this.deskMode = parseDeskMode(init.deskMode ?? DEFAULT_DESK_MODE);
  }

  public static clampSidebarWidth(widthPixels: number): number {
    return Math.round(Math.max(MIN_SIDEBAR_WIDTH_PIXELS, Math.min(MAX_SIDEBAR_WIDTH_PIXELS, widthPixels)));
  }

  public static clampDocumentPaneWidth(widthPixels: number): number {
    return Math.round(Math.max(MIN_DOCUMENT_PANE_WIDTH_PIXELS, Math.min(MAX_DOCUMENT_PANE_WIDTH_PIXELS, widthPixels)));
  }

  public static default(): SessionPreferences {
    return new SessionPreferences({});
  }

  public toPlain(): {
    modelID: string | null;
    imageModelID: string | null;
    toolsEnabled: boolean;
    sidebarWidthPixels: number | null;
    documentPaneWidthPixels: number | null;
    exportChoices: ExportChoices | null;
    voiceChoice: { voiceModelID: string; voiceName: string; speed: number } | null;
    customInstructions: string;
    styleTheme: StyleTheme;
    deskMode: DeskMode;
  } {
    return {
      modelID: this.modelID,
      imageModelID: this.imageModelID,
      toolsEnabled: this.toolsEnabled,
      sidebarWidthPixels: this.sidebarWidthPixels,
      documentPaneWidthPixels: this.documentPaneWidthPixels,
      exportChoices: this.exportChoices,
      voiceChoice: this.voiceChoice !== null ? this.voiceChoice.toPlain() : null,
      customInstructions: this.customInstructions,
      styleTheme: this.styleTheme,
      deskMode: this.deskMode,
    };
  }

  public static fromPlain(plain: unknown): SessionPreferences {
    if (typeof plain !== "object" || plain === null) {
      return SessionPreferences.default();
    }
    const record = plain as {
      modelID?: unknown;
      imageModelID?: unknown;
      toolsEnabled?: unknown;
      sidebarWidthPixels?: unknown;
      documentPaneWidthPixels?: unknown;
      exportChoices?: unknown;
      voiceChoice?: unknown;
      customInstructions?: unknown;
      styleTheme?: unknown;
      deskMode?: unknown;
    };
    // A thinkingEffort saved by earlier versions is ignored: the model now
    // thinks as long as it needs.
    const modelID = typeof record.modelID === "string" ? record.modelID : null;
    const imageModelID = typeof record.imageModelID === "string" ? record.imageModelID : null;
    // Only an explicit false turns tools off, so preferences saved before the
    // switch existed keep the default.
    const toolsEnabled = record.toolsEnabled !== false;
    const storedSidebarWidth = record.sidebarWidthPixels;
    const sidebarWidthPixels = typeof storedSidebarWidth === "number" && Number.isFinite(storedSidebarWidth) ? storedSidebarWidth : null;
    const storedDocumentPaneWidth = record.documentPaneWidthPixels;
    const documentPaneWidthPixels =
      typeof storedDocumentPaneWidth === "number" && Number.isFinite(storedDocumentPaneWidth) ? storedDocumentPaneWidth : null;
    const exportChoices = parseExportChoices(record.exportChoices);
    const voiceChoice = VoiceChoice.fromPlain(record.voiceChoice);
    const customInstructions = sanitizeCustomInstructions(record.customInstructions);
    const styleTheme = parseStyleTheme(record.styleTheme);
    const deskMode = parseDeskMode(record.deskMode);
    return new SessionPreferences({
      modelID,
      imageModelID,
      toolsEnabled,
      sidebarWidthPixels,
      documentPaneWidthPixels,
      exportChoices,
      voiceChoice,
      customInstructions,
      styleTheme,
      deskMode,
    });
  }
}
