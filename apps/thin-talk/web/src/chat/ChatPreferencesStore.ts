import type { ExportChoices } from "../export/ExportOptions";
import type { SessionBridge } from "../bridge/SessionBridge";
import { SessionPreferences } from "./SessionPreferences";
import type { VoiceChoice } from "../speech/VoiceChoice";
import { sanitizeCustomInstructions } from "./ConversationTuning";
import { parseStyleTheme } from "../themes/StyleTheme";
import type { StyleTheme } from "../themes/StyleTheme";
import { parseDeskMode } from "../themes/DeskMode";
import type { DeskMode } from "../themes/DeskMode";

/**
 * Owns the persisted window preferences and writes changes through the session
 * bridge without mixing preference storage into turn streaming or session
 * switching.
 */
export class ChatPreferencesStore {
  private readonly bridge: SessionBridge;
  private preferences: SessionPreferences = SessionPreferences.default();

  public constructor(bridge: SessionBridge) {
    this.bridge = bridge;
  }

  public async load(): Promise<SessionPreferences> {
    try {
      this.preferences = SessionPreferences.fromPlain(await this.bridge.loadPrefs());
    } catch {
      this.preferences = SessionPreferences.default();
    }
    return this.preferences;
  }

  public get current(): SessionPreferences {
    return this.preferences;
  }

  public setModelID(modelID: string | null): void {
    this.preferences.modelID = modelID;
    this.save();
  }

  public setImageModelID(imageModelID: string | null): void {
    this.preferences.imageModelID = imageModelID;
    this.save();
  }

  public setToolsEnabled(toolsEnabled: boolean): boolean {
    if (toolsEnabled === this.preferences.toolsEnabled) {
      return false;
    }
    this.preferences.toolsEnabled = toolsEnabled;
    this.save();
    return true;
  }

  public setSidebarWidth(widthPixels: number | null): boolean {
    const nextWidth = widthPixels != null ? SessionPreferences.clampSidebarWidth(widthPixels) : null;
    if (nextWidth === this.preferences.sidebarWidthPixels) {
      return false;
    }
    this.preferences.sidebarWidthPixels = nextWidth;
    this.save();
    return true;
  }

  public setDocumentPaneWidth(widthPixels: number | null): boolean {
    const nextWidth = widthPixels != null ? SessionPreferences.clampDocumentPaneWidth(widthPixels) : null;
    if (nextWidth === this.preferences.documentPaneWidthPixels) {
      return false;
    }
    this.preferences.documentPaneWidthPixels = nextWidth;
    this.save();
    return true;
  }

  public setExportChoices(exportChoices: ExportChoices): void {
    this.preferences.exportChoices = exportChoices;
    this.save();
  }

  public setVoiceChoice(voiceChoice: VoiceChoice | null): void {
    this.preferences.voiceChoice = voiceChoice;
    this.save();
  }

  public setCustomInstructions(instructions: string): boolean {
    const cleaned = sanitizeCustomInstructions(instructions);
    if (cleaned === this.preferences.customInstructions) {
      return false;
    }
    this.preferences.customInstructions = cleaned;
    this.save();
    return true;
  }

  public setStyleTheme(styleTheme: StyleTheme): boolean {
    const validated = parseStyleTheme(styleTheme);
    if (validated === this.preferences.styleTheme) {
      return false;
    }
    this.preferences.styleTheme = validated;
    this.save();
    return true;
  }

  public setDeskMode(deskMode: DeskMode): boolean {
    const validated = parseDeskMode(deskMode);
    if (validated === this.preferences.deskMode) {
      return false;
    }
    this.preferences.deskMode = validated;
    this.save();
    return true;
  }

  private save(): void {
    void this.bridge.savePrefs(this.preferences).catch(() => undefined);
  }
}
