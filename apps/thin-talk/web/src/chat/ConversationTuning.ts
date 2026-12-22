import type { ChatModel } from "../models/ChatModel";

export const MIN_TEMPERATURE = 0;
export const MAX_TEMPERATURE = 2;
export const MAX_CUSTOM_INSTRUCTIONS_CHARACTERS = 8000;

const EFFORT_LABELS: Record<string, string> = {
  off: "Off",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra high",
};

/** Per-conversation overrides saved on a SessionDocument. All fields are
 * optional so conversations created before this feature load cleanly. */
export interface ConversationTuning {
  readonly customInstructions: string;
  readonly temperature: number | null;
  readonly reasoningEffort: string | null;
}

export const DEFAULT_CONVERSATION_TUNING: ConversationTuning = {
  customInstructions: "",
  temperature: null,
  reasoningEffort: null,
};

/** Human-readable label for a daemon reasoning_effort token. */
export function reasoningEffortLabel(effort: string): string {
  const known = EFFORT_LABELS[effort.toLowerCase()];
  if (known !== undefined) {
    return known;
  }
  return effort.length > 0 ? `${effort.charAt(0).toUpperCase()}${effort.slice(1)}` : "";
}

/** Clamps and rounds a user-chosen temperature to `[0, 2]`, or null for default. */
export function sanitizeTemperature(value: unknown): number | null {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return null;
  }
  const clamped = Math.max(MIN_TEMPERATURE, Math.min(MAX_TEMPERATURE, value));
  return Math.round(clamped * 100) / 100;
}

/** Normalizes custom instructions text to a bounded length. */
export function sanitizeCustomInstructions(value: unknown): string {
  if (typeof value !== "string") {
    return "";
  }
  return value.trim().slice(0, MAX_CUSTOM_INSTRUCTIONS_CHARACTERS);
}

/** Resolves the `reasoning_effort` value to send for `selectedModel`, or null
 * when the model does not advertise effort levels. */
export function resolveReasoningEffort(
  selectedModel: Pick<ChatModel, "reasoningEfforts" | "defaultReasoningEffort"> | undefined,
  chosenEffort: string | null,
): string | null {
  const efforts = selectedModel?.reasoningEfforts;
  if (!Array.isArray(efforts) || efforts.length === 0) {
    return null;
  }
  if (chosenEffort !== null && efforts.includes(chosenEffort)) {
    return chosenEffort;
  }
  return selectedModel?.defaultReasoningEffort ?? efforts[0] ?? null;
}

/** Combines the role's base system prompt with optional global,
 * per-conversation, and ephemeral turn-scoped (e.g. Voice Mode) instructions,
 * giving per-conversation instructions precedence over global ones. */
export function assembleSystemInstructions(
  baseInstructions: string,
  globalInstructions: string,
  conversationInstructions: string,
  turnInstructions = "",
): string {
  const trimmedGlobal = sanitizeCustomInstructions(globalInstructions);
  const trimmedConversation = sanitizeCustomInstructions(conversationInstructions);
  const trimmedTurn = sanitizeCustomInstructions(turnInstructions);
  if (trimmedGlobal.length === 0 && trimmedConversation.length === 0 && trimmedTurn.length === 0) {
    return baseInstructions;
  }
  const sections: string[] = [baseInstructions];
  if (trimmedGlobal.length > 0) {
    sections.push(`User's global instructions:\n${trimmedGlobal}`);
  }
  if (trimmedConversation.length > 0) {
    const precedenceNote =
      trimmedGlobal.length > 0
        ? "Instructions for this conversation (these take precedence over the global instructions above):"
        : "Instructions for this conversation:";
    sections.push(`${precedenceNote}\n${trimmedConversation}`);
  }
  if (trimmedTurn.length > 0) {
    sections.push(`Voice conversation turn guidance:\n${trimmedTurn}`);
  }
  return sections.join("\n\n");
}

export function tuningFromPlain(record: Record<string, unknown>): ConversationTuning {
  const customInstructions = sanitizeCustomInstructions(record["customInstructions"]);
  const temperature = sanitizeTemperature(record["temperature"]);
  const rawEffort = record["reasoningEffort"];
  const reasoningEffort = typeof rawEffort === "string" && rawEffort.trim().length > 0 ? rawEffort.trim() : null;
  return { customInstructions, temperature, reasoningEffort };
}

export function hasCustomConversationTuning(tuning: ConversationTuning): boolean {
  return tuning.customInstructions.length > 0 || tuning.temperature !== null;
}
