/**
 * Thin Talk's orthogonal workflow density modes. Any Desk Mode pairs freely
 * with any Style Theme so developers, teachers/writers, and young creators can
 * choose the chrome density that matches their work without changing visual
 * craft or losing access to local models and documents.
 */
export type DeskMode = "studio" | "everyday" | "reading-corner";

export const DEFAULT_DESK_MODE: DeskMode = "studio";

export interface DeskModeOffer {
  readonly id: DeskMode;
  readonly title: string;
  readonly audience: string;
  readonly summary: string;
}

export const DESK_MODE_OFFERS: readonly DeskModeOffer[] = [
  {
    id: "studio",
    title: "Studio",
    audience: "Developer",
    summary: "Full model IDs, context ring, tuning sliders, work folder, and timings",
  },
  {
    id: "everyday",
    title: "Everyday",
    audience: "Teacher & writer",
    summary: "Calm composer with friendly model names, documents, and voice",
  },
  {
    id: "reading-corner",
    title: "Reading Corner",
    audience: "Young creator",
    summary: "Larger reading type and a gentle composer with voice and pictures",
  },
];

const VALID_DESK_MODES = new Set<string>(DESK_MODE_OFFERS.map((offer) => offer.id));

/** Tokens that describe quantization, runtime, or speculative heads rather than
 * the human-recognized model name. */
const TECHNICAL_MODEL_TOKENS = new Set([
  "mlx",
  "gguf",
  "ane",
  "dflash",
  "dflash2",
  "vision",
  "vl",
  "instruct",
  "chat",
  "it",
  "bf16",
  "fp16",
  "fp8",
  "ternary",
  "quantized",
]);

const QUANT_OR_ACTIVE_SIZE_PATTERN = /^(?:\d+bit|o?q\d+[a-z0-9]*|mxfp\d+|nvfp\d+|a\d+(?:\.\d+)?[bm])$/i;
const PARAMETER_SIZE_PATTERN = /^\d+(?:\.\d+)?[bm]$/i;

/** Parses a stored preference value into a known DeskMode, defaulting safely
 * to Studio for older or malformed preference files. */
export function parseDeskMode(rawValue: unknown): DeskMode {
  return typeof rawValue === "string" && VALID_DESK_MODES.has(rawValue)
    ? (rawValue as DeskMode)
    : DEFAULT_DESK_MODE;
}

/** Stamps the active desk mode onto the document root so desk-modes.css adapts
 * composer density and reading scale immediately without a reload. */
export function applyDeskMode(rootElement: HTMLElement | null | undefined, deskMode: DeskMode): void {
  if (!rootElement) {
    return;
  }
  if (rootElement.dataset.desk !== deskMode) {
    rootElement.dataset.desk = deskMode;
  }
}

/** Turns a technical repository/quantization ID into a calm, readable label
 * for Everyday mode while keeping the full ID available in tooltips and menus. */
export function friendlyModelLabel(modelID: string): string {
  const trimmed = modelID.trim();
  if (trimmed.length === 0) {
    return "Model";
  }
  const slashIndex = trimmed.lastIndexOf("/");
  const baseName = slashIndex >= 0 ? trimmed.slice(slashIndex + 1) : trimmed;
  if (baseName.length === 0) {
    return "Model";
  }
  const withoutCompoundQuant = baseName.replace(/(?:^|[-_])i?q\d+(?:_[a-z0-9]+)+(?=$|[-_])/gi, "");
  const rawTokens = withoutCompoundQuant.split(/[-_]+/).filter((token) => token.length > 0);
  const nameTokens: string[] = [];
  let sizeToken: string | null = null;
  let isAppleNeuralEngine = false;
  for (const token of rawTokens) {
    const lowerToken = token.toLowerCase();
    if (lowerToken === "ane") {
      isAppleNeuralEngine = true;
      continue;
    }
    if (TECHNICAL_MODEL_TOKENS.has(lowerToken) || QUANT_OR_ACTIVE_SIZE_PATTERN.test(token)) {
      continue;
    }
    if (PARAMETER_SIZE_PATTERN.test(token)) {
      sizeToken ??= token.toUpperCase();
      continue;
    }
    nameTokens.push(formatFriendlyToken(token));
  }
  const aneSuffix = isAppleNeuralEngine ? " · Apple Neural Engine" : "";
  if (nameTokens.length === 0) {
    return sizeToken !== null ? `${sizeToken}${aneSuffix}` : baseName;
  }
  const familyName = nameTokens.join(" ");
  const withSize = sizeToken !== null ? `${familyName} · ${sizeToken}` : familyName;
  return `${withSize}${aneSuffix}`;
}

function formatFriendlyToken(token: string): string {
  const splitAlphaDigit = token.match(/^([a-zA-Z]+)(\d+(?:\.\d+)?)$/);
  if (splitAlphaDigit !== null) {
    return `${capitalizeWord(splitAlphaDigit[1]!)} ${splitAlphaDigit[2]!}`;
  }
  return capitalizeWord(token);
}

function capitalizeWord(word: string): string {
  if (word.length === 0 || /^[A-Z0-9.]+$/.test(word) || /[A-Z]/.test(word.slice(1))) {
    return word;
  }
  return word[0]!.toUpperCase() + word.slice(1);
}
