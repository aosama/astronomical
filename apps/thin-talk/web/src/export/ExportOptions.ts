import { ExportFormat } from "./ExportFormat";
import { DEFAULT_EXPORT_TYPOGRAPHY, parseExportTypography } from "./ExportTypography";
import type { ExportTypography } from "./ExportTypography";

/** Which part of the conversation goes into the file. */
export type ExportScope =
  /** The active document open in the right-hand canvas pane. */
  | { readonly kind: "canvasDocument" }
  /** Every finished message. */
  | { readonly kind: "wholeChat" }
  /** One answer on its own, without the question that led to it. */
  | { readonly kind: "oneAnswer"; readonly messageID: string }
  /** The messages the person ticked, in conversation order. */
  | { readonly kind: "pickedMessages"; readonly messageIDs: readonly string[] };

/** Everything the export sheet lets a person choose. */
export interface ExportOptions {
  readonly scope: ExportScope;
  readonly format: ExportFormat;
  /** Their own messages. Off turns a chat into the answers alone, which is
   * what most homework wants. */
  readonly includesQuestions: boolean;
  /** Generated pictures. */
  readonly includesPictures: boolean;
  /** Font family, body size, and line spacing applied across preview and save. */
  readonly typography: ExportTypography;
}

/** The choices worth keeping from one export to the next. Someone who hands
 * in Word files without pictures wants that again next week; whose messages
 * to include is not kept, because it follows what is being exported. */
export interface ExportChoices {
  readonly format: ExportFormat;
  readonly includesPictures: boolean;
  readonly typography?: ExportTypography;
}

/** Reads saved choices, or null when they are missing or not ones this
 * version offers, so a damaged or older file falls back to the defaults. */
export function parseExportChoices(plain: unknown): ExportChoices | null {
  if (typeof plain !== "object" || plain === null) {
    return null;
  }
  const record = plain as Record<string, unknown>;
  const format = Object.values(ExportFormat).find((knownFormat) => knownFormat === record["format"]);
  if (format === undefined || typeof record["includesPictures"] !== "boolean") {
    return null;
  }
  const rawTypographyValue = record["typography"];
  const rawTypography =
    typeof rawTypographyValue === "object" && rawTypographyValue !== null && !Array.isArray(rawTypographyValue)
      ? (rawTypographyValue as Record<string, unknown>)
      : null;
  const typography = rawTypography !== null ? parseExportTypography(rawTypography) : undefined;
  return typography !== undefined ? { format, includesPictures: record["includesPictures"], typography } : { format, includesPictures: record["includesPictures"] };
}

export function defaultExportOptions(scope: ExportScope, rememberedChoices: ExportChoices | null = null): ExportOptions {
  return {
    scope,
    format: rememberedChoices?.format ?? ExportFormat.PDF,
    includesQuestions: scope.kind === "wholeChat" || scope.kind === "pickedMessages",
    includesPictures: rememberedChoices?.includesPictures ?? true,
    typography: rememberedChoices?.typography ?? DEFAULT_EXPORT_TYPOGRAPHY,
  };
}
