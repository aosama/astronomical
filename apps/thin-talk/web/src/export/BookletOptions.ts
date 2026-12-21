/**
 * Pure US Letter booklet & signature (folding-pack) configuration, bridge
 * payload formatting, and plain-English educator guidance.
 */

export type BookletSheetPass = "all" | "cover" | "interior" | "fronts" | "backs";
export type BookletPreviewMode = "sheets" | "book";
export type BookletSignatureSheets = 4 | 5 | 8;

export const BOOKLET_SIGNATURE_PRESETS: readonly (BookletSignatureSheets | null)[] = [null, 4, 5, 8];
export const BOOKLET_SHEET_PASSES: readonly BookletSheetPass[] = ["all", "cover", "interior", "fronts", "backs"];
export const BOOKLET_PREVIEW_MODES: readonly BookletPreviewMode[] = ["sheets", "book"];

/** Above 6 folded sheets (24 pages), a single classroom stapler struggles to
 * pierce the spine cleanly, so we nudge educators toward multi-pack signatures. */
const COMFORTABLE_SINGLE_BOOKLET_SHEETS = 6;

export interface BookletOptions {
  /** Sheets per folded pack (4 = 16 pages, 5 = 20 pages, 8 = 32 pages), or
   * null to nest every sheet into one single saddle-stitched booklet. */
  readonly sheetsPerSignature: BookletSignatureSheets | null;
  /** Places page 1 on its own cardstock cover wrap separate from interior packs. */
  readonly separateCoverSheet: boolean;
  /** Draws subtle hairline fold & staple guide marks along the center crease. */
  readonly showFoldMarks: boolean;
  /** Rotates back sides 180° for copiers locked to long-edge duplexing. */
  readonly flipBackSides180: boolean;
  /** Which sheet pass to emit for double-sided, cardstock, or single-sided runs. */
  readonly sheetPass: BookletSheetPass;
  /** Live preview display mode: physical printer sheets or finished book spreads. */
  readonly previewMode: BookletPreviewMode;
}

/** Bridge payload sent to Swift `ExportedFileRequest` for PDF booklet jobs. */
export interface BookletBridgePayload {
  readonly enabled: true;
  readonly sheetsPerSignature: BookletSignatureSheets | null;
  readonly separateCoverSheet: boolean;
  readonly showFoldMarks: boolean;
  readonly flipBackSides180: boolean;
  readonly sheetPass: BookletSheetPass;
  readonly previewMode: BookletPreviewMode;
}

/** Exact booklet sheet and signature metrics returned by the native renderer. */
export interface BookletPreviewSummary {
  readonly logicalPageCount: number;
  readonly paddedPageCount: number;
  readonly blankPageCount: number;
  readonly physicalSheetCount: number;
  readonly interiorSheetCount: number;
  readonly coverSheetCount: number;
  readonly signatureCount: number;
  readonly sheetsPerSignature: number | null;
  readonly hasSeparateCover: boolean;
  readonly outputPageCount: number;
  readonly sheetPass: string;
  readonly previewMode: string;
}

export const DEFAULT_BOOKLET_OPTIONS: BookletOptions = {
  sheetsPerSignature: null,
  separateCoverSheet: false,
  showFoldMarks: true,
  flipBackSides180: false,
  sheetPass: "all",
  previewMode: "sheets",
};

/** Keeps options internally consistent (for example, turning off Separate Cover
 * resets Cover-only or Interior-only passes back to All sheets). */
export function normalizeBookletOptions(options: BookletOptions): BookletOptions {
  const validSignature =
    options.sheetsPerSignature === 4 || options.sheetsPerSignature === 5 || options.sheetsPerSignature === 8
      ? options.sheetsPerSignature
      : null;
  let sheetPass = options.sheetPass;
  if (!options.separateCoverSheet && (sheetPass === "cover" || sheetPass === "interior")) {
    sheetPass = "all";
  }
  return {
    ...options,
    sheetsPerSignature: validSignature,
    sheetPass,
  };
}

/** Reads persisted booklet preferences safely, falling back to defaults when
 * missing or malformed. */
export function parseBookletOptions(rawValue: unknown): BookletOptions | undefined {
  if (typeof rawValue !== "object" || rawValue === null || Array.isArray(rawValue)) {
    return undefined;
  }
  const record = rawValue as Record<string, unknown>;
  const rawSignature = record["sheetsPerSignature"];
  const sheetsPerSignature: BookletSignatureSheets | null =
    rawSignature === 4 || rawSignature === 5 || rawSignature === 8 ? rawSignature : null;
  const separateCoverSheet =
    typeof record["separateCoverSheet"] === "boolean" ? record["separateCoverSheet"] : DEFAULT_BOOKLET_OPTIONS.separateCoverSheet;
  const showFoldMarks =
    typeof record["showFoldMarks"] === "boolean" ? record["showFoldMarks"] : DEFAULT_BOOKLET_OPTIONS.showFoldMarks;
  const flipBackSides180 =
    typeof record["flipBackSides180"] === "boolean" ? record["flipBackSides180"] : DEFAULT_BOOKLET_OPTIONS.flipBackSides180;
  const sheetPass =
    typeof record["sheetPass"] === "string" && (BOOKLET_SHEET_PASSES as readonly string[]).includes(record["sheetPass"])
      ? (record["sheetPass"] as BookletSheetPass)
      : DEFAULT_BOOKLET_OPTIONS.sheetPass;
  const previewMode =
    typeof record["previewMode"] === "string" && (BOOKLET_PREVIEW_MODES as readonly string[]).includes(record["previewMode"])
      ? (record["previewMode"] as BookletPreviewMode)
      : DEFAULT_BOOKLET_OPTIONS.previewMode;
  return normalizeBookletOptions({
    sheetsPerSignature,
    separateCoverSheet,
    showFoldMarks,
    flipBackSides180,
    sheetPass,
    previewMode,
  });
}

export function bookletRequestPayload(options: BookletOptions): BookletBridgePayload {
  const normalized = normalizeBookletOptions(options);
  return {
    enabled: true,
    sheetsPerSignature: normalized.sheetsPerSignature,
    separateCoverSheet: normalized.separateCoverSheet,
    showFoldMarks: normalized.showFoldMarks,
    flipBackSides180: normalized.flipBackSides180,
    sheetPass: normalized.sheetPass,
    previewMode: normalized.previewMode,
  };
}

export function bookletSaveButtonLabel(options: BookletOptions): string {
  switch (options.sheetPass) {
    case "cover":
      return "Save cover…";
    case "interior":
      return "Save interior…";
    case "fronts":
      return "Save fronts…";
    case "backs":
      return "Save backs…";
    case "all":
      return "Save booklet…";
  }
}

export function bookletPrintButtonLabel(options: BookletOptions): string {
  switch (options.sheetPass) {
    case "cover":
      return "Print cover…";
    case "interior":
      return "Print interior…";
    case "fronts":
      return "Print fronts…";
    case "backs":
      return "Print backs…";
    case "all":
      return "Print booklet…";
  }
}

function pluralize(count: number, singular: string, plural: string = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

/** One-line sheet and pack breakdown displayed above the booklet preview. */
export function bookletSummaryText(summary: BookletPreviewSummary): string {
  const sheetPart = summary.hasSeparateCover
    ? `1 cover + ${pluralize(summary.interiorSheetCount, "white Letter sheet")}`
    : pluralize(summary.physicalSheetCount, "Letter sheet");
  const packPart =
    summary.signatureCount > 1
      ? ` · ${pluralize(summary.signatureCount, "folding pack")}`
      : summary.sheetsPerSignature !== null
        ? " · 1 pack"
        : "";
  const blankPart = summary.blankPageCount > 0 && !summary.hasSeparateCover ? ` (${summary.blankPageCount} blank at end)` : "";
  return `${sheetPart}${packPart} · ${pluralize(summary.logicalPageCount, "book page")}${blankPart}`;
}

/** Plain-English printing & folding instruction tailored to the selected pass. */
export function bookletPrintingTip(options: BookletOptions, summary: BookletPreviewSummary | null): string {
  const sheetCount = summary !== null ? (options.separateCoverSheet ? summary.interiorSheetCount : summary.physicalSheetCount) : null;
  const sheetsPhrase = sheetCount !== null ? ` (${pluralize(sheetCount, "sheet")})` : "";
  switch (options.sheetPass) {
    case "cover":
      return "Load colored paper or cardstock. Prints single-sided on the outside wrap—fold in half around your stapled pages.";
    case "fronts":
      return `Single-sided Step 1 of 2: Print fronts${sheetsPhrase}, flip the printed stack over in your paper tray, then switch to Backs.`;
    case "backs":
      return `Single-sided Step 2 of 2: Print backs${sheetsPhrase} onto the blank side of your printed fronts, then fold and staple.`;
    case "interior":
    case "all":
      if (options.flipBackSides180) {
        return "Back sides are rotated 180° for long-edge copiers. Print double-sided, fold in half, and staple along the center crease.";
      }
      return "Print double-sided on Letter paper (flip on short edge). Fold in half and staple along the center crease.";
  }
}

/** Returns a gentle pack-splitting tip when a single booklet grows thicker than
 * a standard classroom stapler handles comfortably. */
export function bookletThicknessHint(options: BookletOptions, summary: BookletPreviewSummary | null): string | null {
  if (summary === null || options.sheetsPerSignature !== null) {
    return null;
  }
  if (summary.interiorSheetCount > COMFORTABLE_SINGLE_BOOKLET_SHEETS) {
    return `${summary.interiorSheetCount} folded sheets is thick to staple at once — try 16- or 20-page packs for easier folding and binding.`;
  }
  return null;
}

export function isBookletPassEmpty(options: BookletOptions, summary: BookletPreviewSummary | null): boolean {
  if (summary === null) {
    return false;
  }
  return options.separateCoverSheet && summary.interiorSheetCount === 0 && options.sheetPass !== "all" && options.sheetPass !== "cover";
}

export const EMPTY_BOOKLET_INTERIOR_STATUS = "Add more text for interior pages — page 1 is currently on the cardstock cover.";
