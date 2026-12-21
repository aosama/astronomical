/**
 * The sheet of paper an export is laid out for.
 *
 * Most of the world prints on A4 and North America on Letter, and the two
 * differ enough to move every page break: A4 is a quarter of an inch narrower
 * and seven tenths of an inch taller. The host says which one the Mac is set
 * to, and the preview, the PDF and the Word file all follow it unless the user
 * picks an explicit PDF paper size preset.
 */
export interface PaperSize {
  readonly widthInches: number;
  readonly heightInches: number;
}

export type ExportPaperPreset = "letter" | "booklet" | "a5" | "statement" | "legal";

export const LETTER_PAPER: PaperSize = { widthInches: 8.5, heightInches: 11 };
/** Landscape US Letter sheet used for 2-up saddle-stitch and signature booklets. */
export const LETTER_LANDSCAPE_PAPER: PaperSize = { widthInches: 11, heightInches: 8.5 };
export const A4_PAPER: PaperSize = { widthInches: 8.27, heightInches: 11.69 };
/** ISO 216 A5 (148 × 210 mm). */
export const A5_PAPER: PaperSize = { widthInches: 5.83, heightInches: 8.27 };
/** Half Letter (also called Statement): half the area of US Letter. */
export const STATEMENT_PAPER: PaperSize = { widthInches: 5.5, heightInches: 8.5 };
export const LEGAL_PAPER: PaperSize = { widthInches: 8.5, heightInches: 14 };

export const EXPORT_PAPER_PRESETS: readonly ExportPaperPreset[] = ["letter", "booklet", "a5", "statement", "legal"];

const STANDARD_PAPER_PRESETS: readonly ExportPaperPreset[] = ["letter", "a5", "statement", "legal"];

const PAPER_BY_PRESET: Readonly<Record<ExportPaperPreset, PaperSize>> = {
  letter: LETTER_PAPER,
  booklet: LETTER_LANDSCAPE_PAPER,
  a5: A5_PAPER,
  statement: STATEMENT_PAPER,
  legal: LEGAL_PAPER,
};

/** The margin on every side of the page, which the host's print setup and
 * the Word file's page setup both use. */
export const PRINTED_MARGIN_INCHES = 1;

export const POINTS_PER_INCH = 72;
/** Sizes outside this range are not paper anyone writes a report on (a
 * label, a banner), and a preview drawn for them would be unreadable. */
const SMALLEST_PAPER_SIDE_INCHES = 5;
const LARGEST_PAPER_SIDE_INCHES = 20;
const PRESET_MATCH_TOLERANCE_INCHES = 0.08;

function validSideInches(sidePoints: unknown): number | null {
  if (typeof sidePoints !== "number" || !Number.isFinite(sidePoints)) {
    return null;
  }
  const sideInches = sidePoints / POINTS_PER_INCH;
  return sideInches >= SMALLEST_PAPER_SIDE_INCHES && sideInches <= LARGEST_PAPER_SIDE_INCHES ? sideInches : null;
}

/** The paper the host named, in points as macOS measures paper, or Letter
 * when the host named none or something that is not report paper. */
export function paperSizeFromHost(candidate: unknown): PaperSize {
  if (typeof candidate !== "object" || candidate === null) {
    return LETTER_PAPER;
  }
  const paperRecord = candidate as Record<string, unknown>;
  const widthInches = validSideInches(paperRecord["widthPoints"]);
  const heightInches = validSideInches(paperRecord["heightPoints"]);
  return widthInches !== null && heightInches !== null ? { widthInches, heightInches } : LETTER_PAPER;
}

export function paperSizeForPreset(preset: ExportPaperPreset): PaperSize {
  return PAPER_BY_PRESET[preset];
}

/** Matches a host paper size to the closest standard preset, or null if custom. */
export function paperPresetFor(paper: PaperSize): ExportPaperPreset | null {
  for (const preset of STANDARD_PAPER_PRESETS) {
    const candidate = PAPER_BY_PRESET[preset];
    if (
      Math.abs(candidate.widthInches - paper.widthInches) <= PRESET_MATCH_TOLERANCE_INCHES &&
      Math.abs(candidate.heightInches - paper.heightInches) <= PRESET_MATCH_TOLERANCE_INCHES
    ) {
      return preset;
    }
  }
  return null;
}

export function parseExportPaperPreset(rawValue: unknown): ExportPaperPreset | undefined {
  return typeof rawValue === "string" && (EXPORT_PAPER_PRESETS as readonly string[]).includes(rawValue)
    ? (rawValue as ExportPaperPreset)
    : undefined;
}

/** The width of the text column: the paper less its two side margins. */
export function textWidthInches(paper: PaperSize): number {
  return paper.widthInches - 2 * PRINTED_MARGIN_INCHES;
}

/** The height of the text on one page: the paper less top and bottom margins. */
export function textHeightInches(paper: PaperSize): number {
  return paper.heightInches - 2 * PRINTED_MARGIN_INCHES;
}
