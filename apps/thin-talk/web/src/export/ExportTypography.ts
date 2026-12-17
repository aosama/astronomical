/** Supported font families for exported PDF, Word, and HTML documents. */
export type ExportFontFamily = "system" | "avenir" | "helvetica" | "georgia" | "baskerville" | "palatino" | "times" | "menlo";

export interface ExportFontOption {
  readonly id: ExportFontFamily;
  readonly label: string;
  readonly cssStack: string;
  readonly wordFont: string;
}

export const EXPORT_FONT_OPTIONS: readonly ExportFontOption[] = [
  { id: "system", label: "System Sans", cssStack: '-apple-system, "Helvetica Neue", "Segoe UI", Arial, sans-serif', wordFont: "Arial" },
  { id: "avenir", label: "Avenir Next", cssStack: '"Avenir Next", Avenir, "Helvetica Neue", sans-serif', wordFont: "Avenir Next" },
  { id: "helvetica", label: "Helvetica Neue", cssStack: '"Helvetica Neue", Helvetica, Arial, sans-serif', wordFont: "Helvetica Neue" },
  { id: "georgia", label: "Georgia", cssStack: 'Georgia, "Times New Roman", serif', wordFont: "Georgia" },
  { id: "baskerville", label: "Baskerville", cssStack: 'Baskerville, Georgia, "Times New Roman", serif', wordFont: "Baskerville" },
  { id: "palatino", label: "Palatino", cssStack: 'Palatino, "Palatino Linotype", "Book Antiqua", serif', wordFont: "Palatino" },
  { id: "times", label: "Times New Roman", cssStack: '"Times New Roman", Times, serif', wordFont: "Times New Roman" },
  { id: "menlo", label: "Menlo", cssStack: 'ui-monospace, Menlo, Consolas, "Courier New", monospace', wordFont: "Menlo" },
];

export const EXPORT_FONT_SIZES_PT = [9, 10, 11, 12, 13, 14, 16] as const;
export const EXPORT_LINE_SPACINGS = [1.15, 1.3, 1.5, 1.8, 2.0] as const;

export interface ExportTypography {
  readonly fontFamily: ExportFontFamily;
  readonly fontSizePt: number;
  readonly lineSpacing: number;
}

export const DEFAULT_EXPORT_TYPOGRAPHY: ExportTypography = {
  fontFamily: "system",
  fontSizePt: 11,
  lineSpacing: 1.5,
};

export function exportFontOption(fontFamily: ExportFontFamily): ExportFontOption {
  return EXPORT_FONT_OPTIONS.find((option) => option.id === fontFamily) ?? EXPORT_FONT_OPTIONS[0]!;
}

/** Reads saved typography fields, defaulting any missing or unknown value so
 * preferences saved before typography existed remain valid. */
export function parseExportTypography(record: Record<string, unknown>): ExportTypography {
  const fontFamily = EXPORT_FONT_OPTIONS.find((option) => option.id === record["fontFamily"])?.id ?? DEFAULT_EXPORT_TYPOGRAPHY.fontFamily;
  const rawSize = record["fontSizePt"];
  const fontSizePt =
    typeof rawSize === "number" && (EXPORT_FONT_SIZES_PT as readonly number[]).includes(rawSize) ? rawSize : DEFAULT_EXPORT_TYPOGRAPHY.fontSizePt;
  const rawSpacing = record["lineSpacing"];
  const lineSpacing =
    typeof rawSpacing === "number" && (EXPORT_LINE_SPACINGS as readonly number[]).includes(rawSpacing)
      ? rawSpacing
      : DEFAULT_EXPORT_TYPOGRAPHY.lineSpacing;
  return { fontFamily, fontSizePt, lineSpacing };
}

function roundTenth(value: number): number {
  return Math.round(value * 10) / 10;
}

/** CSS overrides appended to shared/page export rules so preview, PDF, HTML,
 * and Word share the exact same font family, size scale, and line spacing. */
export function exportTypographyRules(typography: ExportTypography): string {
  if (
    typography.fontFamily === DEFAULT_EXPORT_TYPOGRAPHY.fontFamily &&
    typography.fontSizePt === DEFAULT_EXPORT_TYPOGRAPHY.fontSizePt &&
    typography.lineSpacing === DEFAULT_EXPORT_TYPOGRAPHY.lineSpacing
  ) {
    return "";
  }
  const font = exportFontOption(typography.fontFamily);
  const size = typography.fontSizePt;
  return (
    `\n.export-article { font-family: ${font.cssStack}; font-size: ${size}pt; line-height: ${typography.lineSpacing}; }\n` +
    `h1.export-title { font-size: ${roundTenth(size * 2)}pt; }\n` +
    `h1 { font-size: ${roundTenth(size * 1.55)}pt; }\n` +
    `h2 { font-size: ${roundTenth(size * 1.27)}pt; }\n` +
    `h3 { font-size: ${roundTenth(size * 1.09)}pt; }\n`
  );
}
