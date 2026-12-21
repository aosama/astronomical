import { bookletRequestPayload } from "./BookletOptions";
import type { BookletOptions } from "./BookletOptions";
import { hostPrintedExportPage, standaloneExportPage } from "./ExportArticle";
import type { ExportContent } from "./ExportContentBuilder";
import { suggestedExportName } from "./ExportContentBuilder";
import type { ExportSaveRequest } from "./ExportEnvironment";
import { ExportFormat } from "./ExportFormat";
import type { DiagramRasteriser } from "./DiagramRasteriser";
import { POINTS_PER_INCH } from "./PaperSize";
import type { PaperSize } from "./PaperSize";
import { writeWordDocument } from "./WordDocumentWriter";

function roundPoints(inches: number): number {
  return Math.round(inches * POINTS_PER_INCH * 100) / 100;
}

/** Turns finished content into the file the host saves. The web page and the
 * PDF are the same standalone page, the PDF's with one print rule more; only
 * Word needs a file built here. */
export async function exportSaveRequest(
  content: ExportContent,
  format: ExportFormat,
  rasteriseDiagram: DiagramRasteriser,
  paper: PaperSize,
  booklet?: BookletOptions,
): Promise<ExportSaveRequest> {
  const suggestedName = suggestedExportName(content.title);
  if (format === ExportFormat.WORD) {
    return { format, suggestedName, html: null, base64: await writeWordDocument(content, rasteriseDiagram, paper) };
  }
  if (format === ExportFormat.PDF) {
    return {
      format,
      suggestedName,
      html: hostPrintedExportPage(content),
      base64: null,
      paperWidthPoints: roundPoints(paper.widthInches),
      paperHeightPoints: roundPoints(paper.heightInches),
      ...(booklet !== undefined ? { booklet: bookletRequestPayload(booklet) } : {}),
    };
  }
  return { format, suggestedName, html: standaloneExportPage(content), base64: null };
}
