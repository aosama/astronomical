import { rasteriseDiagramOnCanvas } from "./DiagramRasteriser";
import { ExportContentBuilder } from "./ExportContentBuilder";
import type { ExportEnvironment, ExportFeature, ExportSaveRequest } from "./ExportEnvironment";
import { ExportFormat } from "./ExportFormat";
import type { ExportOptions, ExportScope } from "./ExportOptions";
import { ExportSheet } from "./ExportSheet";
import { exportSaveRequest } from "./ExportWriter";
import { paperSizeForPreset } from "./PaperSize";

/**
 * The entry of the export script, which the chat page loads the first time
 * someone exports. It carries the Word library, about as large as the whole
 * chat client, so keeping it out of the page's own script keeps every launch
 * as quick as before for the many people who never export.
 */

/** The feature the script registers: one sheet per page, built on first use. */
export function createExportFeature(): ExportFeature {
  let openSheet: ExportSheet | null = null;
  return {
    open(environment: ExportEnvironment, scope: ExportScope): void {
      openSheet ??= new ExportSheet(environment);
      openSheet.open(scope, environment);
    },
    async buildDocumentPrintRequest(environment: ExportEnvironment, options: ExportOptions): Promise<ExportSaveRequest> {
      const isDarkAppearance = typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches;
      const content = await new ExportContentBuilder(environment, isDarkAppearance).build(options);
      const paper = options.paperSize !== undefined ? paperSizeForPreset(options.paperSize) : environment.printedPaper;
      const booklet = options.paperSize === "booklet" ? options.booklet : undefined;
      return exportSaveRequest(content, ExportFormat.PDF, rasteriseDiagramOnCanvas, paper, booklet);
    },
  };
}

window.__thintalkExport = createExportFeature();
