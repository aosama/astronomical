import { PRINTED_MARGIN_INCHES } from "./PaperSize";
import type { PaperSize } from "./PaperSize";
import { Document, Packer } from "docx";
import type { IBaseParagraphStyleOptions } from "docx";
import { htmlToContent } from "docx/html";
import { exportArticleHtml, SHARED_EXPORT_RULES } from "./ExportArticle";
import { DEFAULT_EXPORT_TYPOGRAPHY, exportFontOption, exportTypographyRules } from "./ExportTypography";
import { EXPORT_DIAGRAM_CLASS, EXPORT_DARK_DIAGRAM_CLASS } from "./ExportBodyCleaner";
import type { ExportContent } from "./ExportContentBuilder";
import { fittedDiagramSize } from "./DiagramRasteriser";
import type { DiagramRasteriser } from "./DiagramRasteriser";

/**
 * Writes the exported document as a Word file.
 *
 * The `docx` library reads the same article HTML the other formats use and
 * turns it into Word's own headings, lists, tables and equations, so a
 * student can keep editing it. Two alternatives were measured and not used:
 * macOS's own Word writer (NSAttributedString) dropped every table, picture,
 * list number and code background, and hand-written Word XML would mean
 * owning the whole file format.
 */

const INK_COLOUR = "1C1B19";
/** The library's default is Times New Roman, which made the Word file look
 * like a different document from the sans-serif PDF of the same chat. Arial
 * is on every Mac and Windows machine, so the file looks the same wherever a
 * teacher opens it. */
const BODY_FONT = "Arial";
/** Word's built-in headings are blue; the file keeps the app's ink colour so
 * an exported chat reads like the window it came from. */
const HEADING_STYLE: IBaseParagraphStyleOptions = { run: { color: INK_COLOUR, bold: true, font: BODY_FONT }, paragraph: { spacing: { before: 240, after: 80 } } };

/** The ground a diagram drawn in the dark appearance keeps in Word: its lines
 * are light, and on Word's white page they would vanish. */
const DARK_DIAGRAM_GROUND = "#1f1f1d";
const LIGHT_DIAGRAM_GROUND = "#ffffff";

/** Word cannot show an SVG without a PNG beside it, and older versions cannot
 * show one at all, so each diagram becomes a picture before conversion. A
 * diagram that cannot be drawn is left out rather than shown as nothing. */
async function replaceDiagramsWithPictures(article: HTMLElement, rasteriseDiagram: DiagramRasteriser): Promise<void> {
  for (const diagramFigure of [...article.querySelectorAll(`figure.${EXPORT_DIAGRAM_CLASS}`)]) {
    const diagram = diagramFigure.querySelector<SVGSVGElement>("svg");
    const groundColour = diagramFigure.classList.contains(EXPORT_DARK_DIAGRAM_CLASS) ? DARK_DIAGRAM_GROUND : LIGHT_DIAGRAM_GROUND;
    const diagramPicture = diagram !== null ? await rasteriseDiagram(diagram, groundColour) : null;
    if (diagramPicture === null) {
      diagramFigure.remove();
      continue;
    }
    const picture = document.createElement("img");
    const shownSize = fittedDiagramSize(diagramPicture.widthPixels, diagramPicture.heightPixels);
    picture.setAttribute("src", diagramPicture.dataURL);
    picture.setAttribute("alt", "Diagram");
    // Without a size Word shows every pixel of the sharper drawing.
    picture.setAttribute("width", String(shownSize.width));
    picture.setAttribute("height", String(shownSize.height));
    diagramFigure.replaceChildren(picture);
  }
}

/** Word measures a page in twentieths of a point, font sizes in half-points,
 * and proportional line spacing in 240ths of a single line. */
const TWIPS_PER_INCH = 1440;
const HALF_POINTS_PER_POINT = 2;
const TWIPS_PER_SINGLE_LINE = 240;

/** The page Word lays the document out on. Left unset, the library makes
 * every document A4, which on a Mac set to Letter printed with the foot of
 * each page cut off or shrunk to fit. */
function wordPageSetup(paper: PaperSize) {
  const marginTwips = PRINTED_MARGIN_INCHES * TWIPS_PER_INCH;
  return {
    size: { width: Math.round(paper.widthInches * TWIPS_PER_INCH), height: Math.round(paper.heightInches * TWIPS_PER_INCH) },
    margin: { top: marginTwips, right: marginTwips, bottom: marginTwips, left: marginTwips },
  };
}

export async function writeWordDocument(content: ExportContent, rasteriseDiagram: DiagramRasteriser, paper: PaperSize): Promise<string> {
  const typography = content.typography ?? DEFAULT_EXPORT_TYPOGRAPHY;
  const bodyFont = exportFontOption(typography.fontFamily).wordFont || BODY_FONT;
  const bodySizeHalfPoints = Math.round(typography.fontSizePt * HALF_POINTS_PER_POINT);
  const lineSpacingTwips = Math.round(typography.lineSpacing * TWIPS_PER_SINGLE_LINE);
  const headingStyle: IBaseParagraphStyleOptions = { ...HEADING_STYLE, run: { color: INK_COLOUR, bold: true, font: bodyFont } };
  const article = document.createElement("div");
  article.innerHTML = exportArticleHtml(content);
  await replaceDiagramsWithPictures(article, rasteriseDiagram);
  const wordContent = htmlToContent(article.innerHTML, { stylesheet: `${SHARED_EXPORT_RULES}${exportTypographyRules(typography)}` });
  const wordDocument = new Document({
    title: content.title,
    // Keep personal/Mac info out of Word core properties (docx defaults to "Un-named").
    creator: "Astronomical",
    styles: {
      default: {
        document: { run: { color: INK_COLOUR, size: bodySizeHalfPoints, font: bodyFont }, paragraph: { spacing: { line: lineSpacingTwips } } },
        title: headingStyle,
        heading1: headingStyle,
        heading2: headingStyle,
        heading3: headingStyle,
        heading4: headingStyle,
      },
    },
    sections: [{ properties: { page: wordPageSetup(paper) }, children: [...wordContent] }],
  });
  return Packer.toBase64String(wordDocument);
}
