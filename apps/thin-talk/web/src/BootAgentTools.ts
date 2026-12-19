import { AgentTurnRunner } from "./AgentTurnRunner";
import type { AppConfig } from "./AppConfig";
import { AstroRole } from "./astro/AstroRole";
import { browserTools } from "./browser/BrowserTools";
import { YouTubeTranscriptTool } from "./browser/YouTubeTranscriptTool";
import { CurrentTimeTool } from "./CurrentTimeTool";
import type { DaemonClient } from "./DaemonClient";
import type { CanvasDocument } from "./documents/CanvasDocument";
import { documentInspectionTools } from "./documents/DocumentInspectionTools";
import type { DocumentStore } from "./documents/DocumentStore";
import { documentTools } from "./documents/DocumentTools";
import type { ExportSaveRequest } from "./export/ExportEnvironment";
import type { ExportPaperPreset } from "./export/PaperSize";
import { GenerateImageTool } from "./GenerateImageTool";
import { AstronomicalGuideClient } from "./groundcontrol/AstronomicalGuideClient";
import { CheckAstronomicalTool } from "./groundcontrol/CheckAstronomicalTool";
import { CodingToolConnectionTool } from "./groundcontrol/CodingToolConnectionTool";
import { GroundControl } from "./groundcontrol/GroundControl";
import { ReadGuideTool } from "./groundcontrol/ReadGuideTool";
import type { ImageModelDirectory } from "./ImageModelDirectory";
import type { ImageModelSelection } from "./ImageModelSelection";
import type { PictureModelGuidance } from "./PictureModelGuidance";
import { SearchConversationsTool } from "./SearchConversationsTool";
import type { SessionBridge } from "./SessionBridge";
import { ToolCatalog } from "./ToolCatalog";
import { ImageDescriber } from "./workfolder/ImageDescriber";
import { workFolderTools } from "./workfolder/WorkFolderTools";

export interface AgentTurnRunnerWiring {
  readonly config: AppConfig;
  readonly client: DaemonClient;
  readonly bridge: SessionBridge;
  readonly imageModelDirectory: ImageModelDirectory;
  readonly imageModelSelection: ImageModelSelection;
  readonly pictureModelGuidance: PictureModelGuidance;
  readonly documentStore: DocumentStore;
  readonly groundControlConversationID: () => string;
  readonly readSavedPaperPreset: () => ExportPaperPreset | undefined;
  readonly buildDocumentPrintRequest: (
    targetDocument: CanvasDocument,
    paperSize: ExportPaperPreset | undefined,
  ) => Promise<ExportSaveRequest>;
}

function buildGroundControl(wiring: AgentTurnRunnerWiring): GroundControl {
  const groundControlGuide = new AstronomicalGuideClient({ daemonBaseURL: wiring.config.daemonBaseURL });
  const connectCodingTool = new CodingToolConnectionTool(wiring.bridge);
  const checkAstronomical = new CheckAstronomicalTool({
    daemonBaseURL: wiring.config.daemonBaseURL,
    readCodingToolStatuses: () => connectCodingTool.statusOfEveryTool(AbortSignal.timeout(10_000)),
  });
  return new GroundControl({
    guide: groundControlGuide,
    toolCatalog: new ToolCatalog([
      new ReadGuideTool(groundControlGuide),
      checkAstronomical,
      connectCodingTool,
    ]),
    isHelperConversation: (conversationID) => conversationID === wiring.groundControlConversationID(),
    installedChatModels: () => wiring.client.fetchModels(),
  });
}

function buildAstroRole(wiring: AgentTurnRunnerWiring): AstroRole {
  const imageDescriber = new ImageDescriber(wiring.client);
  return new AstroRole(
    new ToolCatalog([
      new CurrentTimeTool(),
      new GenerateImageTool(
        wiring.client,
        wiring.bridge,
        wiring.imageModelDirectory,
        wiring.imageModelSelection,
        wiring.pictureModelGuidance,
      ),
      new SearchConversationsTool(wiring.bridge),
      ...documentTools(wiring.documentStore),
      ...documentInspectionTools({
        documentStore: wiring.documentStore,
        imageDescriber,
        defaultPaper: () => wiring.config.printedPaper,
        savedPaperPreset: () => wiring.readSavedPaperPreset(),
        buildDocumentPrintRequest: (targetDocument, paperSize) =>
          wiring.buildDocumentPrintRequest(targetDocument, paperSize),
        renderPdfPreview: (previewRequest, page) => wiring.bridge.renderExportPreview(previewRequest, page),
        captureCanvasRect: (rect) => wiring.bridge.captureCanvasRect(rect),
      }),
      ...browserTools(wiring.bridge),
      new YouTubeTranscriptTool(wiring.bridge),
      ...workFolderTools(wiring.bridge, imageDescriber),
    ]),
  );
}

/** Builds the conversation agent runner with Ground Control and Astro's full
 * tool catalog (time, image generation, conversation search, documents,
 * visual inspection, browser, YouTube transcripts, and work folder). */
export function buildAgentTurnRunner(wiring: AgentTurnRunnerWiring): AgentTurnRunner {
  // Ground Control answers only its own conversation; Astro, last, answers every other.
  return new AgentTurnRunner(
    wiring.client,
    [buildGroundControl(wiring), buildAstroRole(wiring)],
    (imageName) => wiring.bridge.loadGeneratedImage(imageName),
  );
}
