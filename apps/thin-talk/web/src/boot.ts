import type { ExportPaperPreset, PaperSize } from "./export/PaperSize";
import { ImageModelDirectory } from "./ImageModelDirectory";
import { ImageModelSelection } from "./ImageModelSelection";
import { AppConfig } from "./AppConfig";
import { HostChannel } from "./HostChannel";
import { SessionBridge } from "./SessionBridge";
import { SessionStore } from "./SessionStore";
import { AgentTurnRunner } from "./AgentTurnRunner";
import { CurrentTimeTool } from "./CurrentTimeTool";
import { GenerateImageTool } from "./GenerateImageTool";
import { SearchConversationsTool } from "./SearchConversationsTool";
import { ToolCatalog } from "./ToolCatalog";
import { DaemonClient } from "./DaemonClient";
import { TrustBoundary } from "./TrustBoundary";
import { MathPipeline } from "./MathPipeline";
import { DiagramPipeline } from "./DiagramPipeline";
import { Renderer } from "./Renderer";
import { TranscriptView } from "./TranscriptView";
import { JumpToLatestButton } from "./JumpToLatestButton";
import { ComposerView } from "./ComposerView";
import { SidebarView } from "./SidebarView";
import { wireSidebarSearch } from "./SidebarSearchWiring";
import { SidebarResizer } from "./SidebarResizer";
import { runConversationMenu } from "./ConversationMenuFlow";
import { ChatController } from "./ChatController";
import { AppShell } from "./AppShell";
import { ChatRole } from "./ChatRole";
import { CommunityInviteCard, replyJustFinished } from "./CommunityInviteCard";
import { DISCORD_INVITE_URL, HELP_URL } from "./ProjectLinks";
import { SidebarCornerMenu } from "./SidebarCornerMenu";
import { WorkFolderControl } from "./workfolder/WorkFolderControl";
import { ImageDescriber } from "./workfolder/ImageDescriber";
import { workFolderTools } from "./workfolder/WorkFolderTools";
import { AstronomicalGuideClient } from "./groundcontrol/AstronomicalGuideClient";
import { CheckAstronomicalTool } from "./groundcontrol/CheckAstronomicalTool";
import { CodingToolConnectionTool } from "./groundcontrol/CodingToolConnectionTool";
import { GroundControl } from "./groundcontrol/GroundControl";
import { AstroRole } from "./astro/AstroRole";
import { ReadGuideTool } from "./groundcontrol/ReadGuideTool";
import { ProblemReportCard } from "./ProblemReportCard";
import type { ReportActions } from "./ProblemReportCard";
import { ProblemReportClient } from "./ProblemReportClient";
import { WindowChrome } from "./WindowChrome";
import { refreshOnReturnToWindow } from "./WindowReturnRefresh";
import { HostCommandRouter } from "./HostCommandRouter";
import { hostCommandHandlers } from "./HostCommandWiring";
import { AstroCompanion } from "./astro/AstroCompanion";
import { AstroLibrary } from "./astro/AstroLibrary";
import { applyAstroPresentation } from "./astro/AstroPresentation";
import { PictureModelGuidance } from "./PictureModelGuidance";
import { ExportLauncher } from "./ExportLauncher";
import { ExportFormat } from "./export/ExportFormat";
import type { ExportableCanvasDocument, ExportSaveRequest } from "./export/ExportEnvironment";
import { MessagePicker } from "./MessagePicker";
import { BriefNotice } from "./BriefNotice";
import { ModelLoadNotice, isWaitingForFirstWords } from "./ModelLoadNotice";
import { SpeechClient } from "./speech/SpeechClient";
import { SelectionSpeakMenu } from "./speech/SelectionSpeakMenu";
import { SpeechAudioOutput, createWebAudioContext } from "./speech/SpeechAudioOutput";
import { SpeechController, documentSpeakMessageID } from "./speech/SpeechController";
import type { SpeechState } from "./speech/SpeechState";
import { DocumentStore } from "./documents/DocumentStore";
import type { CanvasDocument } from "./documents/CanvasDocument";
import { speakableDocumentText } from "./documents/DocumentSpeakButton";
import { documentTools } from "./documents/DocumentTools";
import { documentInspectionTools } from "./documents/DocumentInspectionTools";
import { DocumentPaneView } from "./documents/DocumentPaneView";
import { DocumentPaneResizer } from "./documents/DocumentPaneResizer";
import { browserTools } from "./browser/BrowserTools";
import { YouTubeTranscriptTool } from "./browser/YouTubeTranscriptTool";

function requireElement<T extends Element>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (!element) {
    throw new Error(`the page is missing its "${selector}" element`);
  }
  return element;
}

function showApplicationTitle(config: AppConfig): void {
  document.title = config.applicationTitle;
  const sidebarAppName = document.querySelector(".sidebar__app-name");
  if (sidebarAppName) {
    sidebarAppName.textContent = config.applicationTitle;
  }
}

/** Wires the right-hand document canvas pane, its resizer, and the composer reopen pill. */
function wireDocumentCanvas(
  documentStore: DocumentStore,
  renderer: Renderer,
  host: HostChannel,
  bridge: SessionBridge,
  exportLauncher: ExportLauncher,
  controller: ChatController,
  speech: SpeechController,
): {
  resizer: DocumentPaneResizer;
  activeExportableDocument: () => ExportableCanvasDocument | null;
  exportableBodyFor: (targetDocument: CanvasDocument) => HTMLElement;
  showSpeechState: (speechState: SpeechState, isGenerating: boolean) => void;
} {
  const canvasPaneElement = requireElement<HTMLElement>("#canvas-pane");
  const documentPaneView = new DocumentPaneView({
    container: canvasPaneElement,
    renderer,
    callbacks: {
      onSelectDocument: (documentID) => documentStore.openDocument(documentID),
      onCreateNew: (kind) => documentStore.createDocument("Untitled document", "", "user", kind, null, "edit"),
      onChangeKind: (documentID, kind) => documentStore.updateDocument({ documentID, kind, editedBy: "user" }),
      onDelete: (documentID) => {
        if (speech.state.messageID === documentSpeakMessageID(documentID)) {
          speech.stop();
        }
        documentStore.deleteDocument(documentID);
      },
      onRestoreRevision: (documentID, version) => documentStore.restoreRevision(documentID, version),
      onSetMode: (mode) => documentStore.setMode(mode),
      onEditContent: (documentID, content) => documentStore.editDocumentByUser(documentID, content),
      onFlushEdits: () => documentStore.flushEdits(),
      onRename: (documentID, title) => documentStore.renameDocument(documentID, title),
      onCopyMarkdown: (markdown) => host.postAction("copy", "", markdown),
      onSpeak: (activeDocument) => {
        const readableText = speakableDocumentText(activeDocument);
        if (readableText.length > 0) {
          speech.speakDocument(activeDocument.id, readableText);
        }
      },
      onStopSpeak: () => speech.stop(),
      onRenderArtifact: (content, kind) => bridge.renderArtifact(content, kind),
      onExport: (title, renderedBody, activeDocument) => {
        if (activeDocument != null && (activeDocument.kind === "html" || activeDocument.kind === "svg")) {
          const safeTitle = title.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
          const html =
            activeDocument.kind === "svg"
              ? `<!DOCTYPE html><html><head><meta charset="utf-8"><title>${safeTitle}</title></head><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;">${activeDocument.content}</body></html>`
              : activeDocument.content;
          void bridge
            .saveExport({ format: ExportFormat.WEB_PAGE, suggestedName: title, html, base64: null })
            .then((saveOutcome) => {
              if (saveOutcome.outcome === "saved") {
                exportLauncher.announceSaved(saveOutcome.fileName);
              }
            })
            .catch(() => undefined);
          return;
        }
        const kindLabel = activeDocument?.kind === "code" ? "Code" : "Markdown";
        void exportLauncher.openDocument(title, renderedBody, kindLabel);
      },
      onOpenExternal: (address) => host.postAction("openExternal", "", address),
      onClose: () => {
        if (speech.state.messageID?.startsWith("document:")) {
          speech.stop();
        }
        documentStore.closePane();
      },
    },
  });
  const documentsPillButton = requireElement<HTMLButtonElement>("#composer-documents");
  const documentsPillLabel = requireElement<HTMLElement>('[data-testid="composer-documents-label"]');
  documentsPillButton.addEventListener("click", () => documentStore.openLatestDocument());
  let wasDocumentPaneOpen = false;
  documentStore.subscribe((paneSnapshot) => {
    documentPaneView.render(paneSnapshot);
    if (paneSnapshot.isOpen && !wasDocumentPaneOpen) {
      // Hide the native side browser when opening a document so the two share the right slot.
      void bridge.setBrowserPaneOpen(false).catch(() => undefined);
    }
    wasDocumentPaneOpen = paneSnapshot.isOpen;
    const documentCount = paneSnapshot.documents.length;
    documentsPillButton.hidden = documentCount === 0 || paneSnapshot.isOpen;
    if (documentCount > 0) {
      documentsPillLabel.textContent = documentCount === 1 ? "Document" : `${documentCount} documents`;
    }
  });
  const resizer = new DocumentPaneResizer({
    paneElement: canvasPaneElement,
    onResizeEnd: (widthPixels) => controller.setDocumentPaneWidth(widthPixels),
  });
  const activeExportableDocument = (): ExportableCanvasDocument | null => {
    const snapshot = documentStore.snapshot();
    const activeDocument = snapshot.activeDocument;
    if (!snapshot.isOpen || activeDocument === null || activeDocument.kind === "html" || activeDocument.kind === "svg") {
      return null;
    }
    return {
      title: activeDocument.title,
      kindLabel: activeDocument.kind === "code" ? "Code" : "Markdown",
      renderedBody: documentPaneView.exportableBody(activeDocument),
    };
  };
  return {
    resizer,
    activeExportableDocument,
    exportableBodyFor: (targetDocument) => documentPaneView.exportableBody(targetDocument),
    showSpeechState: (speechState: SpeechState, isGenerating: boolean) => documentPaneView.showSpeechState(speechState, isGenerating),
  };
}

/** Wires exporting: the sheet the export script draws in, the message picker
 * and the brief notice that says a file was saved. */
function wireExport(
  controller: ChatController,
  transcript: TranscriptView,
  bridge: SessionBridge,
  diagrams: DiagramPipeline,
  printedPaper: PaperSize,
  activeCanvasDocument: () => ExportableCanvasDocument | null,
  briefNotice: BriefNotice,
): ExportLauncher {
  const picker = new MessagePicker(
    {
      appRoot: requireElement<HTMLElement>("#app"),
      transcriptElement: requireElement<HTMLElement>("#transcript"),
      pickBar: requireElement<HTMLElement>("#pick-bar"),
      pickCount: requireElement<HTMLElement>('[data-testid="pick-count"]'),
      doneButton: requireElement<HTMLButtonElement>('[data-testid="pick-done"]'),
      cancelButton: requireElement<HTMLButtonElement>('[data-testid="pick-cancel"]'),
    },
    transcript,
  );
  return new ExportLauncher({
    sheetElement: requireElement<HTMLElement>("#export-sheet"),
    printedPaper,
    controller,
    transcript,
    bridge,
    picker,
    notice: briefNotice,
    drawDiagramForPaper: (diagramSource) => diagrams.drawForPaper(diagramSource),
    activeCanvasDocument,
  });
}

/**
 * Wires every client component to the page's elements and starts the shell.
 * Both the production entry (main.ts) and the test harness call this, so there
 * is exactly one wiring path and a test boot is the production boot.
 */
export function bootChatClient(): AppShell {
  const config = AppConfig.fromWindow(window.__thintalkConfig);
  showApplicationTitle(config);
  const windowChrome = new WindowChrome(requireElement<HTMLElement>("#app"));
  windowChrome.applyTitlebarInset(config.titlebarInset);
  const host = new HostChannel();
  // Every way into the Models page (the composer's panel, the speech
  // controller, Astro and the sidebar's corner menu) opens it through this
  // one function, so its address has one owner: `config.modelsPageURL`.
  const openModelsPage = (): void => host.postAction("openExternal", "", config.modelsPageURL);
  const bridge = new SessionBridge((request) => host.postSessionCall(request));
  const store = new SessionStore(bridge);
  const client = new DaemonClient(config);

  const speechClient = new SpeechClient(config.daemonBaseURL);
  // One notice above the message field for every short message: a saved
  // export, or a chosen voice that is no longer installed.
  const briefNotice = new BriefNotice(requireElement<HTMLElement>("#brief-notice"));
  const speech = new SpeechController({
    output: new SpeechAudioOutput(createWebAudioContext),
    fetchSpokenPiece: (pieceRequest) => speechClient.fetchSpokenPiece(pieceRequest),
    listVoiceModels: () => speechClient.listVoiceModels(),
    openModelsPage,
    // The controller owns the saved preferences; it is built further down,
    // and Speak is only pressed once the page is running.
    currentVoiceChoice: () => controller.voiceChoice,
    onChosenVoiceUnavailable: () => {
      controller.setVoiceChoice(null);
      briefNotice.show("The voice you chose isn't available any more, so Speak used the default voice.");
    },
  });

  const trust = new TrustBoundary();
  const math = new MathPipeline(trust);
  const diagrams = new DiagramPipeline();
  const renderer = new Renderer({ trust, math, diagrams });

  const transcript = new TranscriptView({
    transcript: requireElement<HTMLElement>("#transcript"),
    emptyState: requireElement<HTMLElement>("#empty-state"),
    renderer,
    onAction: (action) => {
      if (action.kind === "copy") {
        // The host owns the pasteboard, so the text travels in the action detail.
        // A code block's Copy button brings its own text; a message's Copy
        // button asks for the whole rendered answer.
        const copiedText = action.detail.length > 0 ? action.detail : transcript.renderedText(action.messageID);
        host.postAction("copy", action.messageID, copiedText);
        return;
      }
      if (action.kind === "speakAnswer") {
        const spokenReply = transcript.latestMessages().find((message) => message.id === action.messageID);
        if (spokenReply !== undefined) {
          speech.press(spokenReply.id, spokenReply.markdown);
        }
        return;
      }
      if (action.kind === "stopSpeakAnswer") {
        speech.stop();
        return;
      }
      if (action.kind === "regenerateAnswer") {
        speech.stop();
        controller.regenerate();
        return;
      }
      if (action.kind === "editMessage") {
        speech.stop();
        controller.editUserMessage(action.messageID, action.detail);
        return;
      }
      if (action.kind === "switchAlternate") {
        speech.stop();
        controller.switchAlternate(action.messageID, action.detail === "-1" ? -1 : 1);
        return;
      }
      if (action.kind === "exportAnswer") {
        void exportLauncher.open({ kind: "oneAnswer", messageID: action.messageID });
        return;
      }
      if (action.kind === "openDocument") {
        documentStore.openDocument(action.detail);
        return;
      }
      if (action.kind === "saveImage" || action.kind === "copyImage") {
        host.postAction(action.kind === "saveImage" ? "saveGeneratedImage" : "copyGeneratedImage", "", action.detail);
        return;
      }
      host.postAction("openExternal", "", action.detail);
    },
    onError: (detail) => host.postError(detail),
  });

  // One choice of image model and one list of installed image models, shared
  // by the controller (which draws the composer's model panel) and the image tool
  // (which draws pictures), so the two can never disagree.
  const imageModelDirectory = new ImageModelDirectory(client);
  const imageModelSelection = new ImageModelSelection();
  const pictureModelGuidance = new PictureModelGuidance();
  const composerField = requireElement<HTMLTextAreaElement>("#composer-input");
  const composer = new ComposerView({
    field: composerField,
    sendButton: requireElement<HTMLButtonElement>('[data-testid="composer-send"]'),
    stopButton: requireElement<HTMLButtonElement>('[data-testid="composer-stop"]'),
    retryButton: requireElement<HTMLButtonElement>('[data-testid="composer-retry"]'),
    modelControl: requireElement<HTMLButtonElement>('[data-testid="composer-model"]'),
    modelLabel: requireElement<HTMLElement>('[data-testid="composer-model-label"]'),
    modelPanel: requireElement<HTMLElement>('[data-testid="composer-model-menu"]'),
    banner: requireElement<HTMLElement>('[data-testid="composer-banner"]'),
    bannerMessage: requireElement<HTMLElement>('[data-testid="banner-message"]'),
    bannerNextAction: requireElement<HTMLElement>('[data-testid="banner-next-action"]'),
    onAction: (action) => {
      switch (action.kind) {
        case "send":
          // Silence at the press itself, not once the answer starts: the reply
          // being read scrolls away under the new question, taking its Stop
          // button out of sight.
          speech.stop();
          controller.send(action.detail, action.attachments);
          return;
        case "stop":
          void controller.stop();
          return;
        case "retry":
          controller.retry();
          return;
        case "selectModel":
          controller.selectModel(action.detail);
          return;
        case "selectImageModel":
          controller.selectImageModel(action.detail);
          return;
        case "openModelPanel":
          void controller.refreshImageModels();
          return;
        case "setTools":
          controller.setToolsEnabled(action.detail === "on");
          return;
        case "openModelsPage":
          openModelsPage();
          return;
        case "editLastUserMessage":
          transcript.beginEditingLastUserMessage();
          return;
      }
    },
  });

  let notifySearchQuery: (query: string) => void = () => undefined;
  const sidebar = new SidebarView({
    newChatButton: requireElement<HTMLButtonElement>('[data-testid="sidebar-new-chat"]'),
    sessionList: requireElement<HTMLElement>("#session-list"),
    searchInput: document.querySelector<HTMLInputElement>("#sidebar-search"),
    onSelect: (sessionID, messageID) => {
      void controller.openSession(sessionID).then(() => {
        if (messageID != null) {
          transcript.scrollToMessage(messageID);
        }
      });
    },
    onNewChat: () => void controller.newChat(),
    onConversationMenu: (sessionID) => void runConversationMenu(sessionID, { bridge, sidebar, controller, exportLauncher }),
    onRename: (sessionID, title) => void controller.renameSession(sessionID, title),
    onSearchQuery: (query) => notifySearchQuery(query),
  });
  const sidebarSearch = wireSidebarSearch({ sidebar, store, bridge, transcript });
  notifySearchQuery = (query) => sidebarSearch.search.updateQuery(query);

  const sidebarResizer = new SidebarResizer({
    sidebarElement: requireElement<HTMLElement>("#sidebar"),
    onResizeEnd: (widthPixels) => controller.setSidebarWidth(widthPixels),
  });

  // Which conversation is Ground Control's is kept with the profile, which
  // is read after the controller exists, so the helper asks at each turn.
  const groundControlLink: { conversationID: () => string } = { conversationID: () => "" };
  const groundControlGuide = new AstronomicalGuideClient({ daemonBaseURL: config.daemonBaseURL });
  const connectCodingTool = new CodingToolConnectionTool(bridge);
  const checkAstronomical = new CheckAstronomicalTool({
    daemonBaseURL: config.daemonBaseURL,
    readCodingToolStatuses: () => connectCodingTool.statusOfEveryTool(AbortSignal.timeout(10_000)),
  });
  const groundControl = new GroundControl({
    guide: groundControlGuide,
    toolCatalog: new ToolCatalog([new ReadGuideTool(groundControlGuide), checkAstronomical, connectCodingTool]),
    isHelperConversation: (conversationID) => conversationID === groundControlLink.conversationID(),
    installedChatModels: () => client.fetchModels(),
  });
  let persistDocuments: (documents: readonly CanvasDocument[], immediate: boolean) => void = () => undefined;
  const documentStore = new DocumentStore({
    onDocumentsChanged: (documents, immediate) => persistDocuments(documents, immediate),
  });
  const imageDescriber = new ImageDescriber(client);
  let readSavedPaperPreset: () => ExportPaperPreset | undefined = () => undefined;
  let buildDocumentPrintRequest: (targetDocument: CanvasDocument, paperSize: ExportPaperPreset | undefined) => Promise<ExportSaveRequest> = () =>
    Promise.reject(new Error("Print preview is not ready yet."));
  const controller = new ChatController({
    client,
    streamer: new AgentTurnRunner(
      client,
      // Ground Control answers only its own conversation; Astro, last,
      // answers every other.
      [groundControl, new AstroRole(new ToolCatalog([
        new CurrentTimeTool(),
        new GenerateImageTool(client, bridge, imageModelDirectory, imageModelSelection, pictureModelGuidance),
        new SearchConversationsTool(bridge),
        ...documentTools(documentStore),
        ...documentInspectionTools({
          documentStore,
          imageDescriber,
          defaultPaper: () => config.printedPaper,
          savedPaperPreset: () => readSavedPaperPreset(),
          buildDocumentPrintRequest: (targetDocument, paperSize) => buildDocumentPrintRequest(targetDocument, paperSize),
          renderPdfPreview: (previewRequest, page) => bridge.renderExportPreview(previewRequest, page),
          captureCanvasRect: (rect) => bridge.captureCanvasRect(rect),
        }),
        ...browserTools(bridge),
        new YouTubeTranscriptTool(bridge),
        ...workFolderTools(bridge, imageDescriber),
      ]))],
      (imageName) => bridge.loadGeneratedImage(imageName),
    ),
    bridge,
    store,
    imageModelDirectory,
    imageModelSelection,
    documentStore,
  });
  persistDocuments = (documents, immediate) => controller.saveDocuments(documents, immediate);
  const modelLoadNotice = new ModelLoadNotice({
    readModelLoadActivity: () => client.modelLoadActivity(),
    transcriptElement: requireElement<HTMLElement>("#transcript"),
    onModelLoading: () => controller.noteModelLoadingActivity(),
  });
  controller.subscribe((publishedState) => modelLoadNotice.setWaitingForFirstWords(isWaitingForFirstWords(publishedState)));
  // Buttons follow the speech state, and wait while an answer is written,
  // since the engine is busy; the controller decides when the conversation
  // moving on ends a reading.
  let latestIsGenerating = false;
  let syncDocumentSpeech: (speechState: SpeechState, isGenerating: boolean) => void = () => undefined;
  const selectionSpeakMenu = new SelectionSpeakMenu({
    transcript: requireElement<HTMLElement>("#transcript"),
    onSpeakSelection: (selectedText) => speech.speakSelection(selectedText),
    onToggleActiveSelection: () => speech.toggleActiveSelection(),
    onStopSelection: () => speech.stop(),
  });
  speech.subscribe((speechState) => {
    transcript.showSpeech(speechState, latestIsGenerating);
    syncDocumentSpeech(speechState, latestIsGenerating);
    selectionSpeakMenu.showSpeechState(speechState, latestIsGenerating);
  });
  const jumpToLatestButton = new JumpToLatestButton(
    requireElement<HTMLElement>("#surface"),
    () => transcript.jumpToLatest(),
  );
  let latestIsAwayFromBottom = false;
  transcript.observeFollowState((isAway) => {
    latestIsAwayFromBottom = isAway;
    jumpToLatestButton.update(isAway, latestIsGenerating);
  });
  controller.subscribe((publishedState) => {
    latestIsGenerating = publishedState.composer.isStreaming;
    sidebarSearch.onSessionsPublished(publishedState.sessions);
    jumpToLatestButton.update(latestIsAwayFromBottom, latestIsGenerating);
    speech.followConversation({
      isGenerating: latestIsGenerating,
      activeSessionID: publishedState.activeSessionID,
      shownMessageIDs: new Set(publishedState.transcript.messages.map((message) => message.id)),
    });
    transcript.showSpeech(speech.state, latestIsGenerating);
    syncDocumentSpeech(speech.state, latestIsGenerating);
    selectionSpeakMenu.showSpeechState(speech.state, latestIsGenerating);
  });
  let readActiveCanvasDocument: () => ExportableCanvasDocument | null = () => null;
  const exportLauncher = wireExport(controller, transcript, bridge, diagrams, config.printedPaper, () => readActiveCanvasDocument(), briefNotice);
  const { resizer: documentPaneResizer, activeExportableDocument, exportableBodyFor, showSpeechState } = wireDocumentCanvas(
    documentStore, renderer, host, bridge, exportLauncher, controller, speech,
  );
  syncDocumentSpeech = showSpeechState;
  readActiveCanvasDocument = activeExportableDocument;
  readSavedPaperPreset = () => controller.exportChoices?.paperSize;
  buildDocumentPrintRequest = (targetDocument, paperSize) => {
    const kindLabel = targetDocument.kind === "code" ? "Code" : "Markdown";
    return exportLauncher.buildDocumentPrintRequest(targetDocument.title, exportableBodyFor(targetDocument), kindLabel, paperSize);
  };
  const shell = new AppShell({ controller, transcript, composer, sidebar, host, sidebarResizer, documentPaneResizer });
  shell.start();
  let shownConversationID: string | null = null;
  const astro = new AstroCompanion({
    bridge,
    library: new AstroLibrary(client),
    problemReports: new ProblemReportClient({ daemonBaseURL: config.daemonBaseURL }),
    reportActions: reportActionsFor(host),
    voiceSettings: {
      listVoiceModels: () => speechClient.fetchVoiceModelDetails(),
      currentVoiceChoice: () => controller.voiceChoice,
      chooseVoice: (voiceChoice) => controller.setVoiceChoice(voiceChoice),
      previewVoice: (voiceChoice) => speech.previewVoice(voiceChoice),
      stopPreview: () => speech.stop(),
      onSpeechStateChange: (listener) => speech.subscribe(listener),
      openModelsPage,
    },
    getStartedOverlay: requireElement<HTMLElement>("#get-started"),
    settingsOverlay: requireElement<HTMLElement>("#settings"),
    emptyState: requireElement<HTMLElement>("#empty-state"),
    homeBelowComposer: requireElement<HTMLElement>("#astro-home-below"),
    composerField,
    skillLaunchers: requireElement<HTMLElement>("#skill-launchers"),
    startNewChat: () => controller.newChat(),
    applyPresentation: (persona) => applyAstroPresentation({ appRoot: requireElement<HTMLElement>("#app"), transcript, composer, pictureModelGuidance }, persona),
    onModelInstalled: () => {
      void controller.refreshInstalledModels();
    },
    restartEngine: config.canRestartEngine ? () => host.requestEngineRestart() : null,
    openModelsPage,
    shownConversationID: () => shownConversationID,
  });
  wireProblemReports(controller, config, host, astro);
  const workFolderControl = new WorkFolderControl(
    requireElement<HTMLButtonElement>('[data-testid="composer-work-folder"]'),
    requireElement<HTMLElement>('[data-testid="composer-work-folder-name"]'),
    bridge,
  );
  let wasStreaming = false;
  controller.subscribe((publishedState) => {
    shownConversationID = publishedState.activeSessionID;
    astro.showFileHandOver(publishedState.composer.toolsAvailable && publishedState.composer.toolsEnabled);
    workFolderControl.showConversation(publishedState.activeSessionID);
    const isStreamingNow = publishedState.composer.isStreaming;
    if (wasStreaming && !isStreamingNow) {
      void workFolderControl.refresh();
    }
    wasStreaming = isStreamingNow;
  });
  groundControlLink.conversationID = () => astro.groundControlConversationID;
  const askGroundControl = wireGroundControl(controller, astro, composerField);
  wireSidebarCorner(requireElement<HTMLElement>("#sidebar"), astro, host, openModelsPage, askGroundControl);
  new HostCommandRouter(
    hostCommandHandlers({
      controller,
      transcript,
      composerField,
      host,
      windowChrome,
      astro,
      exportLauncher,
      closeDocumentPane: () => documentStore.closePane(),
      toggleDocumentPane: () => documentStore.togglePane(),
    }),
  ).install(window);
  refreshOnReturnToWindow(window, document, () => {
    void controller.refreshInstalledModels();
    astro.personReturned();
  });
  void controller.load();
  void astro.start();
  return shell;
}

/** Ground Control's conversation: follows the window in and out of it, and
 * returns what "Chat for setup help" does. The helper keeps one conversation,
 * so asking again comes back to what was already said; a first ask, or one
 * after that conversation was deleted, starts it. */
function wireGroundControl(controller: ChatController, astro: AstroCompanion, composerField: HTMLTextAreaElement): () => void {
  let savedConversationIDs: readonly string[] = [];
  let activeConversationID: string | null = null;
  controller.subscribe((publishedState) => {
    savedConversationIDs = publishedState.sessions.map((session) => session.id);
    activeConversationID = publishedState.activeSessionID;
    astro.showHelperConversation(activeConversationID !== null && activeConversationID === astro.groundControlConversationID);
  });
  const openHelperConversation = async (): Promise<void> => {
    const helperConversationID = astro.groundControlConversationID;
    if (helperConversationID !== "" && (helperConversationID === activeConversationID || savedConversationIDs.includes(helperConversationID))) {
      await controller.openSession(helperConversationID);
    } else {
      await controller.newChat();
      if (activeConversationID !== null) {
        astro.rememberGroundControlConversation(activeConversationID);
        astro.showHelperConversation(true);
      }
    }
    composerField.focus();
  };
  return () => void openHelperConversation();
}

/** The sidebar's bottom-left corner: the person's name and the menu of
 * Settings, models, the community, reporting a problem and help. */
function wireSidebarCorner(sidebar: HTMLElement, astro: AstroCompanion, host: HostChannel, openModelsPage: () => void, askGroundControl: () => void): void {
  const openExternal = (address: string): void => host.postAction("openExternal", "", address);
  const corner = new SidebarCornerMenu({
    document,
    actions: {
      openSettings: () => astro.openSettings(),
      openModelsPage,
      askGroundControl,
      openCommunity: () => openExternal(DISCORD_INVITE_URL),
      reportProblem: () => astro.openProblemReport(),
      openHelp: () => openExternal(HELP_URL),
    },
  });
  sidebar.append(corner.element);
  astro.onNameChange((nickname) => corner.showName(nickname));
}

/** Copying and opening a page are done by the Mac app, on this Mac. */
function reportActionsFor(host: HostChannel): ReportActions {
  return {
    copyText: (copiedText) => host.postAction("copy", "", copiedText),
    openExternal: (address) => host.postAction("openExternal", "", address),
  };
}

/** Offers a problem report when a failure is shown, and when the window comes
 * back to the front, since a download can fail while it is elsewhere. Under
 * it sits the one-time invitation to the community, offered after the first
 * reply that finishes. */
function wireProblemReports(controller: ChatController, config: AppConfig, host: HostChannel, astro: AstroCompanion): void {
  const reportActions = reportActionsFor(host);
  const problemReportCard = new ProblemReportCard({
    client: new ProblemReportClient({ daemonBaseURL: config.daemonBaseURL }),
    actions: reportActions,
    document,
    placeAfter: requireElement<HTMLElement>("#failure-banner"),
  });
  const communityInviteCard = new CommunityInviteCard({
    document,
    placeAfter: problemReportCard.element,
    openExternal: reportActions.openExternal,
    hasAnswered: () => astro.hasAnsweredCommunityInvite,
    recordAnswered: () => astro.recordCommunityInviteAnswered(),
    // Two cards above the message field crowd it, and a failure is no
    // moment to invite anyone.
    isCrowded: () => !problemReportCard.element.hidden,
  });
  let isFailureShown = false;
  let wasStreaming = false;
  controller.subscribe((publishedState) => {
    const isFailureShownNow = publishedState.composer.failure !== null;
    if (isFailureShownNow && !isFailureShown) {
      void problemReportCard.refresh();
    }
    isFailureShown = isFailureShownNow;
    const isStreamingNow = publishedState.composer.isStreaming;
    const newestMessage = publishedState.transcript.messages[publishedState.transcript.messages.length - 1];
    const newestIsWrittenReply = newestMessage?.role === ChatRole.ASSISTANT && newestMessage.markdown.trim() !== "";
    if (replyJustFinished(wasStreaming, { isStreaming: isStreamingNow, isFailureShown: isFailureShownNow, newestIsWrittenReply })) {
      communityInviteCard.replyFinished();
    }
    wasStreaming = isStreamingNow;
  });
  window.addEventListener("focus", () => void problemReportCard.refresh());
  void problemReportCard.refresh();
}
