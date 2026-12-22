import Foundation

/// Exhaustive Swift mirror of TypeScript's `SessionBridgeOp` (`web/src/SessionBridgeOp.ts`).
///
/// Centralizing every bridge operation in one `CaseIterable` enum replaces nine
/// disconnected `Set<String>` tables across `CanvasCoordinator` extensions and lets
/// `SessionBridgeOperationContractTests` verify 1-to-1 parity with TypeScript.
enum SessionBridgeOperation: String, CaseIterable, Sendable {
  case list
  case load
  case save
  case delete
  case rename
  case loadPrefs
  case savePrefs
  case loadAstroProfile
  case saveAstroProfile
  case storeGeneratedImage
  case deleteGeneratedImages
  case loadGeneratedImage
  case useHostTool
  case cancelHostToolCall
  case connectCodingTool
  case useWorkFolderTool
  case workFolderState
  case showWorkFolderMenu
  case chooseFileToHandOver
  case showConversationMenu
  case saveExport
  case printExport
  case renderExportPreview
  case captureCanvasRect
  case useBrowserTool
  case setBrowserPaneOpen
  case renderArtifact
  case getYouTubeTranscript
  case startDictation
  case stopDictation
  case cancelDictation
  case openMicrophoneSettings
  case voiceSessionStart
  case voiceSessionStop
  case voiceSessionSetMuted
  case voiceSessionSetAssistantSpeaking
  case voiceSessionCommitUtterance
  case voiceSessionPlayAudio
  case voiceSessionStopAudio
  case extractDocumentText

  /// Which execution lane handles this operation inside `CanvasCoordinator`.
  enum ExecutionLane: Sendable {
    case storeQueue
    case hostTool
    case sheet
    case browser
    case dictation
    case voice
    case documentText
    case exportOrSnapshot
    case conversationMenu
  }

  var executionLane: ExecutionLane {
    switch self {
    case .list, .load, .save, .delete, .rename,
      .loadPrefs, .savePrefs, .loadAstroProfile, .saveAstroProfile,
      .storeGeneratedImage, .deleteGeneratedImages, .loadGeneratedImage:
      .storeQueue
    case .useHostTool, .cancelHostToolCall:
      .hostTool
    case .connectCodingTool, .useWorkFolderTool, .workFolderState,
      .showWorkFolderMenu, .chooseFileToHandOver:
      .sheet
    case .useBrowserTool, .setBrowserPaneOpen, .renderArtifact, .getYouTubeTranscript:
      .browser
    case .startDictation, .stopDictation, .cancelDictation, .openMicrophoneSettings:
      .dictation
    case .voiceSessionStart, .voiceSessionStop, .voiceSessionSetMuted,
      .voiceSessionSetAssistantSpeaking, .voiceSessionCommitUtterance,
      .voiceSessionPlayAudio, .voiceSessionStopAudio:
      .voice
    case .extractDocumentText:
      .documentText
    case .saveExport, .printExport, .renderExportPreview, .captureCanvasRect:
      .exportOrSnapshot
    case .showConversationMenu:
      .conversationMenu
    }
  }
}
