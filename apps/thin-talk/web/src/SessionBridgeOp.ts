/**
 * The session-file operations the page may ask the Swift host to perform. The
 * page never touches the filesystem directly (the web view uses a
 * non-persistent data store), so every durable read and write crosses this
 * bridge.
 */
export enum SessionBridgeOp {
  LIST = "list",
  LOAD = "load",
  SAVE = "save",
  DELETE = "delete",
  RENAME = "rename",
  LOAD_PREFS = "loadPrefs",
  SAVE_PREFS = "savePrefs",
  LOAD_ASTRO_PROFILE = "loadAstroProfile",
  SAVE_ASTRO_PROFILE = "saveAstroProfile",
  STORE_GENERATED_IMAGE = "storeGeneratedImage",
  DELETE_GENERATED_IMAGES = "deleteGeneratedImages",
  LOAD_GENERATED_IMAGE = "loadGeneratedImage",
  USE_HOST_TOOL = "useHostTool",
  CANCEL_HOST_TOOL_CALL = "cancelHostToolCall",
  /** Connects a coding tool to this app, or undoes that, after the person
   * says yes on the host's sheet. */
  CONNECT_CODING_TOOL = "connectCodingTool",
  /** One use of a work folder tool: the host settles paths, asks the
   * person when the rules say so, and does the work. */
  USE_WORK_FOLDER_TOOL = "useWorkFolderTool",
  /** The name of the folder a conversation works in. */
  WORK_FOLDER_STATE = "workFolderState",
  /** The folder button's menu: choose a folder or show it in Finder. */
  SHOW_WORK_FOLDER_MENU = "showWorkFolderMenu",
  /** The paper and eye buttons' open panel: the picked file is handed over
   * to the conversation, which lets Astro read it where it is. */
  CHOOSE_FILE_TO_HAND_OVER = "chooseFileToHandOver",
  SHOW_CONVERSATION_MENU = "showConversationMenu",
  /** Asks where to save an exported file and writes it there. */
  SAVE_EXPORT = "saveExport",
  /** Opens the native macOS Print sheet (with print preview) for a PDF export. */
  PRINT_EXPORT = "printExport",
  /** Renders an export PDF's discrete pages as image data URLs via PDFKit. */
  RENDER_EXPORT_PREVIEW = "renderExportPreview",
  /** Captures a raster JPEG snapshot of a visible rect inside the web view. */
  CAPTURE_CANVAS_RECT = "captureCanvasRect",
  /** Runs one validated embedded-browser tool in the native side pane. */
  USE_BROWSER_TOOL = "useBrowserTool",
  /** Shows or hides the native side browser pane (without clearing its session). */
  SET_BROWSER_PANE_OPEN = "setBrowserPaneOpen",
  /** Registers an HTML or SVG artifact with the host and returns its sandbox URL. */
  RENDER_ARTIFACT = "renderArtifact",
  /** Downloads a YouTube video's public caption transcript natively. */
  GET_YOUTUBE_TRANSCRIPT = "getYouTubeTranscript",
  /** Starts native macOS microphone recording (requesting permission on first use). */
  START_DICTATION = "startDictation",
  /** Stops native microphone recording and returns 16 kHz mono WAV bytes. */
  STOP_DICTATION = "stopDictation",
  /** Cancels an active microphone recording and discards captured samples. */
  CANCEL_DICTATION = "cancelDictation",
  /** Opens macOS System Settings directly at Privacy & Security -> Microphone. */
  OPEN_MICROPHONE_SETTINGS = "openMicrophoneSettings",
  /** Starts continuous hands-free Speech-to-Speech voice capture with AEC & VAD. */
  VOICE_SESSION_START = "voiceSessionStart",
  /** Stops continuous Speech-to-Speech voice capture. */
  VOICE_SESSION_STOP = "voiceSessionStop",
  /** Toggles microphone mute on the active voice session. */
  VOICE_SESSION_SET_MUTED = "voiceSessionSetMuted",
  /** Informs native VAD whether assistant TTS audio is currently playing (for barge-in). */
  VOICE_SESSION_SET_ASSISTANT_SPEAKING = "voiceSessionSetAssistantSpeaking",
  /** Immediately flushes the in-progress utterance (`Send now`) without waiting for silence. */
  VOICE_SESSION_COMMIT_UTTERANCE = "voiceSessionCommitUtterance",
  /** Schedules one synthesized TTS WAV piece on the native Voice Mode AVAudioEngine downlink. */
  VOICE_SESSION_PLAY_AUDIO = "voiceSessionPlayAudio",
  /** Immediately stops native Voice Mode downlink TTS playback (barge-in or turn reset). */
  VOICE_SESSION_STOP_AUDIO = "voiceSessionStopAudio",
  /** Turns the bytes of an attached PDF, Word, RTF or OpenDocument file into
   * plain text with macOS's own document readers. */
  EXTRACT_DOCUMENT_TEXT = "extractDocumentText",
}
