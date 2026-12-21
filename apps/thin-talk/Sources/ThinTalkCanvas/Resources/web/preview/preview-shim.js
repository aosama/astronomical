"use strict";
(() => {
  // src/SessionBridgeError.ts
  var SessionBridgeError = class extends Error {
    constructor(message, options) {
      super(message, options);
      this.name = "SessionBridgeError";
    }
  };

  // src/preview/previewVoiceSession.ts
  var previewVoiceTimer = null;
  var previewVoiceActive = false;
  var previewVoiceMuted = false;
  var previewVoiceTick = 0;
  function previewVoiceQueryMode() {
    if (typeof window === "undefined") {
      return null;
    }
    try {
      return new URLSearchParams(window.location.search).get("voice");
    } catch {
      return null;
    }
  }
  function emitPreviewVoiceEvent(event) {
    if (typeof window !== "undefined") {
      window.__thintalkVoiceEvents?.(event);
    }
  }
  function startPreviewVoiceSession() {
    stopPreviewVoiceSession();
    const voicePreviewMode = previewVoiceQueryMode();
    if (voicePreviewMode === "denied") {
      return { outcome: "permissionDenied" };
    }
    if (voicePreviewMode === "unavailable") {
      return { outcome: "unavailable", reason: "No microphone or audio input device is connected." };
    }
    previewVoiceActive = true;
    if (typeof window !== "undefined") {
      window.__thintalkPreviewEmitVoiceEvent = (event) => emitPreviewVoiceEvent(event);
      previewVoiceTimer = setInterval(() => {
        previewVoiceTick += 1;
        const syntheticLevel = previewVoiceMuted ? 0 : 0.22 + 0.34 * Math.abs(Math.sin(previewVoiceTick * 0.45));
        emitPreviewVoiceEvent({ type: "level", level: Number(syntheticLevel.toFixed(3)) });
      }, 90);
    }
    return { outcome: "started" };
  }
  function stopPreviewVoiceSession() {
    if (previewVoiceTimer !== null) {
      clearInterval(previewVoiceTimer);
      previewVoiceTimer = null;
    }
    previewVoiceActive = false;
    previewVoiceMuted = false;
    previewVoiceTick = 0;
    if (typeof window !== "undefined") {
      delete window.__thintalkPreviewEmitVoiceEvent;
    }
  }
  function setPreviewVoiceMuted(muted) {
    previewVoiceMuted = muted;
    if (previewVoiceActive && muted) {
      emitPreviewVoiceEvent({ type: "level", level: 0 });
    }
  }
  function commitPreviewVoiceUtterance(wavBase64) {
    if (!previewVoiceActive || previewVoiceMuted) {
      return;
    }
    emitPreviewVoiceEvent({
      type: "utterance",
      audioBase64: wavBase64,
      mimeType: "audio/wav",
      durationMilliseconds: 900
    });
  }

  // src/preview/handleSessionCall.ts
  var previewStoredImages = /* @__PURE__ */ new Map();
  function makePreviewDictationWavBase64() {
    const sampleCount = 8e3;
    const dataLength = sampleCount * 2;
    const buffer = new ArrayBuffer(44 + dataLength);
    const view = new DataView(buffer);
    const writeAscii = (offset, text) => {
      for (let index = 0; index < text.length; index += 1) {
        view.setUint8(offset + index, text.charCodeAt(index));
      }
    };
    writeAscii(0, "RIFF");
    view.setUint32(4, 36 + dataLength, true);
    writeAscii(8, "WAVE");
    writeAscii(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16e3, true);
    view.setUint32(28, 32e3, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeAscii(36, "data");
    view.setUint32(40, dataLength, true);
    for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex += 1) {
      const sample = Math.round(Math.sin(2 * Math.PI * 440 * sampleIndex / 16e3) * 6e3);
      view.setInt16(44 + sampleIndex * 2, sample, true);
    }
    const bytes = new Uint8Array(buffer);
    let binary = "";
    for (let index = 0; index < bytes.length; index += 1) {
      binary += String.fromCharCode(bytes[index] ?? 0);
    }
    return btoa(binary);
  }
  function previewDictationQueryMode() {
    try {
      return typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("dictation") ?? "" : "";
    } catch {
      return "";
    }
  }
  function stringField(payload, key) {
    if (typeof payload !== "object" || payload === null) {
      throw new SessionBridgeError(`payload for "${key}" must be an object`);
    }
    const value = payload[key];
    if (typeof value !== "string") {
      throw new SessionBridgeError(`payload field "${key}" must be a string`);
    }
    return value;
  }
  function normalizeSave(payload) {
    if (typeof payload !== "object" || payload === null) {
      throw new SessionBridgeError("save payload must be an object");
    }
    const record = payload;
    return {
      id: stringField(record, "id"),
      title: typeof record["title"] === "string" ? record["title"] : "",
      updatedAt: typeof record["updatedAt"] === "string" ? record["updatedAt"] : "",
      messages: Array.isArray(record["messages"]) ? record["messages"] : [],
      ...Array.isArray(record["documents"]) ? { documents: record["documents"] } : {},
      ...typeof record["skill"] === "string" ? { skill: record["skill"] } : {},
      ...typeof record["customInstructions"] === "string" ? { customInstructions: record["customInstructions"] } : {},
      ...typeof record["temperature"] === "number" ? { temperature: record["temperature"] } : {},
      ...typeof record["reasoningEffort"] === "string" ? { reasoningEffort: record["reasoningEffort"] } : {},
      ...record["pinned"] === true && record["archived"] !== true ? { pinned: true } : {},
      ...record["archived"] === true ? { archived: true } : {}
    };
  }
  function handleSessionCall(op, payload, adapter) {
    switch (op) {
      case "list" /* LIST */:
        return adapter.listSessions();
      case "load" /* LOAD */:
        return adapter.loadSession(stringField(payload, "id"));
      case "save" /* SAVE */: {
        adapter.saveSession(normalizeSave(payload));
        return null;
      }
      case "delete" /* DELETE */:
        adapter.deleteSession(stringField(payload, "id"));
        return null;
      case "rename" /* RENAME */:
        adapter.renameSession(stringField(payload, "id"), stringField(payload, "title"));
        return null;
      case "showConversationMenu" /* SHOW_CONVERSATION_MENU */:
        return { choice: "dismissed" };
      case "chooseFileToHandOver" /* CHOOSE_FILE_TO_HAND_OVER */:
        return { outcome: "chosen", path: "~/Documents/essay.docx" };
      case "loadPrefs" /* LOAD_PREFS */:
        return adapter.loadPreferences();
      case "savePrefs" /* SAVE_PREFS */:
        adapter.savePreferences(payload);
        return null;
      case "loadAstroProfile" /* LOAD_ASTRO_PROFILE */:
        return adapter.loadAstroProfile();
      case "saveAstroProfile" /* SAVE_ASTRO_PROFILE */:
        adapter.saveAstroProfile(payload);
        return null;
      case "useBrowserTool" /* USE_BROWSER_TOOL */:
        return { outcome: "unavailable", reason: "the side browser is only available in the macOS app" };
      case "setBrowserPaneOpen" /* SET_BROWSER_PANE_OPEN */:
        return null;
      case "renderArtifact" /* RENDER_ARTIFACT */:
        return { url: "" };
      case "getYouTubeTranscript" /* GET_YOUTUBE_TRANSCRIPT */:
        return { outcome: "unavailable", reason: "YouTube transcripts are only available in the macOS app" };
      case "printExport" /* PRINT_EXPORT */:
        return { outcome: "cancelled" };
      case "renderExportPreview" /* RENDER_EXPORT_PREVIEW */:
        return null;
      case "captureCanvasRect" /* CAPTURE_CANVAS_RECT */:
        return null;
      case "storeGeneratedImage" /* STORE_GENERATED_IMAGE */: {
        const base64 = stringField(payload, "base64");
        const imageName = `${crypto.randomUUID()}.png`;
        previewStoredImages.set(imageName, { base64, mimeType: "image/png" });
        return { imageName };
      }
      case "loadGeneratedImage" /* LOAD_GENERATED_IMAGE */: {
        const imageName = stringField(payload, "imageName");
        return previewStoredImages.get(imageName) ?? null;
      }
      case "deleteGeneratedImages" /* DELETE_GENERATED_IMAGES */:
        return null;
      case "useWorkFolderTool" /* USE_WORK_FOLDER_TOOL */:
        if (stringField(payload, "toolName") === "read") {
          return { outcome: "done", text: "My summer holiday was spent at the observatory, counting meteors until dawn." };
        }
        return { outcome: "done", text: "Written to preview work folder." };
      case "startDictation" /* START_DICTATION */: {
        const mode = previewDictationQueryMode();
        if (mode === "denied") {
          return { outcome: "permissionDenied" };
        }
        if (mode === "unavailable") {
          return { outcome: "unavailable", reason: "No microphone or audio input device is connected." };
        }
        return { outcome: "started" };
      }
      case "stopDictation" /* STOP_DICTATION */: {
        if (previewDictationQueryMode() === "empty") {
          return { outcome: "empty" };
        }
        return {
          outcome: "recorded",
          audioBase64: makePreviewDictationWavBase64(),
          mimeType: "audio/wav",
          durationMs: 500
        };
      }
      case "cancelDictation" /* CANCEL_DICTATION */:
        return null;
      case "openMicrophoneSettings" /* OPEN_MICROPHONE_SETTINGS */:
        return null;
      case "voiceSessionStart" /* VOICE_SESSION_START */:
        return startPreviewVoiceSession();
      case "voiceSessionStop" /* VOICE_SESSION_STOP */:
        stopPreviewVoiceSession();
        return null;
      case "voiceSessionSetMuted" /* VOICE_SESSION_SET_MUTED */:
        setPreviewVoiceMuted(booleanField(payload, "muted"));
        return null;
      case "voiceSessionSetAssistantSpeaking" /* VOICE_SESSION_SET_ASSISTANT_SPEAKING */:
        return null;
      case "voiceSessionCommitUtterance" /* VOICE_SESSION_COMMIT_UTTERANCE */:
        commitPreviewVoiceUtterance(makePreviewDictationWavBase64());
        return null;
      case "voiceSessionPlayAudio" /* VOICE_SESSION_PLAY_AUDIO */:
        return { scheduled: false };
      case "voiceSessionStopAudio" /* VOICE_SESSION_STOP_AUDIO */:
        return null;
      case "extractDocumentText" /* EXTRACT_DOCUMENT_TEXT */:
        return { outcome: "done", text: `Preview text extracted from ${stringField(payload, "fileName")}.` };
      default:
        throw new SessionBridgeError(`host does not know op "${op}"`);
    }
  }
  function booleanField(payload, key) {
    if (typeof payload !== "object" || payload === null) {
      return false;
    }
    return payload[key] === true;
  }

  // src/preview/previewShim.ts
  var SESSIONS_KEY = "thintalk.preview.sessions";
  var PREFERENCES_KEY = "thintalk.preview.preferences";
  var ASTRO_PROFILE_KEY = "thintalk.preview.astro-profile";
  function makeStorageAdapter(storage) {
    const readSessions = () => storage.getItem(SESSIONS_KEY) ? JSON.parse(storage.getItem(SESSIONS_KEY)) : {};
    const writeSessions = (sessions) => {
      if (Object.keys(sessions).length === 0) {
        storage.removeItem(SESSIONS_KEY);
      } else {
        storage.setItem(SESSIONS_KEY, JSON.stringify(sessions));
      }
    };
    return {
      listSessions: () => Object.values(readSessions()).map((record) => ({ ...record })).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)),
      loadSession: (id) => {
        const record = readSessions()[id];
        return record ? { ...record } : null;
      },
      saveSession: (record) => {
        const sessions = readSessions();
        sessions[record.id] = { ...record };
        writeSessions(sessions);
      },
      deleteSession: (id) => {
        const sessions = readSessions();
        delete sessions[id];
        writeSessions(sessions);
      },
      renameSession: (id, title) => {
        const sessions = readSessions();
        if (sessions[id]) {
          sessions[id] = { ...sessions[id], title };
          writeSessions(sessions);
        }
      },
      loadPreferences: () => {
        return storage.getItem(PREFERENCES_KEY) ? JSON.parse(storage.getItem(PREFERENCES_KEY)) : {};
      },
      savePreferences: (value) => {
        storage.setItem(PREFERENCES_KEY, JSON.stringify(value));
      },
      // Null before the first save, as the Swift store answers, so the preview
      // also opens on Astro's get-started journey.
      loadAstroProfile: () => {
        return storage.getItem(ASTRO_PROFILE_KEY) ? JSON.parse(storage.getItem(ASTRO_PROFILE_KEY)) : null;
      },
      saveAstroProfile: (value) => {
        storage.setItem(ASTRO_PROFILE_KEY, JSON.stringify(value));
      }
    };
  }
  function installPreviewShim(win, storage) {
    const adapter = makeStorageAdapter(storage);
    const postMessage = (payload) => {
      const envelope = payload;
      if (envelope.kind !== "sessionCall" || !envelope.callId || !envelope.op) {
        return;
      }
      try {
        const requestPayload = envelope.payload != null ? envelope.payload : null;
        if (envelope.op === "showConversationMenu" && typeof document !== "undefined" && document.body != null) {
          showPreviewConversationMenu(requestPayload, (choice) => {
            win.__thintalkBridge?.resolve?.(envelope.callId, { choice });
          });
          return;
        }
        const reply = handleSessionCall(envelope.op, requestPayload, adapter);
        win.__thintalkBridge?.resolve?.(envelope.callId, reply);
      } catch (error) {
        win.__thintalkBridge?.reject?.(envelope.callId, error instanceof Error ? error.message : String(error));
      }
    };
    win.webkit = win.webkit || {};
    win.webkit.messageHandlers = win.webkit.messageHandlers || {};
    win.webkit.messageHandlers.thintalk = { postMessage };
  }
  function showPreviewConversationMenu(payload, onPick) {
    document.getElementById("preview-conversation-menu")?.remove();
    const record = typeof payload === "object" && payload !== null ? payload : {};
    const conversationID = typeof record["conversationID"] === "string" ? record["conversationID"] : "";
    const isPinned = record["pinned"] === true;
    const isArchived = record["archived"] === true;
    const anchor = document.querySelector(`[data-more-for-session-id="${conversationID}"]`) ?? document.querySelector(`[data-session-id="${conversationID}"]`);
    const anchorRect = anchor?.getBoundingClientRect();
    const menu = document.createElement("div");
    menu.id = "preview-conversation-menu";
    menu.dataset.testid = "preview-conversation-menu";
    menu.setAttribute("role", "menu");
    menu.style.cssText = `position:fixed;z-index:9999;min-width:156px;padding:6px;border-radius:12px;border:1px solid var(--line-strong);background:var(--surface);box-shadow:0 10px 28px rgba(0,0,0,0.32);display:flex;flex-direction:column;gap:2px;left:${Math.round((anchorRect?.right ?? 180) + 6)}px;top:${Math.round(anchorRect?.top ?? 120)}px;`;
    let settled = false;
    const finish = (choice) => {
      if (settled) return;
      settled = true;
      document.removeEventListener("mousedown", onOutsideClick, true);
      document.removeEventListener("keydown", onEscape, true);
      menu.remove();
      onPick(choice);
    };
    const onOutsideClick = (event) => {
      if (event.target instanceof Node && !menu.contains(event.target)) finish("dismissed");
    };
    const onEscape = (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        finish("dismissed");
      }
    };
    const items = [
      ...!isArchived ? [{ label: isPinned ? "Unpin" : "Pin", choice: isPinned ? "unpin" : "pin" }] : [],
      { label: "Rename\u2026", choice: "rename" },
      { label: "Export\u2026", choice: "export" },
      { label: isArchived ? "Unarchive" : "Archive", choice: isArchived ? "unarchive" : "archive" },
      { label: "Delete\u2026", choice: "delete", danger: true }
    ];
    for (const entry of items) {
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("role", "menuitem");
      button.dataset.testid = `preview-menu-${entry.choice}`;
      button.textContent = entry.label;
      button.style.cssText = `border:0;background:transparent;text-align:left;padding:7px 10px;border-radius:7px;font:inherit;font-size:14px;cursor:pointer;color:${entry.danger ? "var(--danger,#e56b6f)" : "var(--ink)"};`;
      button.addEventListener("click", () => finish(entry.choice));
      menu.appendChild(button);
    }
    document.body.appendChild(menu);
    const menuRect = menu.getBoundingClientRect();
    const clampedTop = Math.max(8, Math.min(anchorRect?.top ?? 120, window.innerHeight - menuRect.height - 8));
    menu.style.top = `${Math.round(clampedTop)}px`;
    setTimeout(() => {
      document.addEventListener("mousedown", onOutsideClick, true);
      document.addEventListener("keydown", onEscape, true);
    }, 0);
  }

  // src/preview/previewShimEntry.ts
  installPreviewShim(window, window.localStorage);
})();
