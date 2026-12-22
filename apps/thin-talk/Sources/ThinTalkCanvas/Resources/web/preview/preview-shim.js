"use strict";
(() => {
  // src/bridge/SessionBridgeError.ts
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
  function booleanField(payload, key) {
    if (typeof payload !== "object" || payload === null) {
      return false;
    }
    return payload[key] === true;
  }
  function previewHostToolOutcome(payload) {
    const toolName = typeof payload === "object" && payload !== null ? payload["toolName"] : null;
    if (toolName === "search_conversations") {
      return { outcome: "approved" };
    }
    return { outcome: "unavailable", reason: "host tools are only available in the macOS app" };
  }
  function previewSaveExportOutcome(payload) {
    const suggestedName = typeof payload === "object" && payload !== null && typeof payload["suggestedName"] === "string" ? payload["suggestedName"].trim() : "";
    return { outcome: "saved", fileName: suggestedName.length > 0 ? suggestedName : "Exported.pdf" };
  }
  var PREVIEW_SESSION_CALL_HANDLERS = {
    ["list" /* LIST */]: (_payload, adapter) => adapter.listSessions(),
    ["load" /* LOAD */]: (payload, adapter) => adapter.loadSession(stringField(payload, "id")),
    ["save" /* SAVE */]: (payload, adapter) => {
      adapter.saveSession(normalizeSave(payload));
      return null;
    },
    ["delete" /* DELETE */]: (payload, adapter) => {
      adapter.deleteSession(stringField(payload, "id"));
      return null;
    },
    ["rename" /* RENAME */]: (payload, adapter) => {
      adapter.renameSession(stringField(payload, "id"), stringField(payload, "title"));
      return null;
    },
    ["loadPrefs" /* LOAD_PREFS */]: (_payload, adapter) => adapter.loadPreferences(),
    ["savePrefs" /* SAVE_PREFS */]: (payload, adapter) => {
      adapter.savePreferences(payload);
      return null;
    },
    ["loadAstroProfile" /* LOAD_ASTRO_PROFILE */]: (_payload, adapter) => adapter.loadAstroProfile(),
    ["saveAstroProfile" /* SAVE_ASTRO_PROFILE */]: (payload, adapter) => {
      adapter.saveAstroProfile(payload);
      return null;
    },
    ["storeGeneratedImage" /* STORE_GENERATED_IMAGE */]: (payload) => {
      const base64Image = stringField(payload, "base64");
      const imageName = `${crypto.randomUUID()}.png`;
      previewStoredImages.set(imageName, { base64: base64Image, mimeType: "image/png" });
      return { imageName };
    },
    ["loadGeneratedImage" /* LOAD_GENERATED_IMAGE */]: (payload) => {
      const imageName = stringField(payload, "imageName");
      return previewStoredImages.get(imageName) ?? null;
    },
    ["deleteGeneratedImages" /* DELETE_GENERATED_IMAGES */]: () => null,
    ["useHostTool" /* USE_HOST_TOOL */]: (payload) => previewHostToolOutcome(payload),
    ["cancelHostToolCall" /* CANCEL_HOST_TOOL_CALL */]: () => null,
    ["connectCodingTool" /* CONNECT_CODING_TOOL */]: () => ({
      outcome: "unavailable",
      reason: "coding tool connections are only available in the macOS app"
    }),
    ["useWorkFolderTool" /* USE_WORK_FOLDER_TOOL */]: (payload) => {
      if (stringField(payload, "toolName") === "read") {
        return { outcome: "done", text: "My summer holiday was spent at the observatory, counting meteors until dawn." };
      }
      return { outcome: "done", text: "Written to preview work folder." };
    },
    ["workFolderState" /* WORK_FOLDER_STATE */]: () => ({ outcome: "unavailable" }),
    ["showWorkFolderMenu" /* SHOW_WORK_FOLDER_MENU */]: () => ({ outcome: "unavailable" }),
    ["chooseFileToHandOver" /* CHOOSE_FILE_TO_HAND_OVER */]: () => ({
      // The browser preview has no open panel; it hands over a sample file so
      // the eye and paper buttons can be seen filling the message field.
      outcome: "chosen",
      path: "~/Documents/essay.docx"
    }),
    ["showConversationMenu" /* SHOW_CONVERSATION_MENU */]: () => ({
      // The browser preview has no native menu; the row is left as it was.
      choice: "dismissed"
    }),
    ["saveExport" /* SAVE_EXPORT */]: (payload) => previewSaveExportOutcome(payload),
    ["printExport" /* PRINT_EXPORT */]: () => ({ outcome: "cancelled" }),
    ["renderExportPreview" /* RENDER_EXPORT_PREVIEW */]: () => null,
    ["captureCanvasRect" /* CAPTURE_CANVAS_RECT */]: () => null,
    ["useBrowserTool" /* USE_BROWSER_TOOL */]: () => ({
      outcome: "unavailable",
      reason: "the side browser is only available in the macOS app"
    }),
    ["setBrowserPaneOpen" /* SET_BROWSER_PANE_OPEN */]: () => null,
    ["renderArtifact" /* RENDER_ARTIFACT */]: () => ({ url: "" }),
    ["getYouTubeTranscript" /* GET_YOUTUBE_TRANSCRIPT */]: () => ({
      outcome: "unavailable",
      reason: "YouTube transcripts are only available in the macOS app"
    }),
    ["startDictation" /* START_DICTATION */]: () => {
      const mode = previewDictationQueryMode();
      if (mode === "denied") {
        return { outcome: "permissionDenied" };
      }
      if (mode === "unavailable") {
        return { outcome: "unavailable", reason: "No microphone or audio input device is connected." };
      }
      return { outcome: "started" };
    },
    ["stopDictation" /* STOP_DICTATION */]: () => {
      if (previewDictationQueryMode() === "empty") {
        return { outcome: "empty" };
      }
      return {
        outcome: "recorded",
        audioBase64: makePreviewDictationWavBase64(),
        mimeType: "audio/wav",
        durationMs: 500
      };
    },
    ["cancelDictation" /* CANCEL_DICTATION */]: () => null,
    ["openMicrophoneSettings" /* OPEN_MICROPHONE_SETTINGS */]: () => null,
    ["voiceSessionStart" /* VOICE_SESSION_START */]: () => startPreviewVoiceSession(),
    ["voiceSessionStop" /* VOICE_SESSION_STOP */]: () => {
      stopPreviewVoiceSession();
      return null;
    },
    ["voiceSessionSetMuted" /* VOICE_SESSION_SET_MUTED */]: (payload) => {
      setPreviewVoiceMuted(booleanField(payload, "muted"));
      return null;
    },
    ["voiceSessionSetAssistantSpeaking" /* VOICE_SESSION_SET_ASSISTANT_SPEAKING */]: () => null,
    ["voiceSessionCommitUtterance" /* VOICE_SESSION_COMMIT_UTTERANCE */]: () => {
      commitPreviewVoiceUtterance(makePreviewDictationWavBase64());
      return null;
    },
    ["voiceSessionPlayAudio" /* VOICE_SESSION_PLAY_AUDIO */]: () => ({ scheduled: false }),
    ["voiceSessionStopAudio" /* VOICE_SESSION_STOP_AUDIO */]: () => null,
    ["extractDocumentText" /* EXTRACT_DOCUMENT_TEXT */]: (payload) => ({
      // The browser preview has no macOS document readers; it answers with a
      // short sample so the chip and the inline prompt can be inspected.
      outcome: "done",
      text: `Preview text extracted from ${stringField(payload, "fileName")}.`
    })
  };
  function handleSessionCall(op, payload, adapter) {
    if (!Object.prototype.hasOwnProperty.call(PREVIEW_SESSION_CALL_HANDLERS, op)) {
      throw new SessionBridgeError(`host does not know op "${op}"`);
    }
    const operationHandler = PREVIEW_SESSION_CALL_HANDLERS[op];
    return operationHandler(payload, adapter);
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
