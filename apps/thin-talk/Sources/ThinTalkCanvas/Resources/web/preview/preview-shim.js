"use strict";
(() => {
  // src/SessionBridgeError.ts
  var SessionBridgeError = class extends Error {
    constructor(message, options) {
      super(message, options);
      this.name = "SessionBridgeError";
    }
  };

  // src/preview/handleSessionCall.ts
  var previewStoredImages = /* @__PURE__ */ new Map();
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
      ...typeof record["reasoningEffort"] === "string" ? { reasoningEffort: record["reasoningEffort"] } : {}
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
        return { outcome: "ok", text: "Written to preview work folder." };
      default:
        throw new SessionBridgeError(`host does not know op "${op}"`);
    }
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

  // src/preview/previewShimEntry.ts
  installPreviewShim(window, window.localStorage);
})();
