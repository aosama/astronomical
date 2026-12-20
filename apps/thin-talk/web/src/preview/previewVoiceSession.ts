/**
 * Synthetic Voice Mode host simulator used only by the browser preview shim.
 * Drives live level animations and `?voice=denied|unavailable` states without
 * requiring macOS `AVAudioEngine` hardware.
 */

let previewVoiceTimer: ReturnType<typeof setInterval> | null = null;
let previewVoiceActive = false;
let previewVoiceMuted = false;
let previewVoiceTick = 0;

function previewVoiceQueryMode(): string | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    return new URLSearchParams(window.location.search).get("voice");
  } catch {
    return null;
  }
}

function emitPreviewVoiceEvent(event: unknown): void {
  if (typeof window !== "undefined") {
    window.__thintalkVoiceEvents?.(event);
  }
}

export function startPreviewVoiceSession(): Record<string, unknown> {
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
    window.__thintalkPreviewEmitVoiceEvent = (event: unknown) => emitPreviewVoiceEvent(event);
    previewVoiceTimer = setInterval(() => {
      previewVoiceTick += 1;
      const syntheticLevel = previewVoiceMuted
        ? 0
        : 0.22 + 0.34 * Math.abs(Math.sin(previewVoiceTick * 0.45));
      emitPreviewVoiceEvent({ type: "level", level: Number(syntheticLevel.toFixed(3)) });
    }, 90);
  }
  return { outcome: "started" };
}

export function stopPreviewVoiceSession(): void {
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

export function setPreviewVoiceMuted(muted: boolean): void {
  previewVoiceMuted = muted;
  if (previewVoiceActive && muted) {
    emitPreviewVoiceEvent({ type: "level", level: 0 });
  }
}

export function commitPreviewVoiceUtterance(wavBase64: string): void {
  if (!previewVoiceActive || previewVoiceMuted) {
    return;
  }
  emitPreviewVoiceEvent({
    type: "utterance",
    audioBase64: wavBase64,
    mimeType: "audio/wav",
    durationMilliseconds: 900,
  });
}
