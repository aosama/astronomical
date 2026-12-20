import type { AstroLibrary } from "./astro/AstroLibrary";
import type { ChatController } from "./ChatController";
import { ChatMessageState } from "./ChatMessageState";
import { ChatRole } from "./ChatRole";
import { installConversationShortcuts } from "./ConversationShortcuts";
import type { SessionBridge } from "./SessionBridge";
import { ComposerDictationControl } from "./speech/ComposerDictationControl";
import { hasSpeakableText } from "./speech/SpeakableText";
import type { SpeechController } from "./speech/SpeechController";
import { TranscriptionClient } from "./speech/TranscriptionClient";
import type { TranscriptFindBar } from "./TranscriptFindBar";
import type { TranscriptView } from "./TranscriptView";

export interface ShortcutsAndDictationWiring {
  readonly appRoot: HTMLElement;
  readonly composerElement: HTMLElement;
  readonly composerField: HTMLTextAreaElement;
  readonly daemonBaseURL: string;
  readonly bridge: SessionBridge;
  readonly astroLibrary: AstroLibrary;
  readonly controller: ChatController;
  readonly transcript: TranscriptView;
  readonly transcriptFindBar: TranscriptFindBar;
  readonly speech: SpeechController;
  readonly openModelsPage: () => void;
  readonly isStreaming: () => boolean;
}

export interface WiredShortcutsAndDictation {
  readonly dictation: ComposerDictationControl;
  readonly speakLatestAnswer: () => void;
  readonly editLastUserMessage: () => void;
  readonly dispose: () => void;
}

/** Wires the composer microphone dictation control and global conversation shortcuts. */
export function wireShortcutsAndDictation(
  wiring: ShortcutsAndDictationWiring,
): WiredShortcutsAndDictation {
  const transcriptionClient = new TranscriptionClient(wiring.daemonBaseURL);
  const dictation = new ComposerDictationControl({
    composerElement: wiring.composerElement,
    field: wiring.composerField,
    startDictation: () => wiring.bridge.startDictation(),
    stopDictation: () => wiring.bridge.stopDictation(),
    cancelDictation: () => wiring.bridge.cancelDictation(),
    openMicrophoneSettings: () => {
      void wiring.bridge.openMicrophoneSettings().catch(() => undefined);
    },
    transcribeWavBase64: (audioBase64) => transcriptionClient.transcribeWavBase64(audioBase64),
    followDownload: (huggingfaceID, onProgress) =>
      wiring.astroLibrary.followDownload(huggingfaceID, onProgress),
    openModelsPage: wiring.openModelsPage,
    onBeforeRecord: () => wiring.speech.stop(),
  });

  wiring.controller.subscribe((publishedState) => {
    dictation.syncAcceptsInput(publishedState.composer.acceptsInput);
  });

  const speakLatestAnswer = (): void => {
    if (wiring.isStreaming()) {
      return;
    }
    const messages = wiring.transcript.latestMessages();
    for (let messageIndex = messages.length - 1; messageIndex >= 0; messageIndex -= 1) {
      const candidate = messages[messageIndex];
      if (candidate !== undefined && candidate.role === ChatRole.ASSISTANT) {
        const isFinished =
          candidate.state === ChatMessageState.COMPLETE ||
          candidate.state === ChatMessageState.STOPPED;
        if (isFinished && hasSpeakableText(candidate.markdown)) {
          wiring.speech.press(candidate.id, candidate.markdown);
        }
        return;
      }
    }
  };

  const editLastUserMessage = (): void => {
    if (!wiring.isStreaming()) {
      wiring.transcript.beginEditingLastUserMessage();
    }
  };

  const disposeConversationShortcuts = installConversationShortcuts(document, {
    appRoot: wiring.appRoot,
    isStreaming: wiring.isStreaming,
    hasOpenOverlayOrPopover: () =>
      dictation.isRecordingOrStarting ||
      wiring.transcriptFindBar.openState ||
      document.querySelector(
        "#composer-model-menu:not([hidden]), #composer-tuning-panel:not([hidden]), #composer-reasoning-menu:not([hidden]), #context-usage-popover:not([hidden]), .sidebar-corner__menu:not([hidden]), #selection-speak-menu:not([hidden]), #pick-bar:not([hidden]), [data-testid='message-editor']",
      ) !== null,
    stopGenerating: () => void wiring.controller.stop(),
    speakLastAnswer: speakLatestAnswer,
    editLastMessage: editLastUserMessage,
  });

  return {
    dictation,
    speakLatestAnswer,
    editLastUserMessage,
    dispose: () => {
      disposeConversationShortcuts();
      dictation.dispose();
    },
  };
}
