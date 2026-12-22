import type { AstroLibrary } from "../astro/AstroLibrary";
import type { ChatController } from "../chat/ChatController";
import type { SessionBridge } from "../bridge/SessionBridge";
import type { ComposerDictationControl } from "../speech/ComposerDictationControl";
import { SpeakPhase } from "../speech/SpeakPhase";
import type { SpeechClient } from "../speech/SpeechClient";
import type { SpeechController } from "../speech/SpeechController";
import type { TranscriptionClient } from "../speech/TranscriptionClient";
import { VoiceConversationController } from "../speech/VoiceConversationController";

export interface VoiceModeWiring {
  readonly composerElement: HTMLElement;
  readonly composerField: HTMLElement;
  readonly bridge: SessionBridge;
  readonly astroLibrary: AstroLibrary;
  readonly controller: ChatController;
  readonly speech: SpeechController;
  readonly speechClient: SpeechClient;
  readonly transcriptionClient: TranscriptionClient;
  readonly dictation: ComposerDictationControl;
  readonly openModelsPage: () => void;
}

/** Instantiates and wires the live Voice Mode controller alongside Dictation
 * and manual Speak playback so they stay mutually exclusive. */
export function wireVoiceMode(wiring: VoiceModeWiring): VoiceConversationController {
  const voiceMode = new VoiceConversationController({
    composerElement: wiring.composerElement,
    composerField: wiring.composerField,
    speechClient: wiring.speechClient,
    getVoiceChoice: () => wiring.controller.voiceChoice,
    hasInstalledTranscriptionModel: () =>
      wiring.transcriptionClient.hasInstalledTranscriptionModel(),
    hasInstalledVoiceModel: async () =>
      (await wiring.speechClient.fetchVoiceModelDetails()).length > 0,
    transcribeWavBase64: (audioBase64, signal) =>
      wiring.transcriptionClient.transcribeWavBase64(audioBase64, signal),
    voiceSessionStart: () => wiring.bridge.voiceSessionStart(),
    voiceSessionStop: () => wiring.bridge.voiceSessionStop(),
    voiceSessionSetMuted: (muted) => wiring.bridge.voiceSessionSetMuted(muted),
    voiceSessionSetAssistantSpeaking: (speaking) =>
      wiring.bridge.voiceSessionSetAssistantSpeaking(speaking),
    voiceSessionCommitUtterance: () => wiring.bridge.voiceSessionCommitUtterance(),
    voiceSessionPlayAudio: (audioBase64, generation) =>
      wiring.bridge.voiceSessionPlayAudio(audioBase64, generation),
    voiceSessionStopAudio: (generation) => wiring.bridge.voiceSessionStopAudio(generation),
    subscribeVoiceEvents: (listener) => wiring.bridge.subscribeVoiceEvents(listener),
    sendVoiceTurn: (spokenText, callbacks) =>
      wiring.controller.sendVoiceTurn(spokenText, callbacks),
    stopChatStream: () => wiring.controller.stop(),
    openMicrophoneSettings: () => {
      void wiring.bridge.openMicrophoneSettings().catch(() => undefined);
    },
    followDownload: (huggingfaceID, onProgress) =>
      wiring.astroLibrary.followDownload(huggingfaceID, onProgress),
    openModelsPage: wiring.openModelsPage,
    onBeforeStart: async () => {
      wiring.speech.stop();
      await wiring.dictation.cancelRecording(false);
    },
  });

  // Manual Speak, selection reading, document reading, and Settings voice preview
  // all flow through `SpeechController`; stop Voice Mode so the mic never loops them.
  wiring.speech.subscribe((speechState) => {
    if (
      voiceMode.isActive &&
      (speechState.phase === SpeakPhase.PREPARING || speechState.phase === SpeakPhase.PLAYING)
    ) {
      void voiceMode.stop();
    }
  });

  return voiceMode;
}
