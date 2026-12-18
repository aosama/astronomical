import assert from "node:assert/strict";
import { test } from "node:test";
import { SettingsVoice } from "../src/astro/SettingsVoice";
import type { VoiceSettingsHost } from "../src/astro/SettingsVoice";
import { SpeakPhase } from "../src/speech/SpeakPhase";
import type { SpeechState } from "../src/speech/SpeechState";
import { VOICE_PREVIEW_MESSAGE_ID } from "../src/speech/SpeechController";
import { VoiceChoice } from "../src/speech/VoiceChoice";
import type { VoiceModelDetails } from "../src/speech/VoiceModelDetails";

const KOKORO_MODEL: VoiceModelDetails = {
  id: "Kokoro-82M-bf16",
  voices: ["af_heart", "am_michael"],
  defaultVoice: "af_heart",
  supportsSpeed: true,
};

const FIXED_PACE_MODEL: VoiceModelDetails = {
  id: "phonon-31m-en",
  voices: ["default"],
  defaultVoice: "default",
  supportsSpeed: false,
};

const UNLISTED_VOICES_MODEL: VoiceModelDetails = {
  id: "auto-voice-model",
  voices: [],
  defaultVoice: "",
  supportsSpeed: false,
};

function makeHarness(
  listVoiceModels: () => Promise<VoiceModelDetails[]>,
  initialChoice: VoiceChoice | null = null,
) {
  let savedChoice: VoiceChoice | null = initialChoice;
  const previewed: VoiceChoice[] = [];
  let previewStops = 0;
  let modelsPageOpened = 0;
  let stateListener: (state: SpeechState) => void = () => undefined;
  const host: VoiceSettingsHost = {
    listVoiceModels,
    currentVoiceChoice: () => savedChoice,
    chooseVoice: (voiceChoice) => { savedChoice = voiceChoice; },
    previewVoice: (voiceChoice) => { previewed.push(voiceChoice); },
    stopPreview: () => { previewStops += 1; },
    onSpeechStateChange: (listener) => { stateListener = listener; },
    openModelsPage: () => { modelsPageOpened += 1; },
  };
  const section = new SettingsVoice(document, host);
  document.body.replaceChildren(section.element);
  return {
    section,
    savedChoice: () => savedChoice,
    previewed,
    previewStops: () => previewStops,
    modelsPageOpened: () => modelsPageOpened,
    emitSpeechState: (state: SpeechState) => stateListener(state),
  };
}

test("should_hide_model_picker_for_one_voice_model_and_show_voice_speed_and_preview", async () => {
  const { section, savedChoice, previewed } = makeHarness(async () => [KOKORO_MODEL]);
  await section.refresh();
  assert.equal(section.element.querySelector("#settings-voice-model"), null);
  const voicePicker = section.element.querySelector("#settings-voice-name") as HTMLSelectElement;
  assert.equal(voicePicker.options.length, 2);
  assert.equal(voicePicker.options[0]?.textContent, "Heart · American English · female");
  assert.equal(voicePicker.value, "af_heart");

  voicePicker.value = "am_michael";
  voicePicker.dispatchEvent(new Event("change"));
  assert.deepEqual(savedChoice()?.toPlain(), { voiceModelID: "Kokoro-82M-bf16", voiceName: "am_michael", speed: 1 });

  const fasterButton = section.element.querySelector("#settings-voice-speed-1\\.25") as HTMLButtonElement;
  assert.equal(fasterButton.disabled, false);
  fasterButton.click();
  assert.equal(savedChoice()?.speed, 1.25);
  assert.equal(section.element.querySelector("#settings-voice-speed-1\\.25")?.getAttribute("aria-checked"), "true");

  const previewButton = section.element.querySelector("#settings-voice-preview") as HTMLButtonElement;
  previewButton.click();
  assert.deepEqual(previewed.at(-1)?.toPlain(), { voiceModelID: "Kokoro-82M-bf16", voiceName: "am_michael", speed: 1.25 });
});

test("should_show_model_picker_for_multiple_models_and_disable_speed_with_reason_for_fixed_pace", async () => {
  const initialChoice = new VoiceChoice({ voiceModelID: "Kokoro-82M-bf16", voiceName: "af_heart", speed: 1.5 });
  const { section, savedChoice } = makeHarness(async () => [FIXED_PACE_MODEL, KOKORO_MODEL], initialChoice);
  await section.refresh();
  const modelPicker = section.element.querySelector("#settings-voice-model") as HTMLSelectElement;
  assert.equal(modelPicker.options.length, 2);
  assert.equal(modelPicker.value, "Kokoro-82M-bf16");

  modelPicker.value = "phonon-31m-en";
  modelPicker.dispatchEvent(new Event("change"));
  assert.deepEqual(savedChoice()?.toPlain(), { voiceModelID: "phonon-31m-en", voiceName: "default", speed: 1 });
  const speedButtons = [...section.element.querySelectorAll<HTMLButtonElement>(".settings__speed-option")];
  assert.equal(speedButtons.length, 4);
  assert.ok(speedButtons.every((button) => button.disabled));
  assert.equal(section.element.querySelector("#settings-voice-speed-1")?.getAttribute("aria-checked"), "true");
  assert.match(section.element.textContent ?? "", /natural pace/);
});

test("should_offer_get_a_voice_when_no_voice_model_is_installed", async () => {
  const { section, modelsPageOpened } = makeHarness(async () => []);
  await section.refresh();
  const getVoiceButton = section.element.querySelector("#settings-voice-get") as HTMLButtonElement;
  assert.ok(getVoiceButton);
  getVoiceButton.click();
  assert.equal(modelsPageOpened(), 1);
});

test("should_show_check_again_when_the_engine_cannot_be_reached", async () => {
  let attempts = 0;
  const { section } = makeHarness(async () => {
    attempts += 1;
    if (attempts === 1) {
      throw new Error("connection refused");
    }
    return [UNLISTED_VOICES_MODEL];
  });
  await section.refresh();
  const retryButton = section.element.querySelector("#settings-voice-check-again") as HTMLButtonElement;
  assert.ok(retryButton);
  retryButton.click();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(attempts, 2);
  assert.equal(section.element.querySelector("#settings-voice-name"), null);
  assert.match(section.element.textContent ?? "", /Chosen by the voice model/);
});

test("should_update_preview_button_only_for_preview_state_and_keep_focus_on_change", async () => {
  const { section, emitSpeechState } = makeHarness(async () => [KOKORO_MODEL]);
  await section.refresh();
  const previewButton = section.element.querySelector("#settings-voice-preview") as HTMLButtonElement;
  emitSpeechState({ messageID: "reply-1", phase: SpeakPhase.PLAYING });
  assert.equal(previewButton.textContent, "Preview");
  emitSpeechState({ messageID: VOICE_PREVIEW_MESSAGE_ID, phase: SpeakPhase.PREPARING });
  assert.equal(previewButton.textContent, "Preparing…");
  emitSpeechState({ messageID: VOICE_PREVIEW_MESSAGE_ID, phase: SpeakPhase.PLAYING });
  assert.equal(previewButton.textContent, "Stop");
  emitSpeechState({ messageID: VOICE_PREVIEW_MESSAGE_ID, phase: SpeakPhase.RESTING });
  assert.equal(previewButton.textContent, "Preview");

  const speedButton = section.element.querySelector("#settings-voice-speed-1\\.5") as HTMLButtonElement;
  speedButton.focus();
  speedButton.click();
  assert.equal(document.activeElement?.id, "settings-voice-speed-1.5");
});

test("should_fall_back_to_default_voice_when_saved_voice_is_removed_and_stop_active_preview_on_change", async () => {
  const staleChoice = new VoiceChoice({ voiceModelID: "Kokoro-82M-bf16", voiceName: "removed_voice", speed: 1 });
  const { section, previewStops, emitSpeechState } = makeHarness(async () => [KOKORO_MODEL], staleChoice);
  await section.refresh();
  const voicePicker = section.element.querySelector("#settings-voice-name") as HTMLSelectElement;
  assert.equal(voicePicker.value, "af_heart", "removed saved voice falls back to the model default");

  emitSpeechState({ messageID: VOICE_PREVIEW_MESSAGE_ID, phase: SpeakPhase.PLAYING });
  voicePicker.value = "am_michael";
  voicePicker.dispatchEvent(new Event("change"));
  assert.equal(previewStops(), 1, "changing voice stops an active preview");
});
