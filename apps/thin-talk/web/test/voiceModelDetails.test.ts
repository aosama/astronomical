import assert from "node:assert/strict";
import { test } from "node:test";
import { voiceModelDetailsFrom } from "../src/speech/VoiceModelDetails";

test("should_extract_only_models_that_serve_speech_with_their_voices_and_speed_support", () => {
  const parsed = voiceModelDetailsFrom({
    data: [
      { id: "preview-chat-model", supported_endpoints: ["/v1/chat/completions"] },
      {
        id: "Kokoro-82M-bf16",
        supported_endpoints: ["/v1/audio/speech"],
        voices: ["af_heart", "am_michael"],
        default_voice: "am_michael",
        supports_speed: true,
      },
      {
        id: "phonon-31m-en",
        supported_endpoints: ["/v1/audio/speech"],
        voices: ["en_default"],
        default_voice: "en_default",
        supports_speed: false,
      },
    ],
  });
  assert.deepEqual(parsed, [
    { id: "Kokoro-82M-bf16", voices: ["af_heart", "am_michael"], defaultVoice: "am_michael", supportsSpeed: true },
    { id: "phonon-31m-en", voices: ["en_default"], defaultVoice: "en_default", supportsSpeed: false },
  ]);
});

test("should_fall_back_to_first_voice_or_empty_string_when_default_voice_is_missing_or_unlisted", () => {
  const parsed = voiceModelDetailsFrom({
    data: [
      {
        id: "kokoro-missing-default",
        supported_endpoints: ["/v1/audio/speech"],
        voices: ["af_heart", "bf_emma"],
        default_voice: "nonexistent",
      },
      {
        id: "silent-list-model",
        supported_endpoints: ["/v1/audio/speech"],
        voices: ["", 42],
      },
    ],
  });
  assert.deepEqual(parsed, [
    { id: "kokoro-missing-default", voices: ["af_heart", "bf_emma"], defaultVoice: "af_heart", supportsSpeed: false },
    { id: "silent-list-model", voices: [], defaultVoice: "", supportsSpeed: false },
  ]);
});

test("should_return_no_models_for_malformed_or_non_speech_model_lists", () => {
  assert.deepEqual(voiceModelDetailsFrom(null), []);
  assert.deepEqual(voiceModelDetailsFrom({}), []);
  assert.deepEqual(voiceModelDetailsFrom({ data: "not-an-array" }), []);
  assert.deepEqual(voiceModelDetailsFrom({
    data: [
      null,
      { id: 123, supported_endpoints: ["/v1/audio/speech"] },
      { id: "no-endpoints" },
      { id: "image-model", supported_endpoints: ["/v1/images/generations"] },
    ],
  }), []);
});
