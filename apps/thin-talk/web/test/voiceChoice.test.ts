import assert from "node:assert/strict";
import { test } from "node:test";
import { NATURAL_SPEECH_SPEED, SPEECH_SPEEDS, VoiceChoice } from "../src/speech/VoiceChoice";

test("should_keep_a_supported_speed_and_default_to_natural_pace", () => {
  assert.deepEqual(SPEECH_SPEEDS, [0.75, 1, 1.25, 1.5]);
  const defaultChoice = new VoiceChoice({ voiceModelID: "Kokoro-82M-bf16", voiceName: "af_heart" });
  assert.equal(defaultChoice.speed, NATURAL_SPEECH_SPEED);
  const fasterChoice = defaultChoice.withSpeed(1.5);
  assert.equal(fasterChoice.voiceModelID, "Kokoro-82M-bf16");
  assert.equal(fasterChoice.voiceName, "af_heart");
  assert.equal(fasterChoice.speed, 1.5);
  assert.equal(defaultChoice.speed, NATURAL_SPEECH_SPEED, "withSpeed leaves the original untouched");
});

test("should_fall_back_to_natural_pace_for_an_unsupported_speed", () => {
  const oddSpeed = new VoiceChoice({ voiceModelID: "Kokoro-82M-bf16", voiceName: "af_heart", speed: 1.37 });
  assert.equal(oddSpeed.speed, NATURAL_SPEECH_SPEED);
  const changedToOdd = oddSpeed.withSpeed(3);
  assert.equal(changedToOdd.speed, NATURAL_SPEECH_SPEED);
});

test("should_round_trip_a_valid_choice_through_plain_values", () => {
  const original = new VoiceChoice({ voiceModelID: "Kokoro-82M-bf16", voiceName: "bf_emma", speed: 1.25 });
  const restored = VoiceChoice.fromPlain(original.toPlain());
  assert.deepEqual(restored?.toPlain(), original.toPlain());
});

test("should_reject_malformed_or_incomplete_plain_values", () => {
  assert.equal(VoiceChoice.fromPlain(null), null);
  assert.equal(VoiceChoice.fromPlain("af_heart"), null);
  assert.equal(VoiceChoice.fromPlain({}), null);
  assert.equal(VoiceChoice.fromPlain({ voiceModelID: "", voiceName: "af_heart" }), null);
  assert.equal(VoiceChoice.fromPlain({ voiceModelID: "Kokoro-82M-bf16", voiceName: "" }), null);
  assert.equal(VoiceChoice.fromPlain({ voiceModelID: 12, voiceName: "af_heart" }), null);
  assert.equal(VoiceChoice.fromPlain({ voiceModelID: "Kokoro-82M-bf16", voiceName: 99 }), null);
});

test("should_recover_natural_pace_when_saved_speed_is_missing_or_not_a_number", () => {
  const missingSpeed = VoiceChoice.fromPlain({ voiceModelID: "Kokoro-82M-bf16", voiceName: "af_heart" });
  assert.equal(missingSpeed?.speed, NATURAL_SPEECH_SPEED);
  const stringSpeed = VoiceChoice.fromPlain({ voiceModelID: "Kokoro-82M-bf16", voiceName: "af_heart", speed: "fast" });
  assert.equal(stringSpeed?.speed, NATURAL_SPEECH_SPEED);
});
