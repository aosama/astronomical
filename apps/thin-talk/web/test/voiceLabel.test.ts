import assert from "node:assert/strict";
import { test } from "node:test";
import { voiceLabel } from "../src/speech/VoiceLabel";

test("should_format_kokoro_voice_names_with_name_language_and_gender", () => {
  assert.equal(voiceLabel("af_heart"), "Heart · American English · female");
  assert.equal(voiceLabel("am_michael"), "Michael · American English · male");
  assert.equal(voiceLabel("bf_emma"), "Emma · British English · female");
  assert.equal(voiceLabel("jf_alpha"), "Alpha · Japanese · female");
  assert.equal(voiceLabel("pm_alex"), "Alex · Brazilian Portuguese · male");
});

test("should_leave_unrecognised_voice_names_verbatim_instead_of_guessing", () => {
  assert.equal(voiceLabel("narrator-warm"), "narrator-warm");
  assert.equal(voiceLabel("xf_unknown"), "xf_unknown");
  assert.equal(voiceLabel("af_"), "af_");
  assert.equal(voiceLabel("af_heart_v2"), "af_heart_v2");
  assert.equal(voiceLabel(""), "");
});
