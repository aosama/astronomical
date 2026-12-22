import assert from "node:assert/strict";
import { test } from "node:test";
import { ChatMessageState } from "../src/chat/ChatMessageState";
import { ChatRole } from "../src/chat/ChatRole";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";
import { TranscriptMessage } from "../src/transcript/TranscriptMessage";
import { TranscriptPersona } from "../src/transcript/TranscriptPersona";
import { TurnSegment } from "../src/transcript/TurnSegment";
import { AstroMessageChrome, AstroMood, astroMood } from "../src/astro/AstroMessageChrome";

function escapeHtml(text: string): string {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}

function toolStep(state: ToolStepState, toolName = "generate_image"): ToolStep {
  return new ToolStep({ toolCallID: "call-1", toolName, label: "Generate image", argumentsJSON: "{}", resultText: "", state, roundIndex: 0, generatedImageName: null, generatedImageModelName: null });
}

function answer(state: ChatMessageState, markdown: string, toolSteps: ToolStep[] = []): TranscriptMessage {
  return new TranscriptMessage({ id: "answer-1", role: ChatRole.ASSISTANT, markdown, reasoning: "", state, attachments: [], toolSteps });
}

const ASTRO_PERSONA = new TranscriptPersona({ isAstroShown: true, nickname: "Maya" });

test("should_pick_astros_mood_from_where_the_answer_stands", () => {
  assert.equal(astroMood(answer(ChatMessageState.STREAMING, "")), AstroMood.THINKING);
  assert.equal(astroMood(answer(ChatMessageState.STREAMING, "", [toolStep(ToolStepState.RUNNING)])), AstroMood.WORKING);
  assert.equal(astroMood(answer(ChatMessageState.STREAMING, "Here", [toolStep(ToolStepState.SUCCEEDED)])), AstroMood.TALKING);
  assert.equal(astroMood(answer(ChatMessageState.COMPLETE, "Done")), AstroMood.DONE);
  assert.equal(astroMood(answer(ChatMessageState.STOPPED, "Half")), AstroMood.STOPPED);
  assert.equal(astroMood(answer(ChatMessageState.FAILED, "")), AstroMood.STOPPED);

  // Round-2 reasoning after interim visible text and a completed tool call must show THINKING again.
  const secondThought = new TranscriptMessage({
    id: "answer-2",
    role: ChatRole.ASSISTANT,
    markdown: "Let me check that.",
    reasoning: "First thoughtSecond thought",
    state: ChatMessageState.STREAMING,
    attachments: [],
    toolSteps: [toolStep(ToolStepState.SUCCEEDED)],
    segments: [
      TurnSegment.reasoning("First thought"),
      TurnSegment.text("Let me check that."),
      TurnSegment.toolCall("call-1"),
      TurnSegment.reasoning("Second thought"),
    ],
  });
  assert.equal(astroMood(secondThought), AstroMood.THINKING);
});

test("should_name_astro_and_tag_the_answer_with_its_skill", () => {
  const metaHtml = new AstroMessageChrome(ASTRO_PERSONA, escapeHtml).assistantHeaderHtml(answer(ChatMessageState.COMPLETE, "Ta-da", [toolStep(ToolStepState.SUCCEEDED)]));
  assert.match(metaHtml, />Astro</);
  assert.match(metaHtml, /astro-skill-tag--pictures"[^>]*>Pictures</);
});

test("should_say_what_astro_is_doing_in_plain_words_and_keep_failed_plain", () => {
  const thinking = answer(ChatMessageState.STREAMING, "");
  const chrome = new AstroMessageChrome(ASTRO_PERSONA, escapeHtml);
  assert.match(chrome.assistantHeaderHtml(thinking), /<span class="message__state-words">thinking…<\/span><span class="message__loading-words">loading the model…<\/span><span class="message__compiling-words">compiling for Neural Engine…<\/span><span class="message__streaming-caret"><\/span>/);
  assert.match(chrome.assistantHeaderHtml(answer(ChatMessageState.FAILED, "")), />failed</);
  assert.doesNotMatch(chrome.assistantHeaderHtml(thinking), /astro-avatar|astro-galaxy|<svg|<img/, "no mark is drawn beside an answer");
});

test("should_show_the_persons_initial_and_escaped_nickname_or_you_without_one", () => {
  const namedHtml = new AstroMessageChrome(new TranscriptPersona({ isAstroShown: true, nickname: "<b>bo" }), escapeHtml).userRoleHtml();
  assert.match(namedHtml, /astro-you-badge">&lt;</);
  assert.match(namedHtml, /&lt;b&gt;bo/);
  assert.doesNotMatch(namedHtml, /<b>bo/);
  assert.equal(new AstroMessageChrome(new TranscriptPersona({ isAstroShown: true, nickname: "" }), escapeHtml).userRoleHtml(), `<span class="message__role">You</span>`);
});

test("should_show_the_image_model_beside_a_drawing_moment", () => {
  const drawn = toolStep(ToolStepState.SUCCEEDED);
  assert.match(new AstroMessageChrome(ASTRO_PERSONA, escapeHtml).toolStepSummaryHtml(drawn, " · FLUX"), /Image generated · FLUX/);
});

test("should_colour_a_skill_bearing_step_and_leave_the_clock_uncoloured", () => {
  const chrome = new AstroMessageChrome(ASTRO_PERSONA, escapeHtml);
  assert.equal(chrome.toolStepAttributes(toolStep(ToolStepState.SUCCEEDED)), ' data-skill="pictures"');
  assert.equal(chrome.toolStepAttributes(toolStep(ToolStepState.SUCCEEDED, "get_current_time")), "");
});

test("should_name_the_helper_in_its_own_conversation_and_leave_out_the_skill_tag", () => {
  const helperPersona = new TranscriptPersona({ isAstroShown: true, nickname: "Maya", helperName: "Ground Control" });
  const metaHtml = new AstroMessageChrome(helperPersona, escapeHtml).assistantHeaderHtml(answer(ChatMessageState.COMPLETE, "All is well."));
  assert.match(metaHtml, />Ground Control</);
  assert.doesNotMatch(metaHtml, />Astro<|astro-skill-tag/);
});
