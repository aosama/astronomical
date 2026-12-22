import assert from "node:assert/strict";
import { test } from "node:test";
import { ChatModel } from "../src/models/ChatModel";
import {
  assembleSystemInstructions,
  DEFAULT_CONVERSATION_TUNING,
  hasCustomConversationTuning,
  reasoningEffortLabel,
  resolveReasoningEffort,
  sanitizeCustomInstructions,
  sanitizeTemperature,
  tuningFromPlain,
} from "../src/chat/ConversationTuning";
import { ModelCatalogEntry } from "../src/models/ModelCatalogEntry";
import { SessionDocument } from "../src/chat/SessionDocument";
import { SessionPreferences } from "../src/chat/SessionPreferences";
import { waitFor } from "./support/dom";
import { bootJourney, waitUntilReady } from "./support/journey";

test("should_parse_reasoning_efforts_and_resolve_effort_labels_and_defaults", () => {
  // Negative: model without reasoning_efforts yields empty list and null effective effort.
  const plainEntry = ModelCatalogEntry.fromPlain({
    id: "plain-model",
    supported_endpoints: ["/v1/chat/completions"],
  });
  assert.deepEqual(plainEntry?.reasoningEfforts, []);
  assert.equal(plainEntry?.defaultReasoningEffort, null);
  const plainModel = new ChatModel({ id: "plain-model", supportsVision: false, supportsToolCalls: true });
  assert.equal(resolveReasoningEffort(plainModel, "high"), null);

  // Edge: advertised default "off" is preserved verbatim rather than treated as missing.
  const offDefaultEntry = ModelCatalogEntry.fromPlain({
    id: "thinking-model",
    supported_endpoints: ["/v1/chat/completions"],
    reasoning_efforts: ["off", "low", "high", "xhigh"],
    default_reasoning_effort: "off",
  });
  assert.deepEqual(offDefaultEntry?.reasoningEfforts, ["off", "low", "high", "xhigh"]);
  assert.equal(offDefaultEntry?.defaultReasoningEffort, "off");

  const thinkingModel = new ChatModel({
    id: "thinking-model",
    supportsVision: false,
    supportsToolCalls: true,
    reasoningEfforts: ["off", "low", "high", "xhigh"],
    defaultReasoningEffort: "off",
  });
  assert.equal(resolveReasoningEffort(thinkingModel, null), "off");
  assert.equal(resolveReasoningEffort(thinkingModel, "unknown"), "off");
  assert.equal(resolveReasoningEffort(thinkingModel, "xhigh"), "xhigh");
  assert.equal(reasoningEffortLabel("xhigh"), "Extra high");
  assert.equal(reasoningEffortLabel("off"), "Off");
});

test("should_assemble_system_instructions_with_conversation_precedence_and_sanitize_tuning", () => {
  // Negative: empty global and conversation instructions leave the base prompt untouched.
  assert.equal(assembleSystemInstructions("Base prompt", "   ", ""), "Base prompt");

  // Positive: global only, conversation only, and both with conversation precedence.
  const globalOnly = assembleSystemInstructions("Base prompt", "Be brief.", "");
  assert.match(globalOnly, /User's global instructions:\nBe brief\./);
  assert.doesNotMatch(globalOnly, /Instructions for this conversation/);

  const both = assembleSystemInstructions("Base prompt", "Use Python.", "Use Rust for this chat.");
  assert.match(both, /User's global instructions:\nUse Python\./);
  assert.match(both, /Instructions for this conversation \(these take precedence over the global instructions above\):\nUse Rust for this chat\./);

  // Edge: temperature clamping, non-finite rejection, and round-trip persistence.
  assert.equal(sanitizeTemperature(-0.5), 0);
  assert.equal(sanitizeTemperature(2.9), 2);
  assert.equal(sanitizeTemperature(Number.NaN), null);
  assert.equal(sanitizeCustomInstructions("  hello  "), "hello");
  assert.equal(hasCustomConversationTuning(DEFAULT_CONVERSATION_TUNING), false);
  assert.deepEqual(
    tuningFromPlain({ customInstructions: " Stay terse ", temperature: 0.35, reasoningEffort: "low" }),
    { customInstructions: "Stay terse", temperature: 0.35, reasoningEffort: "low" },
  );

  // Persistence round-trip on SessionDocument and SessionPreferences.
  const doc = new SessionDocument({
    id: "tuning-doc",
    title: "Tuned",
    createdAt: "2026-12-18T12:00:00Z",
    updatedAt: "2026-12-18T12:00:00Z",
    messages: [],
    tuning: { customInstructions: "Answer in haiku", temperature: 0.25, reasoningEffort: "low" },
  });
  const reloadedDoc = SessionDocument.fromPlain(doc.toPlain());
  assert.deepEqual(reloadedDoc?.tuning, { customInstructions: "Answer in haiku", temperature: 0.25, reasoningEffort: "low" });

  const prefs = new SessionPreferences({ customInstructions: "Always cite sources" });
  const reloadedPrefs = SessionPreferences.fromPlain(prefs.toPlain());
  assert.equal(reloadedPrefs.customInstructions, "Always cite sources");
});

test("should_hide_reasoning_chip_for_plain_model_and_send_effort_temperature_and_instructions_when_configured", async () => {
  const plainModel = {
    id: "plain-model",
    input_modalities: ["text"],
    supported_endpoints: ["/v1/chat/completions"],
    supports_tool_calls: true,
  };
  const thinkingModel = {
    id: "thinking-model",
    input_modalities: ["text"],
    supported_endpoints: ["/v1/chat/completions"],
    supports_tool_calls: true,
    reasoning_efforts: ["off", "low", "high", "xhigh"],
    default_reasoning_effort: "off",
  };
  const journey = bootJourney(undefined, {
    models: [plainModel, thinkingModel],
    seedPreferences: { customInstructions: "Always answer concisely." },
  });
  await waitUntilReady();

  // Negative: plain model hides the Reasoning chip and omits reasoning_effort & temperature on wire.
  const reasoningAnchor = document.querySelector<HTMLElement>(".composer__menu-anchor--reasoning")!;
  assert.equal(reasoningAnchor.hidden, true);

  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  composerField.value = "First question";
  composerField.dispatchEvent(new window.Event("input", { bubbles: true }));
  document.querySelector<HTMLButtonElement>('[data-testid="composer-send"]')?.click();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "first turn complete");

  const firstBody = JSON.parse(journey.daemon.requests.filter((request) => request.url.endsWith("/v1/chat/completions"))[0]!.body!) as {
    reasoning_effort?: string;
    temperature?: number;
    messages: Array<{ role: string; content: string }>;
  };
  assert.equal("reasoning_effort" in firstBody, false);
  assert.equal("temperature" in firstBody, false);
  assert.match(firstBody.messages[0]?.content ?? "", /Always answer concisely\./);

  // Positive: switching to thinking model reveals Reasoning chip showing advertised default "Off".
  document.querySelector<HTMLButtonElement>('[data-testid="composer-model"]')?.click();
  const thinkingOption = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-testid="composer-model-menu"] [role="menuitemradio"]'))
    .find((button) => button.textContent?.includes("thinking-model"));
  assert.ok(thinkingOption, "thinking-model appears in model menu");
  thinkingOption.click();

  await waitFor(() => !reasoningAnchor.hidden, "reasoning chip appears for thinking model");
  assert.equal(document.querySelector('[data-testid="composer-reasoning-label"]')?.textContent, "Off");

  // Select "High" reasoning effort from chip menu.
  document.querySelector<HTMLButtonElement>('[data-testid="composer-reasoning"]')?.click();
  document.querySelector<HTMLButtonElement>('[data-testid="reasoning-option-high"]')?.click();
  await waitFor(() => document.querySelector('[data-testid="composer-reasoning-label"]')?.textContent === "High", "reasoning updated to High");

  // Open Conversation settings popover, set temperature to 0.25 and conversation instructions.
  document.querySelector<HTMLButtonElement>('[data-testid="composer-tuning"]')?.click();
  const tuningPanel = document.querySelector<HTMLElement>('[data-testid="composer-tuning-panel"]')!;
  assert.equal(tuningPanel.hidden, false);
  assert.equal(document.querySelector<HTMLElement>('[data-testid="tuning-global-note"]')?.hidden, false);

  const slider = document.querySelector<HTMLInputElement>('[data-testid="tuning-temperature-slider"]')!;
  slider.value = "0.25";
  slider.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(document.querySelector('[data-testid="tuning-temperature-value"]')?.textContent, "0.25");

  const instructionsInput = document.querySelector<HTMLTextAreaElement>('[data-testid="tuning-instructions"]')!;
  instructionsInput.value = "Respond in bullet points.";
  instructionsInput.dispatchEvent(new window.Event("change", { bubbles: true }));

  // Send a turn and verify reasoning_effort, temperature, and both instruction layers reach the daemon.
  composerField.value = "Second question";
  composerField.dispatchEvent(new window.Event("input", { bubbles: true }));
  document.querySelector<HTMLButtonElement>('[data-testid="composer-send"]')?.click();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 4, "second turn complete");

  const chatRequests = journey.daemon.requests.filter((request) => request.url.endsWith("/v1/chat/completions"));
  const secondBody = JSON.parse(chatRequests[1]!.body!) as {
    reasoning_effort?: string;
    temperature?: number;
    messages: Array<{ role: string; content: string }>;
  };
  assert.equal(secondBody.reasoning_effort, "high");
  assert.equal(secondBody.temperature, 0.25);
  assert.match(secondBody.messages[0]?.content ?? "", /Always answer concisely\./);
  assert.match(secondBody.messages[0]?.content ?? "", /Respond in bullet points\./);

  // Edge: reloading restores per-conversation tuning and resetting temperature omits it again.
  const reloaded = bootJourney(journey, { models: [plainModel, thinkingModel] });
  await waitUntilReady();
  await waitFor(() => document.querySelector('[data-testid="composer-reasoning-label"]')?.textContent === "High", "reloaded reasoning effort");
  assert.equal(document.querySelector('[data-testid="tuning-temperature-value"]')?.textContent, "0.25");
  assert.equal(document.querySelector<HTMLTextAreaElement>('[data-testid="tuning-instructions"]')?.value, "Respond in bullet points.");

  document.querySelector<HTMLButtonElement>('[data-testid="tuning-temperature-reset"]')?.click();
  await waitFor(() => document.querySelector('[data-testid="tuning-temperature-value"]')?.textContent === "Model default", "temperature reset");
  const reloadedComposer = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  reloadedComposer.value = "Third question";
  reloadedComposer.dispatchEvent(new window.Event("input", { bubbles: true }));
  document.querySelector<HTMLButtonElement>('[data-testid="composer-send"]')?.click();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 6, "third turn complete");

  const reloadedChatRequests = reloaded.daemon.requests.filter((request) => request.url.endsWith("/v1/chat/completions"));
  const thirdBody = JSON.parse(reloadedChatRequests[reloadedChatRequests.length - 1]!.body!) as {
    reasoning_effort?: string;
    temperature?: number;
  };
  assert.equal(thirdBody.reasoning_effort, "high");
  assert.equal("temperature" in thirdBody, false);
});

test("should_persist_global_custom_instructions_when_closing_settings_without_blur", async () => {
  const journey = bootJourney(undefined, {
    models: [{ id: "plain-model", input_modalities: ["text"], supported_endpoints: ["/v1/chat/completions"], supports_tool_calls: true }],
  });
  await waitUntilReady();

  // Open Settings via the standard host command (⌘,).
  window.__thintalkCommands?.run({ name: "openSettings" });
  await waitFor(() => document.querySelector<HTMLTextAreaElement>("#settings-custom-instructions") !== null, "settings instructions visible");

  const globalField = document.querySelector<HTMLTextAreaElement>("#settings-custom-instructions")!;
  globalField.focus();
  globalField.value = "Always write crisp prose.";
  globalField.dispatchEvent(new window.Event("input", { bubbles: true }));

  // Close Settings immediately via Escape without explicitly blurring the textarea.
  document.querySelector<HTMLElement>("#settings")?.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  await waitFor(() => document.querySelector<HTMLElement>("#settings")?.hidden === true, "settings closed");

  // Reload and verify the global custom instructions survived and are injected into the next turn.
  const reloaded = bootJourney(journey, {
    models: [{ id: "plain-model", input_modalities: ["text"], supported_endpoints: ["/v1/chat/completions"], supports_tool_calls: true }],
  });
  await waitUntilReady();

  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  composerField.value = "Check global instructions";
  composerField.dispatchEvent(new window.Event("input", { bubbles: true }));
  document.querySelector<HTMLButtonElement>('[data-testid="composer-send"]')?.click();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "turn after settings close");

  const sentBody = JSON.parse(reloaded.daemon.requests.find((request) => request.url.endsWith("/v1/chat/completions"))!.body!) as {
    messages: Array<{ role: string; content: string }>;
  };
  assert.match(sentBody.messages[0]?.content ?? "", /Always write crisp prose\./);
});
