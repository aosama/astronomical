import assert from "node:assert/strict";
import { test } from "node:test";
import { ChatCompletionChunk } from "../src/chat/ChatCompletionChunk";
import {
  contextUsageLevel,
  formatReplyMetrics,
  replyMetricsFromPlain,
  replyMetricsToPlain,
  TurnMetricsTracker,
} from "../src/chat/ReplyMetrics";
import { waitFor } from "./support/dom";
import { bootJourney, sendUserMessage, waitUntilReady } from "./support/journey";

test("should_compute_reply_metrics_from_real_stream_timing_and_omit_missing_parts", () => {
  // Negative: a turn stopped before the first token produces null metrics.
  let now = 1000;
  const stoppedTracker = new TurnMetricsTracker(() => now);
  stoppedTracker.startRound();
  now = 1600;
  stoppedTracker.endRound();
  assert.equal(stoppedTracker.snapshot(), null);
  assert.equal(formatReplyMetrics(null), null);

  // Edge: an answer with no reasoning omits "thought ...".
  now = 2000;
  const plainTracker = new TurnMetricsTracker(() => now);
  plainTracker.startRound();
  now = 2400; // 0.4 s TTFT
  plainTracker.noteTextDelta();
  now = 3400; // 1.0 s decode
  plainTracker.noteUsage({ promptTokens: 500, completionTokens: 93, totalTokens: 593 });
  plainTracker.endRound();
  const plainMetrics = plainTracker.snapshot();
  assert.ok(plainMetrics);
  assert.equal(plainMetrics.thoughtSeconds, null);
  assert.equal(formatReplyMetrics(plainMetrics), "93 tok/s · first word 0.4 s");

  // Positive: reasoning + answer produces full footer string and round-trips cleanly.
  now = 10_000;
  const thinkingTracker = new TurnMetricsTracker(() => now);
  thinkingTracker.startRound();
  now = 10_400; // 0.4 s first token
  thinkingTracker.noteReasoningDelta();
  now = 16_400; // 6.0 s thought
  thinkingTracker.noteTextDelta();
  now = 18_400; // 8.0 s total decode
  thinkingTracker.noteUsage({ promptTokens: 1200, completionTokens: 400, totalTokens: 1600 });
  thinkingTracker.endRound();
  const thinkingMetrics = thinkingTracker.snapshot();
  assert.ok(thinkingMetrics);
  assert.equal(formatReplyMetrics(thinkingMetrics), "50 tok/s · first word 0.4 s · thought 6.0 s");
  assert.deepEqual(replyMetricsFromPlain(replyMetricsToPlain(thinkingMetrics)), thinkingMetrics);

  // Edge: sub-millisecond decode rounds do not emit inflated tok/s spikes, and reset() clears for steered turns.
  let subMsClock = 100;
  const subMsTracker = new TurnMetricsTracker(() => subMsClock);
  subMsTracker.startRound();
  subMsClock = 101;
  subMsTracker.noteTextDelta();
  subMsClock = 102; // 1 ms decode (< 5 ms floor)
  subMsTracker.noteUsage({ promptTokens: 10, completionTokens: 20, totalTokens: 30 });
  subMsTracker.endRound();
  assert.equal(subMsTracker.snapshot()?.tokensPerSecond, null);

  subMsTracker.reset();
  assert.equal(subMsTracker.snapshot(), null);
});

test("should_parse_sse_usage_chunks_and_classify_context_ring_thresholds", () => {
  // Positive: final chunk with usage parses prompt/completion/total tokens.
  const chunk = ChatCompletionChunk.fromServerSentEventLine(
    `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 310, completion_tokens: 90, total_tokens: 400 } })}`,
  );
  assert.deepEqual(chunk?.usage, { promptTokens: 310, completionTokens: 90, totalTokens: 400 });

  // Negative: malformed usage is ignored cleanly without failing the chunk.
  const badUsageChunk = ChatCompletionChunk.fromServerSentEventLine(
    `data: ${JSON.stringify({ choices: [{ delta: { content: "hi" } }], usage: { prompt_tokens: -1 } })}`,
  );
  assert.equal(badUsageChunk?.usage, null);

  // Edge / boundary thresholds for the composer context-usage ring (80% warning, 95% critical).
  assert.equal(contextUsageLevel({ usedTokens: 799, windowTokens: 1000 }).severity, "normal");
  assert.equal(contextUsageLevel({ usedTokens: 800, windowTokens: 1000 }).severity, "warning");
  assert.equal(contextUsageLevel({ usedTokens: 950, windowTokens: 1000 }).severity, "critical");
  assert.equal(contextUsageLevel({ usedTokens: 1200, windowTokens: 1000 }).percent, 100);
});

test("should_render_reply_speed_footer_and_update_composer_context_ring_including_amber_warning_and_popover", async () => {
  const modelWithContext = {
    id: "ctx-model",
    input_modalities: ["text"],
    supported_endpoints: ["/v1/chat/completions"],
    supports_tool_calls: true,
    context_window: 1000,
  };
  const journey = bootJourney(undefined, {
    models: [modelWithContext],
    chatReplySequence: [
      [
        `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "Thinking..." } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: "First answer." } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 300, completion_tokens: 50, total_tokens: 350 } })}\n\n`,
        "data: [DONE]\n\n",
      ],
      [
        `data: ${JSON.stringify({ choices: [{ delta: { content: "Second answer near limit." } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 780, completion_tokens: 60, total_tokens: 840 } })}\n\n`,
        "data: [DONE]\n\n",
      ],
    ],
  });
  await waitUntilReady();

  // Before the first turn, the context ring stays hidden.
  const ringAnchor = document.querySelector<HTMLElement>(".composer__menu-anchor--context")!;
  assert.equal(ringAnchor.hidden, true);

  // Send turn 1: verify stream_options.include_usage was sent, reply metrics appear, and ring shows 35% normal.
  sendUserMessage("Hello");
  await waitFor(() => document.querySelector('[data-testid="reply-metrics"]') !== null, "reply metrics rendered");
  const requestBody = JSON.parse(journey.daemon.requests.find((request) => request.url.endsWith("/v1/chat/completions"))!.body!) as {
    stream_options?: { include_usage: boolean };
  };
  assert.deepEqual(requestBody.stream_options, { include_usage: true });
  assert.match(document.querySelector('[data-testid="reply-metrics"]')?.textContent ?? "", /first word/);

  const ringButton = document.querySelector<HTMLButtonElement>('[data-testid="composer-context-ring"]')!;
  assert.equal(ringAnchor.hidden, false);
  assert.equal(ringButton.dataset.severity, "normal");

  // Send turn 2 pushing usage to 840/1000 (84%): ring turns amber warning and popover explains trimming.
  sendUserMessage("Push past 80%");
  await waitFor(() => ringButton.dataset.severity === "warning", "ring turned amber at >= 80%");
  assert.ok(ringButton.classList.contains("composer__context-ring--warning"));

  ringButton.click();
  const popover = document.querySelector<HTMLElement>('[data-testid="context-usage-popover"]')!;
  assert.equal(popover.hidden, false);
  assert.match(document.querySelector('[data-testid="context-usage-stats"]')?.textContent ?? "", /840 \/ 1,000 tokens \(84%\) — approaching limit/);
  assert.match(popover.textContent ?? "", /older turns are automatically trimmed/i);

  // Reloading restores both the saved reply metrics and the context-usage ring state.
  bootJourney(journey, { models: [modelWithContext] });
  await waitUntilReady();
  await waitFor(() => document.querySelector('[data-testid="composer-context-ring"]')?.getAttribute("data-severity") === "warning", "reloaded warning ring");
  assert.equal(document.querySelectorAll('[data-testid="reply-metrics"]').length, 2);
});
