import assert from "node:assert/strict";
import { test } from "node:test";
import {
  applyFindHighlights,
  clearFindHighlights,
  FIND_HIGHLIGHT_ACTIVE,
  FIND_HIGHLIGHT_ALL,
  findTranscriptMatches,
} from "../src/transcript/TranscriptFindEngine";
import { TranscriptFindBar } from "../src/transcript/TranscriptFindBar";
import { installDom, waitFor } from "./support/dom";
import { bootJourney, sendUserMessage, waitUntilReady } from "./support/journey";

function makeTranscriptDom(html: string): { surface: HTMLElement; transcript: HTMLElement } {
  const surface = document.createElement("div");
  surface.id = "surface";
  const transcript = document.createElement("main");
  transcript.id = "transcript";
  transcript.innerHTML = html;
  surface.appendChild(transcript);
  document.body.replaceChildren(surface);
  return { surface, transcript };
}

test("should_find_matches_across_inline_formatting_and_exclude_chrome_buttons", () => {
  const { transcript } = makeTranscriptDom(`
    <article class="message message--assistant">
      <div class="markdown-body">
        <p>Call the <code>findText</code> helper to search <strong>inline code</strong> cleanly.</p>
        <div class="code-block"><button class="code-block__copy">Copy</button><pre><code>const copy = "findText";</code></pre></div>
      </div>
      <div class="message__actions"><button>Copy</button></div>
    </article>
  `);

  // Negative: blank query or non-existent query returns zero matches.
  assert.equal(findTranscriptMatches(transcript, "   ").length, 0);
  assert.equal(findTranscriptMatches(transcript, "nonexistent-needle").length, 0);

  // Edge: match spans across plain text and inline <code> formatting.
  const crossFormatMatches = findTranscriptMatches(transcript, "the findtext helper");
  assert.equal(crossFormatMatches.length, 1);
  assert.equal(crossFormatMatches[0]?.range.toString(), "the findText helper");

  // Negative/edge: chrome buttons ("Copy") are excluded, while code content ("copy") is found.
  const copyMatches = findTranscriptMatches(transcript, "copy");
  assert.equal(copyMatches.length, 1);
  assert.equal(copyMatches[0]?.range.toString(), "copy");
});

test("should_highlight_with_custom_highlight_api_when_available_and_clear_completely", () => {
  const { transcript } = makeTranscriptDom(`
    <article class="message message--assistant">
      <div class="markdown-body"><p>Alpha beta alpha gamma alpha.</p></div>
    </article>
  `);

  const registered = new Map<string, unknown[]>();
  const globalRecord = globalThis as unknown as {
    CSS?: { highlights?: { set(name: string, value: unknown): void; delete(name: string): void } };
    Highlight?: new (...ranges: unknown[]) => unknown;
  };
  const previousCSS = globalRecord.CSS;
  const previousHighlight = globalRecord.Highlight;
  class FakeHighlight {
    public readonly ranges: unknown[];
    public constructor(...ranges: unknown[]) {
      this.ranges = ranges;
    }
  }
  globalRecord.CSS = {
    highlights: {
      set: (name, value) => {
        registered.set(name, (value as FakeHighlight).ranges);
      },
      delete: (name) => {
        registered.delete(name);
      },
    },
  };
  globalRecord.Highlight = FakeHighlight;

  try {
    const matches = findTranscriptMatches(transcript, "alpha");
    assert.equal(matches.length, 3);
    const applied = applyFindHighlights(transcript, matches, 1, "auto");
    assert.equal(applied.mode, "custom-highlight");
    assert.equal(registered.get(FIND_HIGHLIGHT_ALL)?.length, 3);
    assert.equal(registered.get(FIND_HIGHLIGHT_ACTIVE)?.length, 1);
    assert.equal(transcript.querySelectorAll("mark.transcript-find-mark").length, 0);

    clearFindHighlights(transcript);
    assert.equal(registered.size, 0);
  } finally {
    globalRecord.CSS = previousCSS;
    globalRecord.Highlight = previousHighlight;
  }
});

test("should_count_wrap_around_open_folded_reasoning_and_remove_marks_on_close", () => {
  const { surface, transcript } = makeTranscriptDom(`
    <article class="message message--user">
      <div class="markdown-body"><p>Where is the orbital beacon?</p></div>
    </article>
    <article class="message message--assistant">
      <details class="reasoning" id="reasoning-1">
        <summary>Reasoning</summary>
        <div class="reasoning__body">Checking the orbital telemetry first.</div>
      </details>
      <div class="markdown-body"><p>The <code>orbital</code> relay is online.</p></div>
    </article>
  `);

  const findBar = new TranscriptFindBar({
    surfaceElement: surface,
    transcriptElement: transcript,
    highlightStrategy: "marks",
  });
  const input = document.querySelector<HTMLInputElement>('[data-testid="transcript-find-input"]')!;
  const count = document.querySelector<HTMLElement>('[data-testid="transcript-find-count"]')!;
  const nextButton = document.querySelector<HTMLButtonElement>('[data-testid="transcript-find-next"]')!;
  const prevButton = document.querySelector<HTMLButtonElement>('[data-testid="transcript-find-prev"]')!;
  const reasoningDetails = document.querySelector<HTMLDetailsElement>("#reasoning-1")!;

  assert.equal(reasoningDetails.open, false);
  findBar.open();
  assert.equal(findBar.openState, true);

  // Negative: unmatched query shows "No matches" and disables navigation buttons.
  input.value = "pulsar";
  input.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(count.textContent, "No matches");
  assert.equal(nextButton.disabled, true);
  assert.equal(prevButton.disabled, true);
  assert.equal(transcript.querySelectorAll("mark.transcript-find-mark").length, 0);

  // Positive: matching query counts 3 matches, highlights all, and marks 1 of 3 active.
  input.value = "orbital";
  input.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(count.textContent, "1 of 3");
  assert.equal(nextButton.disabled, false);
  assert.equal(transcript.querySelectorAll("mark.transcript-find-mark").length, 3);
  assert.equal(transcript.querySelectorAll("mark.transcript-find-mark--active").length, 1);

  // Edge: stepping to match 2 inside folded reasoning opens the <details> disclosure.
  findBar.stepNext();
  assert.equal(count.textContent, "2 of 3");
  assert.equal(reasoningDetails.open, true, "folded reasoning opens when active match is inside");

  // Positive: stepping forward wraps from 3 of 3 back to 1 of 3; stepping backward wraps to 3 of 3.
  findBar.stepNext();
  assert.equal(count.textContent, "3 of 3");
  findBar.stepNext();
  assert.equal(count.textContent, "1 of 3");
  findBar.stepPrevious();
  assert.equal(count.textContent, "3 of 3");

  // Closing removes every highlight cleanly.
  findBar.close();
  assert.equal(findBar.openState, false);
  assert.equal(transcript.querySelectorAll("mark.transcript-find-mark").length, 0);
});

test("should_open_find_bar_via_command_f_and_host_commands_in_live_journey", async () => {
  bootJourney(undefined, {
    chatReplySequence: [
      [
        `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: "Inspecting Verona clockwork." } }] })}\n\n`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: "In fair Verona we lay our Verona scene." }, finish_reason: "stop" }] })}\n\n`,
        "data: [DONE]\n\n",
      ],
    ],
  });
  await waitUntilReady();

  sendUserMessage("Tell me about Verona");
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "turn finished");

  // Open via ⌘F keyboard shortcut.
  document.dispatchEvent(new window.KeyboardEvent("keydown", { key: "f", metaKey: true, cancelable: true }));
  const findBar = document.querySelector<HTMLElement>('[data-testid="transcript-find-bar"]')!;
  assert.equal(findBar.hidden, false);

  const findInput = document.querySelector<HTMLInputElement>('[data-testid="transcript-find-input"]')!;
  findInput.value = "Verona";
  findInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(document.querySelector('[data-testid="transcript-find-count"]')?.textContent, "1 of 4");

  // Host commands (Edit ▸ Find Next / Find Previous) step through matches.
  assert.equal(window.__thintalkCommands?.run({ name: "findNext" }), true);
  assert.equal(document.querySelector('[data-testid="transcript-find-count"]')?.textContent, "2 of 4");
  assert.equal(window.__thintalkCommands?.run({ name: "findPrevious" }), true);
  assert.equal(document.querySelector('[data-testid="transcript-find-count"]')?.textContent, "1 of 4");

  // Escape closes and clears highlights.
  findInput.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", cancelable: true }));
  assert.equal(findBar.hidden, true);
  assert.equal(document.querySelectorAll("mark.transcript-find-mark").length, 0);
});

test("should_exclude_code_block_labels_and_branch_controls_and_flush_on_session_change", () => {
  installDom();
  const surfaceElement = document.getElementById("surface")!;
  const transcript = document.getElementById("transcript")!;
  transcript.innerHTML =
    `<article class="message message--assistant">` +
    `<div class="markdown-body">` +
    `<div class="code-block"><pre><code>print(1)</code></pre><div class="code-block__tools"><span class="code-block__label">python</span><button type="button" class="code-block__copy">Copy</button></div></div>` +
    `<p>Real python prose</p>` +
    `</div>` +
    `<div class="message__actions"><span class="message__branches">python 1 / 2</span></div>` +
    `</article>`;

  const matches = findTranscriptMatches(transcript, "python");
  assert.equal(matches.length, 1, "code-block language labels and branch controls are excluded from Find matches");

  let flushCount = 0;
  const findBar = new TranscriptFindBar({
    surfaceElement,
    transcriptElement: transcript,
    highlightStrategy: "marks",
    flushTranscriptBeforeSearch: () => {
      flushCount += 1;
      transcript.innerHTML = `<article class="message message--assistant"><div class="markdown-body"><p>Flushed session python match</p></div></article>`;
    },
  });
  findBar.open();
  const findInput = document.getElementById("transcript-find-input") as HTMLInputElement;
  findInput.value = "python";
  findInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  findBar.onTranscriptUpdated("session-a");
  assert.equal(flushCount, 1, "switching sessions flushes pending transcript renders before rescanning");
  assert.equal(findBar.matchCount, 1);

  findBar.dispose();
});
