import assert from "node:assert/strict";
import { test } from "node:test";
import { FOLLOW_SCROLL_THRESHOLD_PIXELS, JumpToLatestButton, distanceFromBottom, isWithinFollowThreshold } from "../src/transcript/JumpToLatestButton";
import { TranscriptView } from "../src/transcript/TranscriptView";
import { TrustBoundary } from "../src/transcript/TrustBoundary";
import { MathPipeline } from "../src/transcript/MathPipeline";
import { DiagramPipeline } from "../src/transcript/DiagramPipeline";
import { Renderer } from "../src/transcript/Renderer";

function scrollableBox(scrollHeight: number, clientHeight: number, scrollTop: number): HTMLElement {
  const element = document.createElement("div");
  Object.defineProperty(element, "scrollHeight", { value: scrollHeight, configurable: true });
  Object.defineProperty(element, "clientHeight", { value: clientHeight, configurable: true });
  element.scrollTop = scrollTop;
  return element;
}

test("should_respect_the_exact_follow_scroll_threshold_boundary", () => {
  // Negative: at bottom stays within threshold.
  const atBottom = scrollableBox(1000, 400, 600);
  assert.equal(distanceFromBottom(atBottom), 0);
  assert.equal(isWithinFollowThreshold(atBottom), true);

  // Edge: 119 px away is still following; exactly 120 px away stops following.
  const onePixelInside = scrollableBox(1000, 400, 600 - (FOLLOW_SCROLL_THRESHOLD_PIXELS - 1));
  assert.equal(isWithinFollowThreshold(onePixelInside), true);
  const exactlyAtThreshold = scrollableBox(1000, 400, 600 - FOLLOW_SCROLL_THRESHOLD_PIXELS);
  assert.equal(isWithinFollowThreshold(exactlyAtThreshold), false);

  // Positive: far above bottom is away.
  const scrolledUp = scrollableBox(1000, 400, 100);
  assert.equal(distanceFromBottom(scrolledUp), 500);
  assert.equal(isWithinFollowThreshold(scrolledUp), false);
});

test("should_show_hide_and_pulse_the_jump_button_and_resume_following_on_click", () => {
  const surface = document.createElement("div");
  const transcriptElement = scrollableBox(1000, 400, 600);
  const emptyState = document.createElement("div");
  surface.append(transcriptElement, emptyState);
  document.body.replaceChildren(surface);

  const trust = new TrustBoundary();
  const transcript = new TranscriptView({
    transcript: transcriptElement,
    emptyState,
    renderer: new Renderer({ trust, math: new MathPipeline(trust), diagrams: new DiagramPipeline() }),
    onAction: () => undefined,
    onError: () => undefined,
  });

  let latestIsStreaming = false;
  let latestIsAway = false;
  const button = new JumpToLatestButton(surface, () => transcript.jumpToLatest());
  transcript.observeFollowState((isAway) => {
    latestIsAway = isAway;
    button.update(isAway, latestIsStreaming);
  });

  // Negative: hidden at the bottom.
  assert.equal(button.element.hidden, true);
  assert.equal(button.element.classList.contains("jump-to-latest--streaming"), false);

  // Scroll away during streaming -> visible and pulsing.
  latestIsStreaming = true;
  transcriptElement.scrollTop = 200;
  transcriptElement.dispatchEvent(new window.Event("scroll"));
  assert.equal(latestIsAway, true);
  assert.equal(button.element.hidden, false);
  assert.equal(button.element.classList.contains("jump-to-latest--streaming"), true);

  // Click jumps and hides.
  button.element.click();
  assert.equal(latestIsAway, false);
  assert.equal(button.element.hidden, true);
  assert.equal(button.element.classList.contains("jump-to-latest--streaming"), false);

  // Edge: intermediate smooth-scroll events while still away must NOT re-show the button.
  transcriptElement.scrollTop = 250;
  transcriptElement.dispatchEvent(new window.Event("scroll"));
  assert.equal(button.element.hidden, true, "intermediate smooth scroll stays hidden");

  // User wheel cancels the smooth-scroll latch so scrolling up shows the button again.
  transcriptElement.dispatchEvent(new window.Event("wheel"));
  transcriptElement.dispatchEvent(new window.Event("scroll"));
  assert.equal(button.element.hidden, false);

  // Switching to an empty conversation hides the button immediately.
  transcript.render({ messages: [], notice: null });
  assert.equal(button.element.hidden, true);
});
