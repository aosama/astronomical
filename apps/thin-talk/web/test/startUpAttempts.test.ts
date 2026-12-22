import assert from "node:assert/strict";
import { test } from "node:test";
import { ENGINE_START_PATIENCE, StartUpAttempts } from "../src/boot/StartUpAttempts";
import type { StartUpOutcome } from "../src/boot/StartUpAttempts";

/** Start-up attempts whose outcomes are scripted in order; the last repeats. */
function scriptedAttempts(outcomes: StartUpOutcome[]): { attempts: StartUpAttempts; runCount: () => number } {
  let runCount = 0;
  const attempts = new StartUpAttempts(async () => {
    const outcome = outcomes[Math.min(runCount, outcomes.length - 1)] as StartUpOutcome;
    runCount += 1;
    return outcome;
  });
  return { attempts, runCount: () => runCount };
}

async function withQuickRetries(journey: () => Promise<void>): Promise<void> {
  const realPatience = { ...ENGINE_START_PATIENCE };
  Object.assign(ENGINE_START_PATIENCE, { quickRetryMilliseconds: 5, quickRetryCount: 1, slowRetryMilliseconds: 40 });
  try {
    await journey();
  } finally {
    Object.assign(ENGINE_START_PATIENCE, realPatience);
  }
}

function pause(milliseconds: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

test("should_share_one_run_between_attempts_asked_for_at_the_same_moment", async () => {
  const { attempts, runCount } = scriptedAttempts(["started"]);
  await Promise.all([attempts.attempt(), attempts.attempt(), attempts.attempt()]);
  assert.equal(runCount(), 1);
});

test("should_try_again_by_itself_until_the_engine_starts", async () => {
  await withQuickRetries(async () => {
    const { attempts, runCount } = scriptedAttempts(["worth-retrying", "started"]);
    await attempts.attempt();
    await pause(25);
    assert.equal(runCount(), 2, "one quick retry, then no more once started");
  });
});

test("should_not_try_again_after_a_failure_asking_again_cannot_fix", async () => {
  await withQuickRetries(async () => {
    const { attempts, runCount } = scriptedAttempts(["not-worth-retrying"]);
    await attempts.attempt();
    await pause(25);
    assert.equal(runCount(), 1);
  });
});

test("should_slow_down_once_the_quick_retries_are_used_up", async () => {
  await withQuickRetries(async () => {
    const { attempts, runCount } = scriptedAttempts(["worth-retrying", "worth-retrying", "started"]);
    await attempts.attempt();
    await pause(25);
    assert.equal(runCount(), 2, "the second retry waits the slow delay");
    await pause(60);
    assert.equal(runCount(), 3);
  });
});
