import assert from "node:assert/strict";
import { test } from "node:test";
import { NEVER_INCLUDED_TEXT, ProblemReportCard } from "../src/daemon/ProblemReportCard";
import { ProblemReportClient, type FetchFunction } from "../src/daemon/ProblemReportClient";
import { DISCORD_INVITE_URL } from "../src/daemon/ProjectLinks";

const REPORT_LINES = ["App: Astronomical 0.2.140", "Mac: Apple M5 Pro, 48 GB, macOS 27.2", "Problem: model load failed"];
const ONE_WAITING = { waiting: [{ report_number: 4, readable_lines: REPORT_LINES }] };

interface CardUnderTest {
  card: ProblemReportCard;
  engineCalls: string[];
  copiedTexts: string[];
  openedAddresses: string[];
}

/** A card over a stand-in engine that answers the list with `listBody`
 * (null: the engine is not answering) and records everything asked of it. */
function cardFor(listBody: unknown | null): CardUnderTest {
  const banner = document.createElement("aside");
  document.body.replaceChildren(banner);
  const engineCalls: string[] = [];
  const copiedTexts: string[] = [];
  const openedAddresses: string[] = [];
  const fetchFunction: FetchFunction = async (input, init) => {
    engineCalls.push(`${init?.method ?? "GET"} ${input.replace("http://engine", "")}`);
    if (listBody === null) {
      throw new TypeError("engine not answering");
    }
    return new Response(JSON.stringify(input.endsWith("/v1/problem-reports") ? listBody : { status: "dismissed" }), { status: 200 });
  };
  const card = new ProblemReportCard({
    client: new ProblemReportClient({ daemonBaseURL: "http://engine", fetchFunction }),
    actions: { copyText: (copiedText) => copiedTexts.push(copiedText), openExternal: (address) => openedAddresses.push(address) },
    document,
    placeAfter: banner,
  });
  return { card, engineCalls, copiedTexts, openedAddresses };
}

function part(card: ProblemReportCard, testID: string): HTMLElement {
  return card.element.querySelector(`[data-testid="${testID}"]`) as HTMLElement;
}

async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

test("should_show_the_whole_report_the_promise_and_that_nothing_is_sent", async () => {
  const { card } = cardFor(ONE_WAITING);
  await card.refresh();
  assert.equal(card.element.hidden, false);
  assert.equal(part(card, "problem-report-lines").textContent, REPORT_LINES.join("\n"));
  const cardText = card.element.textContent ?? "";
  assert.ok(cardText.includes(NEVER_INCLUDED_TEXT));
  assert.ok(cardText.includes("Astronomical sends nothing itself."));
});

test("should_show_nothing_when_no_report_waits_or_the_engine_does_not_answer", async () => {
  for (const listBody of [{ waiting: [] }, {}, null]) {
    const { card } = cardFor(listBody);
    await card.refresh();
    assert.equal(card.element.hidden, true);
    assert.equal(card.element.childElementCount, 0);
  }
});

test("should_copy_the_report_with_the_typed_note_and_ask_the_engine_for_nothing_more", async () => {
  const { card, engineCalls, copiedTexts, openedAddresses } = cardFor(ONE_WAITING);
  await card.refresh();
  (part(card, "problem-report-note") as HTMLTextAreaElement).value = "it froze";
  part(card, "problem-report-copy").click();
  assert.deepEqual(copiedTexts, [`${REPORT_LINES.join("\n")}\nYour note: it froze`]);
  assert.deepEqual(openedAddresses, []);
  assert.deepEqual(engineCalls, ["GET /v1/problem-reports"]);
  assert.equal(part(card, "problem-report-outcome").textContent, "Copied.");
  assert.equal(card.element.hidden, false);
});

test("should_open_a_filled_in_github_issue_without_copying", async () => {
  const { card, copiedTexts, openedAddresses } = cardFor(ONE_WAITING);
  await card.refresh();
  part(card, "problem-report-github").click();
  assert.equal(openedAddresses.length, 1);
  assert.ok(openedAddresses[0]?.startsWith("https://github.com/aosama/astronomical/issues/new?title="));
  assert.deepEqual(copiedTexts, []);
  assert.match(part(card, "problem-report-outcome").textContent ?? "", /Press Submit there/);
});

test("should_copy_the_report_and_open_the_community_for_ask_on_discord", async () => {
  const { card, copiedTexts, openedAddresses } = cardFor(ONE_WAITING);
  await card.refresh();
  part(card, "problem-report-discord").click();
  assert.deepEqual(copiedTexts, [REPORT_LINES.join("\n")]);
  assert.deepEqual(openedAddresses, [DISCORD_INVITE_URL]);
  assert.match(part(card, "problem-report-outcome").textContent ?? "", /Paste it into your message/);
});

test("should_close_and_tell_the_engine_when_dismissed", async () => {
  const { card, engineCalls, copiedTexts, openedAddresses } = cardFor(ONE_WAITING);
  await card.refresh();
  part(card, "problem-report-dismiss").click();
  await settle();
  assert.equal(card.element.hidden, true);
  assert.deepEqual(engineCalls, ["GET /v1/problem-reports", "POST /v1/problem-reports/4/dismiss"]);
  assert.deepEqual(copiedTexts, []);
  assert.deepEqual(openedAddresses, []);
});

test("should_keep_a_note_being_typed_when_the_same_report_is_still_the_newest", async () => {
  const { card } = cardFor(ONE_WAITING);
  await card.refresh();
  (part(card, "problem-report-note") as HTMLTextAreaElement).value = "half a sentence";
  await card.refresh();
  assert.equal((part(card, "problem-report-note") as HTMLTextAreaElement).value, "half a sentence");
});

test("should_offer_no_way_to_send_without_asking", async () => {
  const { card } = cardFor(ONE_WAITING);
  await card.refresh();
  assert.equal(card.element.querySelector('input[type="checkbox"]'), null);
  assert.ok(!(card.element.textContent ?? "").includes("without asking"));
});
