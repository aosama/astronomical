import assert from "node:assert/strict";
import { test } from "node:test";
import { SettingsSharing } from "../src/astro/SettingsSharing";
import { ProblemReportClient, type FetchFunction } from "../src/daemon/ProblemReportClient";

const PERSON_REPORT_LINES = ["App: Astronomical 0.2.140", "Problem: reported by you"];

interface SharingUnderTest {
  sharing: SettingsSharing;
  engineCalls: string[];
  copiedTexts: string[];
  openedAddresses: string[];
}

/** The group over a stand-in engine; `canStartReport` false makes the engine
 * refuse to start a report. */
function sharingFor(canStartReport = true): SharingUnderTest {
  const engineCalls: string[] = [];
  const copiedTexts: string[] = [];
  const openedAddresses: string[] = [];
  const fetchFunction: FetchFunction = async (input, init) => {
    engineCalls.push(`${init?.method ?? "GET"} ${input.replace("http://engine", "")}`);
    if (input.endsWith("/v1/problem-reports")) {
      return new Response(JSON.stringify({ report_number: 9, readable_lines: PERSON_REPORT_LINES }), { status: canStartReport ? 200 : 503 });
    }
    return new Response(JSON.stringify({ status: "dismissed" }), { status: 200 });
  };
  const client = new ProblemReportClient({ daemonBaseURL: "http://engine", fetchFunction });
  const sharing = new SettingsSharing(document, client, {
    copyText: (copiedText) => copiedTexts.push(copiedText),
    openExternal: (address) => openedAddresses.push(address),
  });
  return { sharing, engineCalls, copiedTexts, openedAddresses };
}

function press(sharing: SettingsSharing, testID: string): void {
  (sharing.element.querySelector(`[data-testid="${testID}"]`) as HTMLElement).click();
}

async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

test("should_say_what_stays_private_and_what_the_app_fetches_without_asking_the_engine", async () => {
  const { sharing, engineCalls } = sharingFor();
  await sharing.refresh();
  const groupText = sharing.element.textContent ?? "";
  assert.match(groupText, /Chats, files and imagesStay on this Mac/);
  assert.match(groupText, /Model downloadsFetched only when you choose one/);
  assert.match(groupText, /UpdatesThe app checks for a new version of itself/);
  assert.match(groupText, /Problem reportsNever sent by Astronomical\. You can copy one or post it yourself\./);
  assert.deepEqual(engineCalls, []);
});

test("should_offer_no_choice_to_send_no_daily_count_and_no_sent_list", async () => {
  const { sharing } = sharingFor();
  await sharing.refresh();
  const groupText = sharing.element.textContent ?? "";
  assert.equal(sharing.element.querySelector("select"), null);
  assert.ok(!groupText.includes("Daily count"));
  assert.ok(!groupText.includes("Problem reports sent"));
});

test("should_show_the_report_the_person_asked_for_with_the_ways_to_pass_it_on", async () => {
  const { sharing, copiedTexts } = sharingFor();
  await sharing.refresh();
  press(sharing, "settings-report-problem");
  await settle();
  assert.equal(sharing.element.querySelector('[data-testid="settings-person-report-lines"]')?.textContent, PERSON_REPORT_LINES.join("\n"));
  press(sharing, "settings-person-report-copy");
  assert.deepEqual(copiedTexts, [PERSON_REPORT_LINES.join("\n")]);
});

test("should_close_the_report_and_tell_the_engine_when_dismissed", async () => {
  const { sharing, engineCalls } = sharingFor();
  await sharing.refresh();
  press(sharing, "settings-report-problem");
  await settle();
  press(sharing, "settings-person-report-dismiss");
  await settle();
  assert.equal(sharing.element.querySelector('[data-testid="settings-person-report"]'), null);
  assert.deepEqual(engineCalls, ["POST /v1/problem-reports", "POST /v1/problem-reports/9/dismiss"]);
  assert.notEqual(sharing.element.querySelector('[data-testid="settings-report-problem"]'), null);
});

test("should_say_so_when_a_report_cannot_be_started", async () => {
  const { sharing } = sharingFor(false);
  await sharing.refresh();
  press(sharing, "settings-report-problem");
  await settle();
  assert.equal(sharing.element.querySelector('[data-testid="settings-report-problem-detail"]')?.textContent, "A report can't be started right now.");
  assert.equal(sharing.element.querySelector('[data-testid="settings-person-report"]'), null);
});

test("should_let_go_of_a_started_report_when_settings_closes_and_do_nothing_without_one", async () => {
  const { sharing, engineCalls } = sharingFor();
  await sharing.discardReport();
  assert.deepEqual(engineCalls, [], "nothing was started, so nothing is dismissed");
  await sharing.startReport();
  await sharing.discardReport();
  assert.deepEqual(engineCalls, ["POST /v1/problem-reports", "POST /v1/problem-reports/9/dismiss"]);
  await sharing.refresh();
  assert.equal(sharing.element.querySelector('[data-testid="settings-person-report"]'), null);
});

test("should_put_the_caret_in_the_note_when_a_report_is_started", async () => {
  const { sharing } = sharingFor();
  document.body.replaceChildren(sharing.element);
  await sharing.startReport();
  assert.equal((document.activeElement as HTMLElement | null)?.dataset.testid, "settings-person-report-note");
});
