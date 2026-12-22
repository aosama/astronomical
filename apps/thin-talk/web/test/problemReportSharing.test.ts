import assert from "node:assert/strict";
import { test } from "node:test";
import { MAXIMUM_NOTE_CHARACTERS, gitHubIssueURL, issueTitle, reportText } from "../src/daemon/ProblemReportSharing";
import { DISCORD_INVITE_URL } from "../src/daemon/ProjectLinks";

const REPORT_LINES = ["App: Astronomical 0.2.140", "Mac: Apple M5 Pro, 48 GB, macOS 27.2", "Problem: model load failed"];

test("should_copy_the_lines_the_person_read_and_nothing_more_without_a_note", () => {
  assert.equal(reportText(REPORT_LINES, ""), REPORT_LINES.join("\n"));
  assert.equal(reportText(REPORT_LINES, "   \n "), REPORT_LINES.join("\n"));
});

test("should_add_a_trimmed_note_as_the_last_line_cut_to_the_limit", () => {
  assert.equal(reportText(REPORT_LINES, "  replies got slow  ").split("\n").pop(), "Your note: replies got slow");
  const longNote = "é".repeat(MAXIMUM_NOTE_CHARACTERS + 40);
  const lastLine = reportText(REPORT_LINES, longNote).split("\n").pop() ?? "";
  assert.equal(lastLine.length, "Your note: ".length + MAXIMUM_NOTE_CHARACTERS);
});

test("should_title_an_issue_by_the_reports_problem_line_or_plainly_without_one", () => {
  assert.equal(issueTitle(REPORT_LINES), "Problem report: model load failed");
  assert.equal(issueTitle(["App: Astronomical 0.2.140"]), "Problem report");
  assert.equal(issueTitle([]), "Problem report");
});

test("should_open_a_new_issue_on_the_projects_repository_holding_the_report_and_the_note", () => {
  const issueAddress = new URL(gitHubIssueURL(REPORT_LINES, "the window froze & stayed frozen"));
  assert.equal(issueAddress.origin + issueAddress.pathname, "https://github.com/aosama/astronomical/issues/new");
  assert.equal(issueAddress.searchParams.get("title"), "Problem report: model load failed");
  const issueBody = issueAddress.searchParams.get("body") ?? "";
  assert.ok(issueBody.includes("the window froze & stayed frozen"));
  for (const reportLine of REPORT_LINES) {
    assert.ok(issueBody.includes(reportLine), reportLine);
  }
});

test("should_ask_for_what_happened_in_the_issue_when_no_note_was_typed", () => {
  const issueBody = new URL(gitHubIssueURL(REPORT_LINES, "")).searchParams.get("body") ?? "";
  assert.ok(issueBody.includes("(Say what you were doing when this happened.)"));
  assert.ok(!issueBody.includes("Your note:"));
});

test("should_lead_to_the_community_server_over_https", () => {
  assert.equal(new URL(DISCORD_INVITE_URL).protocol, "https:");
  assert.equal(new URL(DISCORD_INVITE_URL).hostname, "discord.gg");
});
