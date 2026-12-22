import { makeElement } from "../astro/AstroDom";
import type { ProblemReportClient, WaitingProblemReport } from "./ProblemReportClient";
import { MAXIMUM_NOTE_CHARACTERS, gitHubIssueURL, reportText } from "./ProblemReportSharing";
import { DISCORD_INVITE_URL } from "./ProjectLinks";

/** The promise shown on every report, word for word what the engine keeps. */
export const NEVER_INCLUDED_TEXT = "Never included: your chats, files, images or folder names.";

/** What a report's buttons ask the Mac app to do. Both happen on this Mac:
 * one fills the clipboard, the other opens the person's own browser. */
export interface ReportActions {
  copyText: (copiedText: string) => void;
  openExternal: (address: string) => void;
}

/** The optional box for the person's own words. What they type goes into
 * the copied report and is the only free text in it. */
function makeNoteField(document: Document, testIDPrefix: string): HTMLTextAreaElement {
  const noteField = makeElement(document, "textarea", "problem-report__note");
  noteField.dataset.testid = `${testIDPrefix}-note`;
  noteField.rows = 2;
  noteField.maxLength = MAXIMUM_NOTE_CHARACTERS;
  noteField.placeholder = "What were you doing? (optional, added to the report you copy or post)";
  noteField.setAttribute("aria-label", "What were you doing? Optional, added to the report you copy or post.");
  return noteField;
}

function makeButton(document: Document, className: string, label: string, testID: string, onPress: () => void): HTMLButtonElement {
  const button = makeElement(document, "button", className, label);
  button.type = "button";
  button.dataset.testid = testID;
  button.addEventListener("click", onPress);
  return button;
}

/**
 * Fills `panel` with one report, shown in full, and the ways to pass it on:
 * Copy report, Report on GitHub, Ask on Discord, and Dismiss.
 *
 * The person reads exactly the words they would be posting, and nothing
 * leaves this Mac from here: copying fills the clipboard, and the other two
 * open a page in their browser where they post it themselves. Shared by the
 * card under the failure banner and by Report a problem in Settings.
 */
export function fillReportPanel(
  panel: HTMLElement,
  init: { report: WaitingProblemReport; heading: string; testIDPrefix: string; actions: ReportActions; onDismiss: () => void },
): void {
  const document = panel.ownerDocument;
  const { report, testIDPrefix, actions } = init;
  const reportLines = makeElement(document, "pre", "problem-report__lines", report.readableLines.join("\n"));
  reportLines.dataset.testid = `${testIDPrefix}-lines`;
  const noteField = makeNoteField(document, testIDPrefix);
  const outcome = makeElement(document, "p", "problem-report__outcome");
  outcome.dataset.testid = `${testIDPrefix}-outcome`;
  const copyButton = makeButton(document, "problem-report__send", "Copy report", `${testIDPrefix}-copy`, () => {
    actions.copyText(reportText(report.readableLines, noteField.value));
    outcome.textContent = "Copied.";
  });
  const gitHubButton = makeButton(document, "problem-report__decline", "Report on GitHub", `${testIDPrefix}-github`, () => {
    actions.openExternal(gitHubIssueURL(report.readableLines, noteField.value));
    outcome.textContent = "Opened in your browser. Press Submit there to post it.";
  });
  const discordButton = makeButton(document, "problem-report__decline", "Ask on Discord", `${testIDPrefix}-discord`, () => {
    actions.copyText(reportText(report.readableLines, noteField.value));
    actions.openExternal(DISCORD_INVITE_URL);
    outcome.textContent = "Copied. Paste it into your message in the help channel.";
  });
  const dismissButton = makeButton(document, "problem-report__dismiss", "Dismiss", `${testIDPrefix}-dismiss`, init.onDismiss);
  const buttonRow = makeElement(document, "div", "problem-report__actions");
  buttonRow.append(dismissButton, gitHubButton, discordButton, copyButton);
  panel.replaceChildren(
    makeElement(document, "p", "problem-report__heading", init.heading),
    makeElement(document, "p", "problem-report__explanation", "This is the whole report. Astronomical sends nothing itself."),
    reportLines,
    makeElement(document, "p", "problem-report__promise", NEVER_INCLUDED_TEXT),
    noteField,
    buttonRow,
    outcome,
  );
}

/**
 * Shows the newest report waiting for the person, in full, right under the
 * failure banner. A failure to ask the engine hides the card: offering a
 * report is a courtesy, never a blocker.
 */
export class ProblemReportCard {
  private readonly client: ProblemReportClient;
  private readonly actions: ReportActions;
  private readonly cardElement: HTMLElement;
  private shownReportNumber: number | null = null;

  public constructor(init: { client: ProblemReportClient; actions: ReportActions; document: Document; placeAfter: HTMLElement }) {
    this.client = init.client;
    this.actions = init.actions;
    this.cardElement = makeElement(init.document, "aside", "problem-report");
    this.cardElement.dataset.testid = "problem-report";
    this.cardElement.hidden = true;
    init.placeAfter.after(this.cardElement);
  }

  public get element(): HTMLElement {
    return this.cardElement;
  }

  /** Asks the engine for waiting reports and shows the newest. A report
   * already on screen is left alone, so a note being typed is not lost. */
  public async refresh(): Promise<void> {
    try {
      const waitingReports = await this.client.fetchWaitingReports();
      const newestReport = waitingReports[waitingReports.length - 1];
      if (newestReport === undefined) {
        this.hide();
        return;
      }
      if (newestReport.reportNumber !== this.shownReportNumber) {
        this.show(newestReport);
      }
    } catch {
      this.hide();
    }
  }

  private show(waitingReport: WaitingProblemReport): void {
    this.shownReportNumber = waitingReport.reportNumber;
    fillReportPanel(this.cardElement, {
      report: waitingReport,
      heading: "Something went wrong. Want help with it?",
      testIDPrefix: "problem-report",
      actions: this.actions,
      onDismiss: () => void this.dismiss(waitingReport.reportNumber),
    });
    this.cardElement.hidden = false;
  }

  private async dismiss(reportNumber: number): Promise<void> {
    this.hide();
    await this.client.dismissReport(reportNumber);
  }

  private hide(): void {
    this.cardElement.hidden = true;
    this.cardElement.replaceChildren();
    this.shownReportNumber = null;
  }
}
