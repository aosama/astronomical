import { makeElement } from "./AstroDom";
import type { ProblemReportClient, WaitingProblemReport } from "../daemon/ProblemReportClient";
import { fillReportPanel } from "../daemon/ProblemReportCard";
import type { ReportActions } from "../daemon/ProblemReportCard";
import { makeRow, makeSection, rowButton } from "./SettingsRows";

/**
 * The page's "Private on your Mac" group: everything Astronomical itself
 * sends from this Mac, which is nothing about the person or their work, and
 * the way to write up a problem and pass it on by hand.
 *
 * Until 2026-11-30 this group also held a choice about sending problem
 * reports, a daily count and a list of reports sent. Astronomical sends none
 * of those any more, so there is nothing left to choose or to list.
 */
export class SettingsSharing {
  public readonly element: HTMLElement;
  private readonly document: Document;
  private readonly client: ProblemReportClient;
  private readonly actions: ReportActions;
  /** The report the person asked for with Report a problem. */
  private personReport: WaitingProblemReport | null = null;
  private personReportOutcome = "";

  public constructor(document: Document, client: ProblemReportClient, actions: ReportActions) {
    this.document = document;
    this.client = client;
    this.actions = actions;
    this.element = makeSection(document, "Private on your Mac", "settings-sharing");
  }

  /** Redraws the rows. Nothing here depends on the engine answering except
   * starting a report, which says so itself when it cannot. */
  public async refresh(): Promise<void> {
    const document = this.document;
    const rows: HTMLElement[] = [
      makeRow(document, "Chats, files and images", "Stay on this Mac", null),
      makeRow(document, "Model downloads", "Fetched only when you choose one", null),
      makeRow(document, "Updates", "The app checks for a new version of itself", null),
      makeRow(document, "Problem reports", this.mutedText("Never sent by Astronomical. You can copy one or post it yourself."), null),
      this.personReport === null ? this.reportProblemRow() : this.personReportPanel(this.personReport),
    ];
    this.element.replaceChildren(this.element.firstElementChild ?? "", ...rows);
  }

  private mutedText(text: string): HTMLElement {
    return makeElement(this.document, "span", "settings__row-value--muted", text);
  }

  private reportProblemRow(): HTMLElement {
    const detail = this.mutedText(this.personReportOutcome || "Something slow, wrong or confusing? Write it up and post it where the developers will see it.");
    detail.dataset.testid = "settings-report-problem-detail";
    return makeRow(this.document, "Report a problem", detail, rowButton(this.document, "settings-report-problem", "Write a report", () => void this.startReport()));
  }

  /** Starts a report the person asked for, from "Write a report" here or
   * from "Report a problem" in the sidebar's corner menu, and brings it into
   * view, since the group sits below the fold. */
  public async startReport(): Promise<void> {
    this.personReport = await this.client.startPersonReport().catch(() => null);
    this.personReportOutcome = this.personReport === null ? "A report can't be started right now." : "";
    await this.refresh();
    const reportPanel = this.element.querySelector<HTMLElement>('[data-testid="settings-person-report"]');
    reportPanel?.scrollIntoView?.({ block: "center" });
    // The person came here to say what happened: the caret waits in the note.
    reportPanel?.querySelector<HTMLElement>("textarea")?.focus({ preventScroll: true });
  }

  /** Lets go of a report the person started and walked away from. Settings
   * calls this as it closes: left waiting in the engine, the report would
   * later appear under the chat as if something had just gone wrong. */
  public async discardReport(): Promise<void> {
    const abandonedReport = this.personReport;
    if (abandonedReport === null) {
      return;
    }
    this.personReport = null;
    this.personReportOutcome = "";
    await this.client.dismissReport(abandonedReport.reportNumber);
  }

  /** The report the person asked for: every line, their own words, and the
   * same ways to pass it on as the card under a failure. */
  private personReportPanel(personReport: WaitingProblemReport): HTMLElement {
    const panel = makeElement(this.document, "div", "settings__person-report");
    panel.dataset.testid = "settings-person-report";
    fillReportPanel(panel, {
      report: personReport,
      heading: "Tell the developers what happened",
      testIDPrefix: "settings-person-report",
      actions: this.actions,
      onDismiss: () => void this.closePersonReport(personReport),
    });
    return panel;
  }

  private async closePersonReport(personReport: WaitingProblemReport): Promise<void> {
    this.personReport = null;
    this.personReportOutcome = "";
    await this.client.dismissReport(personReport.reportNumber);
    await this.refresh();
  }
}
