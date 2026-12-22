import type { AppConfig } from "./AppConfig";
import type { ChatController } from "../chat/ChatController";
import { ChatRole } from "../chat/ChatRole";
import type { HostChannel } from "../bridge/HostChannel";
import { CommunityInviteCard, replyJustFinished } from "../sidebar/CommunityInviteCard";
import { DISCORD_INVITE_URL, HELP_URL } from "../daemon/ProjectLinks";
import { ProblemReportCard } from "../daemon/ProblemReportCard";
import type { ReportActions } from "../daemon/ProblemReportCard";
import { ProblemReportClient } from "../daemon/ProblemReportClient";
import { SidebarCornerMenu } from "../sidebar/SidebarCornerMenu";
import type { AstroCompanion } from "../astro/AstroCompanion";

/** Ground Control's conversation: follows the window in and out of it, and
 * returns what "Chat for setup help" does. */
export function wireGroundControl(
  controller: ChatController,
  astro: AstroCompanion,
  composerField: HTMLTextAreaElement,
): () => void {
  let savedConversationIDs: readonly string[] = [];
  let activeConversationID: string | null = null;
  controller.subscribe((publishedState) => {
    savedConversationIDs = publishedState.sessions.map((session) => session.id);
    activeConversationID = publishedState.activeSessionID;
    astro.showHelperConversation(activeConversationID !== null && activeConversationID === astro.groundControlConversationID);
  });
  const openHelperConversation = async (): Promise<void> => {
    const helperConversationID = astro.groundControlConversationID;
    if (helperConversationID !== "" && (helperConversationID === activeConversationID || savedConversationIDs.includes(helperConversationID))) {
      await controller.openSession(helperConversationID);
    } else {
      await controller.newChat();
      if (activeConversationID !== null) {
        astro.rememberGroundControlConversation(activeConversationID);
        astro.showHelperConversation(true);
      }
    }
    composerField.focus();
  };
  return () => void openHelperConversation();
}

/** The sidebar's bottom-left corner: the person's name and the menu of
 * Settings, models, the community, reporting a problem and help. */
export function wireSidebarCorner(
  sidebar: HTMLElement,
  astro: AstroCompanion,
  host: HostChannel,
  openModelsPage: () => void,
  askGroundControl: () => void,
): void {
  const openExternal = (address: string): void => host.postAction("openExternal", "", address);
  const corner = new SidebarCornerMenu({
    document,
    actions: {
      openSettings: () => astro.openSettings(),
      openModelsPage,
      askGroundControl,
      openCommunity: () => openExternal(DISCORD_INVITE_URL),
      reportProblem: () => astro.openProblemReport(),
      openHelp: () => openExternal(HELP_URL),
    },
  });
  sidebar.append(corner.element);
  astro.onNameChange((nickname) => corner.showName(nickname));
}

/** Copying and opening a page are done by the Mac app, on this Mac. */
export function reportActionsFor(host: HostChannel): ReportActions {
  return {
    copyText: (copiedText) => host.postAction("copy", "", copiedText),
    openExternal: (address) => host.postAction("openExternal", "", address),
  };
}

/** Offers a problem report when a failure is shown and the one-time community
 * invitation after the first finished reply. */
export function wireProblemReports(
  controller: ChatController,
  config: AppConfig,
  host: HostChannel,
  astro: AstroCompanion,
  failureBanner: HTMLElement,
): void {
  const reportActions = reportActionsFor(host);
  const problemReportCard = new ProblemReportCard({
    client: new ProblemReportClient({ daemonBaseURL: config.daemonBaseURL }),
    actions: reportActions,
    document,
    placeAfter: failureBanner,
  });
  const communityInviteCard = new CommunityInviteCard({
    document,
    placeAfter: problemReportCard.element,
    openExternal: reportActions.openExternal,
    hasAnswered: () => astro.hasAnsweredCommunityInvite,
    recordAnswered: () => astro.recordCommunityInviteAnswered(),
    isCrowded: () => !problemReportCard.element.hidden,
  });
  let isFailureShown = false;
  let wasStreaming = false;
  controller.subscribe((publishedState) => {
    const isFailureShownNow = publishedState.composer.failure !== null;
    if (isFailureShownNow && !isFailureShown) {
      void problemReportCard.refresh();
    }
    isFailureShown = isFailureShownNow;
    const isStreamingNow = publishedState.composer.isStreaming;
    const newestMessage = publishedState.transcript.messages[publishedState.transcript.messages.length - 1];
    const newestIsWrittenReply = newestMessage?.role === ChatRole.ASSISTANT && newestMessage.markdown.trim() !== "";
    if (replyJustFinished(wasStreaming, { isStreaming: isStreamingNow, isFailureShown: isFailureShownNow, newestIsWrittenReply })) {
      communityInviteCard.replyFinished();
    }
    wasStreaming = isStreamingNow;
  });
  window.addEventListener("focus", () => void problemReportCard.refresh());
  void problemReportCard.refresh();
}
