import { AstronomicalGuideClient, type GuideFile } from "../../src/groundcontrol/AstronomicalGuideClient";
import { DAEMON_BASE_URL } from "./scriptedChatFetch";

/** A small guide: its index and one reference file. */
export const GUIDE_FILES: GuideFile[] = [
  { path: "SKILL.md", text: "Index: troubleshooting is in references/troubleshooting.md." },
  { path: "references/troubleshooting.md", text: "When replies are slow, check the memory limit." },
];

/** A guide client reading from a scripted engine; `answers` is consumed one a
 * request, and the count of requests is kept so caching can be checked. */
export function scriptedGuide(answers: Array<Response | Error>): { guide: AstronomicalGuideClient; requestedURLs: string[] } {
  const requestedURLs: string[] = [];
  const guide = new AstronomicalGuideClient({
    daemonBaseURL: DAEMON_BASE_URL,
    fetchFunction: async (requestedURL) => {
      requestedURLs.push(requestedURL);
      const answer = answers.shift() ?? new Error("no scripted answer left");
      if (answer instanceof Error) {
        throw answer;
      }
      return answer;
    },
  });
  return { guide, requestedURLs };
}


export function guideAnswer(): Response {
  return new Response(JSON.stringify({ files: GUIDE_FILES }), { status: 200 });
}
