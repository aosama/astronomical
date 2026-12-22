import assert from "node:assert/strict";
import { test } from "node:test";
import { TranscriptPersona } from "../src/transcript/TranscriptPersona";
import { type AstroPresentationTargets, applyAstroPresentation } from "../src/astro/AstroPresentation";

/** What a presentation did to the window, recorded by plain stand-ins. */
interface PresentedWindow {
  rootClasses: Set<string>;
  placeholder: string;
  assistantName: string | null;
}

function present(persona: TranscriptPersona): PresentedWindow {
  const presentedWindow: PresentedWindow = { rootClasses: new Set(), placeholder: "", assistantName: null };
  const targets = {
    appRoot: {
      classList: {
        toggle: (className: string, isOn: boolean) => {
          if (isOn) {
            presentedWindow.rootClasses.add(className);
          } else {
            presentedWindow.rootClasses.delete(className);
          }
        },
      },
    },
    transcript: { setPersona: () => undefined },
    pictureModelGuidance: { setAstroShown: () => undefined },
    composer: {
      markupIdlePlaceholder: "Message",
      setIdlePlaceholder: (placeholder: string) => {
        presentedWindow.placeholder = placeholder;
      },
      setAssistantName: (assistantName: string | null) => {
        presentedWindow.assistantName = assistantName;
      },
    },
  } as unknown as AstroPresentationTargets;
  applyAstroPresentation(targets, persona);
  return presentedWindow;
}

test("should_dress_the_helper_conversation_as_ground_control_and_mark_it_for_the_hidden_picker", () => {
  const helperWindow = present(new TranscriptPersona({ isAstroShown: true, nickname: "Maya", helperName: "Ground Control" }));
  assert.equal(helperWindow.placeholder, "Ask Ground Control about Astronomical");
  assert.equal(helperWindow.assistantName, "Ground Control");
  assert.equal(helperWindow.rootClasses.has("app--helper"), true);
});

test("should_leave_astros_conversations_unmarked", () => {
  const astroWindow = present(new TranscriptPersona({ isAstroShown: true, nickname: "Maya" }));
  assert.equal(astroWindow.assistantName, "Astro");
  assert.equal(astroWindow.rootClasses.has("app--helper"), false);
  assert.equal(astroWindow.rootClasses.has("app--astro"), true);
});

test("should_show_the_plain_page_with_no_helper_mark_when_astro_is_off", () => {
  const plainWindow = present(new TranscriptPersona({ isAstroShown: false, nickname: "" }));
  assert.equal(plainWindow.placeholder, "Message");
  assert.equal(plainWindow.assistantName, null);
  assert.equal(plainWindow.rootClasses.size, 0);
});
