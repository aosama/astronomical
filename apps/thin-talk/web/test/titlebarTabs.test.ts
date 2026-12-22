import assert from "node:assert/strict";
import { test } from "node:test";
import { AppConfig } from "../src/boot/AppConfig";
import { HostCommandRouter } from "../src/bridge/HostCommandRouter";
import { TitlebarInteractiveRegionsObserver, collectTitlebarInteractiveRegions } from "../src/boot/TitlebarInteractiveRegions";
import type { TitlebarInteractiveRect } from "../src/boot/TitlebarInteractiveRegions";
import { WindowChrome, validToolbarTrailingInset } from "../src/boot/WindowChrome";
import { installDom } from "./support/dom";

function mockRect(element: HTMLElement, rect: { left: number; top: number; width: number; height: number }): void {
  const domRect = {
    x: rect.left,
    y: rect.top,
    left: rect.left,
    top: rect.top,
    width: rect.width,
    height: rect.height,
    right: rect.left + rect.width,
    bottom: rect.top + rect.height,
    toJSON: () => ({}),
  } as DOMRect;
  element.getBoundingClientRect = () => domRect;
}

function buildCanvasTabsFixture(): {
  appRoot: HTMLElement;
  canvasPane: HTMLElement;
  tabList: HTMLElement;
  switcherWrap: HTMLElement;
} {
  installDom();
  const appRoot = document.getElementById("app") as HTMLElement;
  const canvasPane = document.getElementById("canvas-pane") as HTMLElement;
  canvasPane.hidden = false;
  canvasPane.innerHTML =
    `<div class="canvas-pane__resize-handle"></div>` +
    `<header class="canvas-pane__header"><div class="canvas-pane__tabs-bar">` +
    `<div id="canvas-doc-tabs" class="canvas-pane__tablist">` +
    `<button class="canvas-pane__tab" id="tab-1">Story</button>` +
    `<button class="canvas-pane__tab" id="tab-2">Notes</button>` +
    `</div>` +
    `<button id="canvas-doc-new" class="canvas-pane__tab-action">+</button>` +
    `<span class="canvas-pane__switcher-wrap" hidden></span>` +
    `<button id="canvas-doc-close" class="canvas-pane__tab-action">×</button>` +
    `</div></header>`;

  mockRect(canvasPane.querySelector(".canvas-pane__resize-handle") as HTMLElement, { left: 596, top: 0, width: 8, height: 700 });
  const tabList = document.getElementById("canvas-doc-tabs") as HTMLElement;
  mockRect(tabList, { left: 612, top: 9, width: 240, height: 34 });
  mockRect(document.getElementById("tab-1") as HTMLElement, { left: 612, top: 9, width: 120, height: 34 });
  // Second tab overflows past tabList.right (852) to verify horizontal clipping.
  mockRect(document.getElementById("tab-2") as HTMLElement, { left: 738, top: 9, width: 160, height: 34 });
  mockRect(document.getElementById("canvas-doc-new") as HTMLElement, { left: 858, top: 10, width: 32, height: 32 });
  const switcherWrap = canvasPane.querySelector(".canvas-pane__switcher-wrap") as HTMLElement;
  mockRect(switcherWrap, { left: 896, top: 10, width: 28, height: 32 });
  mockRect(document.getElementById("canvas-doc-close") as HTMLElement, { left: 950, top: 10, width: 32, height: 32 });
  return { appRoot, canvasPane, tabList, switcherWrap };
}

test("should_validate_and_apply_toolbar_trailing_inset_through_config_chrome_and_host_command", () => {
  assert.equal(validToolbarTrailingInset(0), 0);
  assert.equal(validToolbarTrailingInset(144), 144);
  assert.equal(validToolbarTrailingInset(640), 640);
  for (const invalidValue of [-1, 641, Number.NaN, Number.POSITIVE_INFINITY, "144", null, undefined]) {
    assert.equal(validToolbarTrailingInset(invalidValue), null);
  }

  const parsed = AppConfig.fromWindow({
    daemonBaseURL: "http://127.0.0.1:6733",
    expectedChannel: "development",
    expectedStateDirectory: "/tmp/dev",
    titlebarInset: 52,
    toolbarTrailingInset: 144,
  });
  assert.equal(parsed.titlebarInset, 52);
  assert.equal(parsed.toolbarTrailingInset, 144);
  assert.throws(
    () =>
      AppConfig.fromWindow({
        daemonBaseURL: "http://127.0.0.1:6733",
        expectedChannel: "development",
        expectedStateDirectory: "/tmp/dev",
        toolbarTrailingInset: -5,
      }),
    /trailing inset/,
  );

  installDom();
  const appRoot = document.getElementById("app") as HTMLElement;
  const chrome = new WindowChrome(appRoot);
  const router = new HostCommandRouter({
    newChat: () => undefined,
    toggleSidebar: () => undefined,
    stopGenerating: () => undefined,
    copyLastAnswer: () => undefined,
    deleteConversation: () => undefined,
    exportConversation: () => undefined,
    focusComposer: () => undefined,
    openSettings: () => undefined,
    toggleAstro: () => undefined,
    fillDraft: () => undefined,
    selectChatModel: () => undefined,
    setTitlebarInset: (inset, trailing) => chrome.applyTitlebarInset(inset, trailing),
  });

  assert.equal(router.run({ name: "setTitlebarInset", points: 52, trailingPoints: 144 }), true);
  assert.equal(appRoot.style.getPropertyValue("--titlebar-inset"), "52px");
  assert.equal(appRoot.style.getPropertyValue("--toolbar-trailing-inset"), "144px");
  assert.equal(router.run({ name: "setTitlebarInset", points: 52, trailingPoints: -1 }), false);
  // Entering full screen (0 inset) resets trailing inset to 0px automatically.
  assert.equal(router.run({ name: "setTitlebarInset", points: 0 }), true);
  assert.equal(appRoot.style.getPropertyValue("--toolbar-trailing-inset"), "0px");
  assert.equal(appRoot.classList.contains("app--native-titlebar"), false);
});

test("should_collect_clipped_canvas_tab_rects_for_titlebar_pass_through_and_clear_when_hidden_or_obstructed", () => {
  const { appRoot, canvasPane, switcherWrap } = buildCanvasTabsFixture();
  const chrome = new WindowChrome(appRoot);

  // Without native titlebar inset, no pass-through rects are reported.
  assert.deepEqual(collectTitlebarInteractiveRegions(document), []);

  chrome.applyTitlebarInset(52, 144);
  const activeRects = collectTitlebarInteractiveRegions(document);
  assert.deepEqual(activeRects, [
    { x: 612, y: 9, width: 240, height: 34 },
    { x: 858, y: 10, width: 32, height: 32 },
    { x: 950, y: 10, width: 32, height: 32 },
    { x: 596, y: 0, width: 8, height: 52 },
  ]);

  // Un-hiding the overflow switcher adds its rect cleanly.
  switcherWrap.hidden = false;
  assert.equal(collectTitlebarInteractiveRegions(document).length, 5);

  // Opening Settings or Export clears pass-through rects so overlays stay draggable at top.
  const settings = document.getElementById("settings") as HTMLElement;
  settings.hidden = false;
  assert.deepEqual(collectTitlebarInteractiveRegions(document), []);
  settings.hidden = true;

  const updateDialog = document.getElementById("model-update-dialog") as HTMLElement;
  updateDialog.setAttribute("open", "");
  assert.deepEqual(collectTitlebarInteractiveRegions(document), []);
  updateDialog.removeAttribute("open");

  canvasPane.hidden = true;
  assert.deepEqual(collectTitlebarInteractiveRegions(document), []);
});

test("should_deduplicate_and_publish_titlebar_interactive_regions_through_observer", () => {
  const { appRoot, canvasPane } = buildCanvasTabsFixture();
  new WindowChrome(appRoot).applyTitlebarInset(52, 144);
  const publishedBatches: Array<readonly TitlebarInteractiveRect[]> = [];
  const observer = new TitlebarInteractiveRegionsObserver(document, window, (rects) => publishedBatches.push(rects));

  observer.start();
  assert.equal(publishedBatches.length, 1);
  assert.equal(publishedBatches[0]?.length, 4);

  // Calling refreshNow with identical geometry does not post duplicate messages.
  observer.refreshNow();
  assert.equal(publishedBatches.length, 1);

  // Hiding the canvas pane publishes an empty array so Swift restores full-width dragging.
  canvasPane.hidden = true;
  observer.refreshNow();
  assert.equal(publishedBatches.length, 2);
  assert.deepEqual(publishedBatches[1], []);

  observer.dispose();
});
