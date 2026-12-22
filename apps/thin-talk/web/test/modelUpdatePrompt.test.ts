import assert from "node:assert/strict";
import { test } from "node:test";
import { IDLE_DOWNLOAD_STATUS } from "../src/daemon/LibraryDownloadStatus";
import type { LibraryDownloadStatus } from "../src/daemon/LibraryDownloadStatus";
import { ModelUpdatePrompt } from "../src/models/ModelUpdatePrompt";
import type { ModelUpdateDialogClient } from "../src/models/ModelUpdatePrompt";
import {
  ModelUpdateRefusal,
  formatBinaryGigabytes,
  parseModelUpdatesResponse,
} from "../src/models/ModelUpdateTypes";
import type {
  ApplyModelUpdateResult,
  AvailableModelUpdate,
  DeferModelUpdateResult,
  ModelUpdatesResponse,
} from "../src/models/ModelUpdateTypes";
import { installDom, waitFor } from "./support/dom";

const FOUR_HOURS_MILLIS = 4 * 60 * 60 * 1_000;

function sampleUpdate(overrides: Partial<AvailableModelUpdate> = {}): AvailableModelUpdate {
  return {
    huggingfaceID: "ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
    modelID: "Ternary-Bonsai-2-2B-ANE",
    installedRevision: "1111111111111111111111111111111111111111",
    availableRevision: "2222222222222222222222222222222222222222",
    source: "hugging_face",
    approximateSizeBytes: 2_813_203_579,
    replacesExistingInPlace: true,
    destinationDirectory: "/models/ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
    reminderDeferredUntilUnixMillis: null,
    downloadState: null,
    ...overrides,
  };
}

class ScriptedModelUpdateClient implements ModelUpdateDialogClient {
  public updates: AvailableModelUpdate[] = [];
  public checkedUpdates: AvailableModelUpdate[] | null = null;
  public appliedRequests: Array<{ huggingfaceID: string; revision: string }> = [];
  public deferredRequests: Array<{ huggingfaceID: string; revision: string }> = [];
  public applyRefusal: ModelUpdateRefusal | null = null;
  public downloadStatuses: LibraryDownloadStatus[] = [IDLE_DOWNLOAD_STATUS];
  public nowMillis = 1_700_000_000_000;
  private pollIndex = 0;

  public async fetchModelUpdates(): Promise<ModelUpdatesResponse> {
    return { updates: [...this.updates], lastCheckedAtUnixMillis: this.nowMillis };
  }

  public async checkModelUpdates(): Promise<ModelUpdatesResponse> {
    const updates = this.checkedUpdates ?? this.updates;
    return { updates: [...updates], lastCheckedAtUnixMillis: this.nowMillis };
  }

  public async applyModelUpdate(huggingfaceID: string, revision: string): Promise<ApplyModelUpdateResult> {
    this.appliedRequests.push({ huggingfaceID, revision });
    if (this.applyRefusal !== null) {
      throw this.applyRefusal;
    }
    return { status: "starting", huggingfaceID, revision };
  }

  public async deferModelUpdate(huggingfaceID: string, revision: string): Promise<DeferModelUpdateResult> {
    this.deferredRequests.push({ huggingfaceID, revision });
    const remindAfterUnixMillis = this.nowMillis + FOUR_HOURS_MILLIS;
    this.updates = this.updates.map((update) =>
      update.huggingfaceID === huggingfaceID && update.availableRevision === revision
        ? { ...update, reminderDeferredUntilUnixMillis: remindAfterUnixMillis }
        : update,
    );
    return { deferred: true, huggingfaceID, revision, remindAfterUnixMillis };
  }

  public async fetchLibraryDownloadStatus(): Promise<LibraryDownloadStatus> {
    const index = Math.min(this.pollIndex, this.downloadStatuses.length - 1);
    this.pollIndex += 1;
    return this.downloadStatuses[index] ?? IDLE_DOWNLOAD_STATUS;
  }
}

function mountDialog(): HTMLDialogElement {
  installDom();
  const dialog = document.querySelector<HTMLDialogElement>("#model-update-dialog");
  assert.ok(dialog !== null, "index.html must contain #model-update-dialog");
  return dialog;
}

test("should_format_binary_gigabytes_and_parse_model_updates_payload", () => {
  assert.equal(formatBinaryGigabytes(2_813_203_579), "2.62 GB");
  assert.equal(formatBinaryGigabytes(0), "0.00 GB");
  assert.deepEqual(parseModelUpdatesResponse("not json"), { updates: [], lastCheckedAtUnixMillis: null });

  const parsed = parseModelUpdatesResponse(
    JSON.stringify({
      last_checked_at_unix_millis: 12345,
      updates: [
        {
          huggingface_id: "ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
          model_id: "Ternary-Bonsai-2-2B-ANE",
          installed_revision: "1111111111111111111111111111111111111111",
          available_revision: "2222222222222222222222222222222222222222",
          source: "hugging_face",
          approximate_size_bytes: 2_813_203_579,
          replaces_existing_in_place: true,
          destination_directory: "/models/ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
          reminder_deferred_until_unix_millis: 99999,
          download_state: null,
        },
        { bad: "entry" },
      ],
    }),
  );
  assert.equal(parsed.updates.length, 1);
  assert.equal(parsed.updates[0]?.modelID, "Ternary-Bonsai-2-2B-ANE");
  assert.equal(parsed.updates[0]?.replacesExistingInPlace, true);
  assert.equal(parsed.updates[0]?.reminderDeferredUntilUnixMillis, 99999);
  assert.equal(parsed.lastCheckedAtUnixMillis, 12345);
});

test("should_offer_only_download_or_not_now_and_download_in_app_even_for_shared_folders", async () => {
  const dialog = mountDialog();
  const client = new ScriptedModelUpdateClient();
  client.updates = [sampleUpdate({ replacesExistingInPlace: false })];
  client.downloadStatuses = [
    {
      state: "downloading",
      huggingfaceID: "ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
      bytesCompleted: 1_073_741_824,
      bytesTotal: 2_147_483_648,
      errorCode: null,
      waitingHuggingfaceIDs: [],
    },
    IDLE_DOWNLOAD_STATUS,
  ];
  let refreshedCount = 0;
  const prompt = new ModelUpdatePrompt({
    dialogElement: dialog,
    client,
    onModelUpdated: () => {
      refreshedCount += 1;
    },
    progressPollIntervalMillis: 5,
    reminderCheckIntervalMillis: 0,
    nowUnixMillis: () => client.nowMillis,
  });

  await prompt.checkAndPromptIfIdle();
  assert.equal(prompt.isOpen(), true);
  assert.equal(dialog.getAttribute("aria-labelledby"), "model-update-dialog-title");
  assert.match(dialog.textContent ?? "", /usually better than the existing copy/i);
  assert.match(dialog.textContent ?? "", /2\.62 GB/);
  assert.match(dialog.textContent ?? "", /1111111 → 2222222/);

  const buttons = Array.from(dialog.querySelectorAll("button")).map((button) => button.textContent);
  assert.deepEqual(buttons, ["Not now", "Download"]);
  assert.equal(dialog.querySelector('[data-testid="model-update-skip"]'), null);
  assert.equal(dialog.querySelector('[data-testid="model-update-open-hf"]'), null);

  const downloadButton = dialog.querySelector<HTMLButtonElement>('[data-testid="model-update-apply"]');
  assert.ok(downloadButton !== null);
  downloadButton.click();

  await waitFor(() => refreshedCount === 1, "model update completion and model refresh");
  assert.equal(client.appliedRequests.length, 1);
  assert.equal(client.appliedRequests[0]?.revision, "2222222222222222222222222222222222222222");
  assert.match(dialog.textContent ?? "", /Model updated/);

  const doneButton = dialog.querySelector<HTMLButtonElement>('[data-testid="model-update-done"]');
  assert.ok(doneButton !== null);
  doneButton.click();
  assert.equal(prompt.isOpen(), false);
  assert.equal(dialog.returnValue, "");
  prompt.dispose();
});

test("should_snooze_on_not_now_and_ask_again_repeatedly_when_cooldown_expires", async () => {
  const dialog = mountDialog();
  const client = new ScriptedModelUpdateClient();
  client.updates = [sampleUpdate()];
  const prompt = new ModelUpdatePrompt({
    dialogElement: dialog,
    client,
    onModelUpdated: () => undefined,
    reminderCheckIntervalMillis: 0,
    nowUnixMillis: () => client.nowMillis,
  });

  // First ask -> user chooses "Not now".
  await prompt.checkAndPromptIfIdle();
  assert.equal(prompt.isOpen(), true);
  dialog.querySelector<HTMLButtonElement>('[data-testid="model-update-not-now"]')?.click();
  assert.equal(prompt.isOpen(), false);
  await waitFor(() => client.deferredRequests.length === 1, "first deferral POST");

  // During the 4-hour cooldown window, background checks stay quiet.
  client.nowMillis += 60 * 60 * 1_000;
  await prompt.checkAndPromptIfIdle();
  assert.equal(prompt.isOpen(), false);

  // After the cooldown elapses, the popup asks again.
  client.nowMillis += 3 * 60 * 60 * 1_000;
  await prompt.checkAndPromptIfIdle();
  assert.equal(prompt.isOpen(), true);

  // User chooses "Not now" a second time -> snoozes again, then asks again later.
  dialog.querySelector<HTMLButtonElement>('[data-testid="model-update-not-now"]')?.click();
  assert.equal(prompt.isOpen(), false);
  await waitFor(() => client.deferredRequests.length === 2, "second deferral POST");

  client.nowMillis += 2 * 60 * 60 * 1_000;
  await prompt.checkAndPromptIfIdle();
  assert.equal(prompt.isOpen(), false);

  client.nowMillis += 2 * 60 * 60 * 1_000;
  await prompt.checkAndPromptIfIdle();
  assert.equal(prompt.isOpen(), true);

  prompt.dispose();
});

test("should_never_interrupt_another_open_overlay_and_still_open_manually_during_snooze", async () => {
  const dialog = mountDialog();
  const client = new ScriptedModelUpdateClient();
  client.updates = [sampleUpdate({ reminderDeferredUntilUnixMillis: client.nowMillis + FOUR_HOURS_MILLIS })];
  let overlayOpen = true;
  const prompt = new ModelUpdatePrompt({
    dialogElement: dialog,
    client,
    onModelUpdated: () => undefined,
    isAnotherOverlayOpen: () => overlayOpen,
    reminderCheckIntervalMillis: 0,
    nowUnixMillis: () => client.nowMillis,
  });

  await prompt.checkAndPromptIfIdle();
  assert.equal(prompt.isOpen(), false, "must stay closed while overlay is visible or snoozed");

  overlayOpen = false;
  await prompt.openFromHost();
  assert.equal(prompt.isOpen(), true, "explicit open from Menu Bar must always open the prompt");
  assert.ok(dialog.querySelector('[data-testid="model-update-apply"]') !== null);
  prompt.dispose();
});

test("should_display_inline_error_when_daemon_refuses_apply_and_support_manual_check_when_empty", async () => {
  const dialog = mountDialog();
  const client = new ScriptedModelUpdateClient();
  client.updates = [];
  client.checkedUpdates = [sampleUpdate()];
  client.applyRefusal = new ModelUpdateRefusal("library_busy", "Another model download is running.");
  const prompt = new ModelUpdatePrompt({
    dialogElement: dialog,
    client,
    onModelUpdated: () => undefined,
    reminderCheckIntervalMillis: 0,
    nowUnixMillis: () => client.nowMillis,
  });

  await prompt.openFromHost();
  assert.equal(prompt.isOpen(), true);
  assert.match(dialog.textContent ?? "", /No pending model updates/i);

  dialog.querySelector<HTMLButtonElement>('[data-testid="model-update-check-now"]')?.click();
  await waitFor(
    () => dialog.querySelector('[data-testid="model-update-apply"]') !== null,
    "manual check to reveal available update",
  );

  dialog.querySelector<HTMLButtonElement>('[data-testid="model-update-apply"]')?.click();
  await waitFor(
    () => (dialog.textContent ?? "").includes("Another model download is already running"),
    "inline library_busy refusal error",
  );
  assert.equal(prompt.isOpen(), true);
  prompt.dispose();
});

test("should_defer_on_escape_cancel_and_render_per_card_download_buttons_for_multiple_updates", async () => {
  const dialog = mountDialog();
  const client = new ScriptedModelUpdateClient();
  client.updates = [
    sampleUpdate(),
    sampleUpdate({
      huggingfaceID: "acme/second-model",
      modelID: "second-model",
      availableRevision: "3333333333333333333333333333333333333333",
    }),
  ];
  const prompt = new ModelUpdatePrompt({
    dialogElement: dialog,
    client,
    onModelUpdated: () => undefined,
    reminderCheckIntervalMillis: 0,
    nowUnixMillis: () => client.nowMillis,
  });

  await prompt.checkAndPromptIfIdle();
  assert.equal(prompt.isOpen(), true);
  const downloadButtons = dialog.querySelectorAll('[data-testid="model-update-apply"]');
  assert.equal(downloadButtons.length, 2, "each card should offer a Download button");
  assert.equal(dialog.querySelectorAll('[data-testid="model-update-not-now"]').length, 1);

  dialog.dispatchEvent(new Event("cancel"));
  dialog.removeAttribute("open");
  dialog.dispatchEvent(new Event("close"));
  await waitFor(() => client.deferredRequests.length === 2, "Esc cancel should defer all visible updates");
  prompt.dispose();
});
