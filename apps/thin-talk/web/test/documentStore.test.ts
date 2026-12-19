import assert from "node:assert/strict";
import { test } from "node:test";
import { DocumentStore } from "../src/documents/DocumentStore";
import { CanvasDocument } from "../src/documents/CanvasDocument";

function makeStore(): {
  store: DocumentStore;
  saves: Array<{ count: number; immediate: boolean }>;
} {
  let sequence = 0;
  const saves: Array<{ count: number; immediate: boolean }> = [];
  const store = new DocumentStore({
    createIdentifier: () => {
      sequence += 1;
      return `00000000-0000-4000-8000-${String(sequence).padStart(12, "0")}`;
    },
    now: () => `2026-12-17T00:00:0${sequence}.000Z`,
    onDocumentsChanged: (documents, immediate) => saves.push({ count: documents.length, immediate }),
  });
  return { store, saves };
}

test("should_create_and_open_document_in_preview_mode", () => {
  const { store, saves } = makeStore();
  const created = store.createDocument("Project Plan", "# Goals\n\nShip Phase 1.");
  assert.equal(created.version, 1);
  assert.equal(created.lastEditedBy, "assistant");
  const snapshot = store.snapshot();
  assert.equal(snapshot.isOpen, true);
  assert.equal(snapshot.mode, "preview");
  assert.equal(snapshot.activeDocument?.id, created.id);
  assert.deepEqual(saves, [{ count: 1, immediate: true }]);
});

test("should_update_document_with_full_replacement_and_targeted_patch", () => {
  const { store } = makeStore();
  const created = store.createDocument("Draft", "Alpha\nBeta\nGamma");

  const patched = store.updateDocument({ documentID: created.id, oldText: "Beta", newText: "Delta" });
  assert.equal(patched.content, "Alpha\nDelta\nGamma");
  assert.equal(patched.version, 2);

  const replaced = store.updateDocument({ documentID: created.id, title: "Final", content: "Fresh body" });
  assert.equal(replaced.title, "Final");
  assert.equal(replaced.content, "Fresh body");
  assert.equal(replaced.version, 3);
});

test("should_reject_invalid_or_ambiguous_document_updates", () => {
  const { store } = makeStore();
  const created = store.createDocument("Draft", "repeat repeat");

  assert.throws(() => store.updateDocument({ documentID: "missing", content: "x" }), /No document found/);
  assert.throws(() => store.updateDocument({ documentID: created.id }), /Provide content/);
  assert.throws(() => store.updateDocument({ documentID: created.id, content: "a", oldText: "repeat", newText: "b" }), /not both/);
  assert.throws(() => store.updateDocument({ documentID: created.id, oldText: "repeat" }), /both old_text and new_text/);
  assert.throws(() => store.updateDocument({ documentID: created.id, oldText: "", newText: "x" }), /must not be empty/);
  assert.throws(() => store.updateDocument({ documentID: created.id, oldText: "absent", newText: "x" }), /not found/);
  assert.throws(() => store.updateDocument({ documentID: created.id, oldText: "repeat", newText: "x" }), /more than once/);
  const overlapping = store.createDocument("Overlap", "aaa");
  assert.throws(() => store.updateDocument({ documentID: overlapping.id, oldText: "aa", newText: "b" }), /more than once/);
});

test("should_debounce_user_edits_and_flush_only_when_dirty", () => {
  const { store, saves } = makeStore();
  const created = store.createDocument("Notes", "Initial");
  saves.length = 0;

  store.flushEdits();
  assert.equal(saves.length, 0);

  store.editDocumentByUser(created.id, "Initial");
  assert.equal(saves.length, 0);

  const edited = store.editDocumentByUser(created.id, "Edited by person");
  assert.equal(edited?.version, 2);
  assert.equal(edited?.lastEditedBy, "user");
  const editedAgain = store.editDocumentByUser(created.id, "Edited by person again");
  assert.equal(editedAgain?.version, 2);
  assert.deepEqual(saves, [
    { count: 1, immediate: false },
    { count: 1, immediate: false },
  ]);

  store.flushEdits();
  assert.deepEqual(saves, [
    { count: 1, immediate: false },
    { count: 1, immediate: false },
    { count: 1, immediate: true },
  ]);

  store.flushEdits();
  assert.equal(saves.length, 3);

  const nextBurst = store.editDocumentByUser(created.id, "Second burst");
  assert.equal(nextBurst?.version, 3);
});

test("should_handle_rename_negative_and_boundary_cases", () => {
  const { store, saves } = makeStore();
  const created = store.createDocument("Original", "Body");
  saves.length = 0;

  assert.equal(store.renameDocument("missing", "New"), null);
  assert.equal(store.renameDocument(created.id, "  Original  ")?.version, 1);
  assert.equal(saves.length, 0);

  const renamedBlank = store.renameDocument(created.id, "   ");
  assert.equal(renamedBlank?.title, "Untitled document");
  assert.equal(renamedBlank?.version, 2);
  assert.equal(renamedBlank?.revisions.length, 1);
  assert.equal(renamedBlank?.revisions[0]?.title, "Original");
  assert.equal(saves.length, 1);

  // Edge: editing Document B immediately after Document A without blurring must
  // still snapshot Document B's pre-edit revision.
  const firstDoc = store.createDocument("Doc A", "A v1");
  const secondDoc = store.createDocument("Doc B", "B v1");
  store.editDocumentByUser(firstDoc.id, "A v2");
  const editedSecond = store.editDocumentByUser(secondDoc.id, "B v2");
  assert.equal(editedSecond?.version, 2);
  assert.equal(editedSecond?.revisions.length, 1);
  assert.equal(editedSecond?.revisions[0]?.content, "B v1");
});

test("should_reset_state_on_session_load_without_triggering_save", () => {
  const { store, saves } = makeStore();
  store.createDocument("First", "Body");
  saves.length = 0;

  const savedDoc = new CanvasDocument({
    id: "11111111-1111-4111-8111-111111111111",
    title: "Saved",
    content: "Loaded",
    createdAt: "2026-12-17T00:00:00Z",
    updatedAt: "2026-12-17T00:00:00Z",
  });
  store.loadForSession([savedDoc]);
  assert.equal(saves.length, 0);
  assert.equal(store.snapshot().isOpen, false);
  assert.equal(store.snapshot().documents.length, 1);

  assert.equal(store.openDocument("missing"), false);
  assert.equal(store.openLatestDocument(), true);
  assert.equal(store.snapshot().activeDocument?.id, savedDoc.id);

  store.loadForSession([]);
  assert.equal(store.openLatestDocument(), false);
  assert.equal(store.snapshot().isOpen, false);
});

test("should_track_revisions_restore_as_new_version_delete_and_toggle", () => {
  const { store } = makeStore();
  // Toggling an empty conversation opens a blank markdown document in edit mode.
  store.togglePane();
  assert.equal(store.snapshot().isOpen, true);
  assert.equal(store.snapshot().mode, "edit");
  assert.equal(store.snapshot().documents.length, 1);
  const blankID = store.snapshot().activeDocument!.id;

  const first = store.createDocument("Widget", "<h1>One</h1>", "assistant", "html");
  store.updateDocument({ documentID: first.id, content: "<h1>Two</h1>" });
  const afterUpdate = store.findDocument(first.id)!;
  assert.equal(afterUpdate.version, 2);
  assert.equal(afterUpdate.revisions.length, 1);
  assert.equal(afterUpdate.revisions[0]?.content, "<h1>One</h1>");

  const restored = store.restoreRevision(first.id, 1);
  assert.equal(restored?.version, 3);
  assert.equal(restored?.content, "<h1>One</h1>");
  assert.equal(restored?.revisions.length, 2);
  assert.equal(store.restoreRevision(first.id, 99), null);
  assert.equal(store.restoreRevision("missing", 1), null);

  assert.equal(store.deleteDocument("missing"), false);
  assert.equal(store.deleteDocument(first.id), true);
  assert.equal(store.snapshot().activeDocument?.id, blankID);
  assert.equal(store.deleteDocument(blankID), true);
  assert.equal(store.snapshot().isOpen, false);
});
