import assert from "node:assert/strict";
import { test } from "node:test";
import { DocumentStore } from "../src/documents/DocumentStore";
import {
  CREATE_DOCUMENT_TOOL_NAME,
  DELETE_DOCUMENT_TOOL_NAME,
  LIST_DOCUMENTS_TOOL_NAME,
  READ_DOCUMENT_TOOL_NAME,
  UPDATE_DOCUMENT_TOOL_NAME,
  documentTools,
} from "../src/documents/DocumentTools";
import type { ConversationTool, ToolOutput } from "../src/agent/ConversationTool";
import { astroInstructions } from "../src/astro/AstroRole";

const CONTEXT = { conversationID: "conv-1", modelID: "test-model" };

function toolByName(tools: readonly ConversationTool[], name: string): ConversationTool {
  const found = tools.find((candidate) => candidate.name === name);
  assert.ok(found, `expected tool ${name}`);
  return found;
}

test("should_create_list_read_and_update_documents_via_tools", async () => {
  const store = new DocumentStore({
    createIdentifier: () => "22222222-2222-4222-8222-222222222222",
    now: () => "2026-12-17T00:00:00.000Z",
  });
  const tools = documentTools(store);
  const signal = new AbortController().signal;

  const listTool = toolByName(tools, LIST_DOCUMENTS_TOOL_NAME);
  assert.match(String(await listTool.execute({}, signal, CONTEXT)), /no documents yet/i);

  const createTool = toolByName(tools, CREATE_DOCUMENT_TOOL_NAME);
  const createdOutput = (await createTool.execute({ title: "Essay", content: "One two three" }, signal, CONTEXT)) as ToolOutput;
  assert.equal(createdOutput.documentID, "22222222-2222-4222-8222-222222222222");
  assert.equal(createdOutput.documentTitle, "Essay");
  assert.match(createdOutput.text, /3 words/);

  const updateTool = toolByName(tools, UPDATE_DOCUMENT_TOOL_NAME);
  const updatedOutput = (await updateTool.execute(
    { document_id: "22222222-2222-4222-8222-222222222222", old_text: "two", new_text: "TWO" },
    signal,
    CONTEXT,
  )) as ToolOutput;
  assert.match(updatedOutput.text, /version 2/);

  const titleOnlyOutput = (await updateTool.execute(
    { document_id: "22222222-2222-4222-8222-222222222222", title: "Revised Essay" },
    signal,
    CONTEXT,
  )) as ToolOutput;
  assert.equal(titleOnlyOutput.documentTitle, "Revised Essay");
  assert.match(titleOnlyOutput.text, /version 3/);

  store.editDocumentByUser("22222222-2222-4222-8222-222222222222", "User edited");
  const readTool = toolByName(tools, READ_DOCUMENT_TOOL_NAME);
  const readText = String(await readTool.execute({ document_id: "22222222-2222-4222-8222-222222222222" }, signal, CONTEXT));
  assert.match(readText, /last edited by the user/);
  assert.match(readText, /User edited/);

  const listText = String(await listTool.execute({}, signal, CONTEXT));
  assert.match(listText, /Revised Essay/);
  assert.match(listText, /version 4/);

  const deleteTool = toolByName(tools, DELETE_DOCUMENT_TOOL_NAME);
  await assert.rejects(() => deleteTool.execute({}, signal, CONTEXT), /document_id.*all: true/);
  await assert.rejects(() => deleteTool.execute({ document_id: "22222222-2222-4222-8222-222222222222", all: true }, signal, CONTEXT), /not both/);
  await assert.rejects(() => deleteTool.execute({ all: "yes" }, signal, CONTEXT), /boolean/);
  await assert.rejects(() => deleteTool.execute({ all: false }, signal, CONTEXT), /document_id.*all: true/);
  await assert.rejects(() => deleteTool.execute({ all: "False" }, signal, CONTEXT), /document_id.*all: true/);
  await assert.rejects(() => deleteTool.execute({ document_id: "missing" }, signal, CONTEXT), /No document found/);
  assert.match(String(await deleteTool.execute({ document_id: "22222222-2222-4222-8222-222222222222" }, signal, CONTEXT)), /Deleted "Revised Essay"/);
  assert.equal(store.listDocuments().length, 0);

  store.createDocument("One", "a");
  assert.match(String(await deleteTool.execute({ all: "True" }, signal, CONTEXT)), /Deleted all 1 document/);
  assert.match(String(await deleteTool.execute({ all: true }, signal, CONTEXT)), /already has no documents/);
});

test("should_reject_invalid_arguments_unknown_ids_and_aborted_signals", async () => {
  const store = new DocumentStore();
  const tools = documentTools(store);
  const signal = new AbortController().signal;

  await assert.rejects(() => toolByName(tools, CREATE_DOCUMENT_TOOL_NAME).execute({ title: 123, content: "x" }, signal, CONTEXT), /title must be a string/);
  await assert.rejects(() => toolByName(tools, READ_DOCUMENT_TOOL_NAME).execute({ document_id: "missing" }, signal, CONTEXT), /No document found/);
  await assert.rejects(
    () => toolByName(tools, UPDATE_DOCUMENT_TOOL_NAME).execute({ document_id: "missing", title: 99 }, signal, CONTEXT),
    /title must be a string/,
  );

  const aborted = new AbortController();
  aborted.abort();
  await assert.rejects(() => toolByName(tools, LIST_DOCUMENTS_TOOL_NAME).execute({}, aborted.signal, CONTEXT), /stopped/i);
});

test("should_include_document_guidance_in_astro_instructions_only_when_offered", () => {
  const withoutDocTool = astroInstructions(["get_current_time"]);
  assert.doesNotMatch(withoutDocTool, new RegExp(CREATE_DOCUMENT_TOOL_NAME));

  const withDocTool = astroInstructions(["get_current_time", CREATE_DOCUMENT_TOOL_NAME]);
  assert.match(withDocTool, new RegExp(CREATE_DOCUMENT_TOOL_NAME));
  assert.match(withDocTool, new RegExp(READ_DOCUMENT_TOOL_NAME));
  assert.match(withDocTool, new RegExp(DELETE_DOCUMENT_TOOL_NAME));
});
