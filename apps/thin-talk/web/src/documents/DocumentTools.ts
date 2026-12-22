import type { ConversationTool, ToolOutput } from "../agent/ConversationTool";
import type { DocumentStore } from "./DocumentStore";
import { CANVAS_DOCUMENT_KINDS, countDocumentWords, normalizeDocumentLanguage, parseDocumentKind } from "./CanvasDocument";
import type { CanvasDocument } from "./CanvasDocument";

export const CREATE_DOCUMENT_TOOL_NAME = "create_document";
export const UPDATE_DOCUMENT_TOOL_NAME = "update_document";
export const READ_DOCUMENT_TOOL_NAME = "read_document";
export const LIST_DOCUMENTS_TOOL_NAME = "list_documents";
export const DELETE_DOCUMENT_TOOL_NAME = "delete_document";

/** Throws if the turn was stopped before a synchronous document tool runs. */
function ensureNotAborted(signal: AbortSignal): void {
  if (signal.aborted) {
    throw new Error("The request was stopped.");
  }
}

function requireString(toolArguments: Record<string, unknown>, fieldName: string): string {
  const candidate = toolArguments[fieldName];
  if (typeof candidate !== "string") {
    throw new Error(`${fieldName} must be a string.`);
  }
  return candidate;
}

function optionalString(toolArguments: Record<string, unknown>, fieldName: string): string | undefined {
  const candidate = toolArguments[fieldName];
  if (candidate === undefined || candidate === null) {
    return undefined;
  }
  if (typeof candidate !== "string") {
    throw new Error(`${fieldName} must be a string.`);
  }
  return candidate;
}

function formatDocumentSummary(canvasDocument: CanvasDocument, verb: string): string {
  const wordCount = countDocumentWords(canvasDocument.content);
  const kindLabel = canvasDocument.kind === "markdown" ? "document" : `${canvasDocument.kind} artifact`;
  return `${verb} ${kindLabel} "${canvasDocument.title}" (id: ${canvasDocument.id}, version ${canvasDocument.version}, ${wordCount} words). It is now open in the side canvas pane.`;
}

function createDocumentTool(documentStore: DocumentStore): ConversationTool {
  return {
    name: CREATE_DOCUMENT_TOOL_NAME,
    label: "Write document",
    description:
      "Create a new artifact or long-form document and open it in the side pane. Use `markdown` for reports, essays, plans, specs, or guides; `html` for self-contained interactive HTML/CSS/JS widgets or charts (rendered in an isolated offline sandbox); `svg` for vector graphics/diagrams; `code` for standalone source files.",
    parameters: {
      type: "object",
      properties: {
        title: { type: "string", description: "Short, clear title for the document or artifact." },
        content: { type: "string", description: "Full body (Markdown, HTML, SVG, or source code)." },
        kind: { type: "string", enum: [...CANVAS_DOCUMENT_KINDS], description: "Content kind (default markdown)." },
        language: { type: "string", description: "Programming language when kind is code (e.g. python, typescript, rust)." },
      },
      required: ["title", "content"],
      additionalProperties: false,
    },
    execute: async (toolArguments, signal): Promise<ToolOutput> => {
      ensureNotAborted(signal);
      const title = requireString(toolArguments, "title");
      const content = requireString(toolArguments, "content");
      const kind = parseDocumentKind(optionalString(toolArguments, "kind"));
      const language = normalizeDocumentLanguage(optionalString(toolArguments, "language"));
      const createdDocument = documentStore.createDocument(title, content, "assistant", kind, language);
      return {
        text: formatDocumentSummary(createdDocument, "Created"),
        documentID: createdDocument.id,
        documentTitle: createdDocument.title,
      };
    },
  };
}

function updateDocumentTool(documentStore: DocumentStore): ConversationTool {
  return {
    name: UPDATE_DOCUMENT_TOOL_NAME,
    label: "Update document",
    description:
      "Update an existing document in this conversation and show it in the side pane. Pass either full `content` to replace the body, or `old_text` and `new_text` for an exact targeted replacement, and optionally a new `title`.",
    parameters: {
      type: "object",
      properties: {
        document_id: { type: "string", description: "The id of the document to update." },
        title: { type: "string", description: "Optional replacement title." },
        content: { type: "string", description: "Optional full replacement content. Cannot be combined with old_text/new_text." },
        kind: { type: "string", enum: [...CANVAS_DOCUMENT_KINDS], description: "Optional replacement kind." },
        language: { type: "string", description: "Optional replacement language when kind is code." },
        old_text: { type: "string", description: "Exact unique text to replace. Must be paired with new_text." },
        new_text: { type: "string", description: "Replacement text for old_text." },
      },
      required: ["document_id"],
      additionalProperties: false,
    },
    execute: async (toolArguments, signal): Promise<ToolOutput> => {
      ensureNotAborted(signal);
      const documentID = requireString(toolArguments, "document_id");
      const title = optionalString(toolArguments, "title");
      const content = optionalString(toolArguments, "content");
      const rawKind = optionalString(toolArguments, "kind");
      const kind = rawKind !== undefined ? parseDocumentKind(rawKind) : undefined;
      const rawLanguage = optionalString(toolArguments, "language");
      const language = rawLanguage !== undefined ? normalizeDocumentLanguage(rawLanguage) : undefined;
      const oldText = optionalString(toolArguments, "old_text");
      const newText = optionalString(toolArguments, "new_text");
      const updatedDocument = documentStore.updateDocument({
        documentID,
        title,
        content,
        kind,
        language,
        oldText,
        newText,
        editedBy: "assistant",
      });
      return {
        text: formatDocumentSummary(updatedDocument, "Updated"),
        documentID: updatedDocument.id,
        documentTitle: updatedDocument.title,
      };
    },
  };
}

function readDocumentTool(documentStore: DocumentStore): ConversationTool {
  return {
    name: READ_DOCUMENT_TOOL_NAME,
    label: "Read document",
    description:
      "Read the latest title, version, and Markdown content of a document in this conversation, including any edits the person made directly.",
    parameters: {
      type: "object",
      properties: {
        document_id: { type: "string", description: "The id of the document to read." },
      },
      required: ["document_id"],
      additionalProperties: false,
    },
    execute: async (toolArguments, signal): Promise<string> => {
      ensureNotAborted(signal);
      const documentID = requireString(toolArguments, "document_id");
      const foundDocument = documentStore.findDocument(documentID);
      if (foundDocument === null) {
        throw new Error(`No document found with id "${documentID}". Call ${LIST_DOCUMENTS_TOOL_NAME} to see available documents.`);
      }
      const editorLabel = foundDocument.lastEditedBy === "user" ? "the user" : "the assistant";
      return [
        `Title: ${foundDocument.title}`,
        `ID: ${foundDocument.id}`,
        `Kind: ${foundDocument.kind}${foundDocument.language ? ` (${foundDocument.language})` : ""}`,
        `Version: ${foundDocument.version} (last edited by ${editorLabel})`,
        "",
        foundDocument.content,
      ].join("\n");
    },
  };
}

function listDocumentsTool(documentStore: DocumentStore): ConversationTool {
  return {
    name: LIST_DOCUMENTS_TOOL_NAME,
    label: "List documents",
    description: "List the documents in the current conversation with their ids, titles, and versions.",
    parameters: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
    execute: async (_toolArguments, signal): Promise<string> => {
      ensureNotAborted(signal);
      const documents = documentStore.listDocuments();
      if (documents.length === 0) {
        return "This conversation has no documents yet.";
      }
      return documents
        .map((canvasDocument) => {
          const wordCount = countDocumentWords(canvasDocument.content);
          return `- "${canvasDocument.title}" (id: ${canvasDocument.id}, version ${canvasDocument.version}, ${wordCount} words, last edited by ${canvasDocument.lastEditedBy})`;
        })
        .join("\n");
    },
  };
}

function parseOptionalBoolean(rawValue: unknown, fieldName: string): boolean {
  if (rawValue === undefined || rawValue === null) {
    return false;
  }
  if (typeof rawValue === "boolean") {
    return rawValue;
  }
  // Local models (e.g. Qwen4) emit Python-style "True"/"False" strings in XML tool calls.
  if (typeof rawValue === "string") {
    const normalized = rawValue.trim().toLowerCase();
    if (normalized === "true") return true;
    if (normalized === "false") return false;
  }
  throw new Error(`${fieldName} must be a boolean.`);
}

function deleteDocumentTool(documentStore: DocumentStore): ConversationTool {
  return {
    name: DELETE_DOCUMENT_TOOL_NAME,
    label: "Delete document",
    description:
      "Delete one canvas document/artifact by `document_id`, or clear every document in this conversation by passing `all: true`.",
    parameters: {
      type: "object",
      properties: {
        document_id: { type: "string", description: "The id of the single document to delete." },
        all: {
          anyOf: [{ type: "boolean" }, { type: "string", enum: ["true", "false", "True", "False"] }],
          description: "Set to true to delete every document in this conversation and close the pane.",
        },
      },
      additionalProperties: false,
    },
    execute: async (toolArguments, signal): Promise<string> => {
      ensureNotAborted(signal);
      const documentID = optionalString(toolArguments, "document_id");
      const deleteAll = parseOptionalBoolean(toolArguments["all"], "all");
      if (deleteAll && documentID !== undefined) {
        throw new Error("Pass either document_id or all: true, not both.");
      }
      if (!deleteAll && documentID === undefined) {
        throw new Error("Pass document_id to delete one document, or all: true to clear all documents.");
      }
      if (deleteAll) {
        const removedCount = documentStore.clearDocuments();
        if (removedCount === 0) {
          return "This conversation already has no documents.";
        }
        return `Deleted all ${removedCount} ${removedCount === 1 ? "document" : "documents"} from this conversation.`;
      }
      const targetDocument = documentStore.findDocument(documentID!);
      if (targetDocument === null || !documentStore.deleteDocument(documentID!)) {
        throw new Error(`No document found with id "${documentID}". Call ${LIST_DOCUMENTS_TOOL_NAME} to see available documents.`);
      }
      return `Deleted "${targetDocument.title}" (id: ${targetDocument.id}).`;
    },
  };
}

/** The five canvas-document tools offered to the conversation model. */
export function documentTools(documentStore: DocumentStore): ConversationTool[] {
  return [
    createDocumentTool(documentStore),
    updateDocumentTool(documentStore),
    readDocumentTool(documentStore),
    listDocumentsTool(documentStore),
    deleteDocumentTool(documentStore),
  ];
}
