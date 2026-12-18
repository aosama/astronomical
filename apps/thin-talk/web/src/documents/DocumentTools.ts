import type { ConversationTool, ToolOutput } from "../ConversationTool";
import type { DocumentStore } from "./DocumentStore";
import { countDocumentWords } from "./CanvasDocument";
import type { CanvasDocument } from "./CanvasDocument";

export const CREATE_DOCUMENT_TOOL_NAME = "create_document";
export const UPDATE_DOCUMENT_TOOL_NAME = "update_document";
export const READ_DOCUMENT_TOOL_NAME = "read_document";
export const LIST_DOCUMENTS_TOOL_NAME = "list_documents";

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
  return `${verb} "${canvasDocument.title}" (id: ${canvasDocument.id}, version ${canvasDocument.version}, ${wordCount} words). It is now open in the side document pane.`;
}

function createDocumentTool(documentStore: DocumentStore): ConversationTool {
  return {
    name: CREATE_DOCUMENT_TOOL_NAME,
    label: "Write document",
    description:
      "Create a new long-form Markdown document and open it in the side pane. Use this for reports, essays, plans, specs, letters, guides, or substantial drafts instead of putting the whole text in chat.",
    parameters: {
      type: "object",
      properties: {
        title: { type: "string", description: "Short, clear title for the document." },
        content: { type: "string", description: "Full Markdown body of the document." },
      },
      required: ["title", "content"],
      additionalProperties: false,
    },
    execute: async (toolArguments, signal): Promise<ToolOutput> => {
      ensureNotAborted(signal);
      const title = requireString(toolArguments, "title");
      const content = requireString(toolArguments, "content");
      const createdDocument = documentStore.createDocument(title, content, "assistant");
      return {
        text: formatDocumentSummary(createdDocument, "Created document"),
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
        content: { type: "string", description: "Optional full replacement Markdown content. Cannot be combined with old_text/new_text." },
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
      const oldText = optionalString(toolArguments, "old_text");
      const newText = optionalString(toolArguments, "new_text");
      const updatedDocument = documentStore.updateDocument({
        documentID,
        title,
        content,
        oldText,
        newText,
        editedBy: "assistant",
      });
      return {
        text: formatDocumentSummary(updatedDocument, "Updated document"),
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

/** The four canvas-document tools offered to the conversation model. */
export function documentTools(documentStore: DocumentStore): ConversationTool[] {
  return [
    createDocumentTool(documentStore),
    updateDocumentTool(documentStore),
    readDocumentTool(documentStore),
    listDocumentsTool(documentStore),
  ];
}
