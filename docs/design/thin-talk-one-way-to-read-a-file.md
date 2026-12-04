# One way to read a file in the chat window

Status: built 2026-12-04 (steps 1 to 4 of section 6), written 2026-12-01. It follows [Work folder tools for the chat window](thin-talk-work-folder-tools.md). One addition to the design: in the sandboxed Mac App Store build, which has no work folder, the panel still hands a file over and `read` of a handed-over file is the only file tool, as the old picker tools allowed there.

## 1. The problem

The chat window has two ways to read a person's file, and they behave differently.

| | Paper and eye buttons | Astro's `read` tool |
|---|---|---|
| How a file is named | The person picks it in an open panel | The model gives a path |
| What it reads | `read_file`: UTF-8 text only. `describe_image`: PNG and JPEG | Text, PDF, Word, PNG and JPEG |
| Who sees a picture | A vision model, chosen automatically | The chat model, whether or not it can see |
| Approval | The pick is the approval | Inside the work folder, none. Outside it, a sheet |
| Can Astro edit or run it afterwards | No: it only has the contents | Yes, with the usual rules |

Three problems follow from that:

1. **A student's most common files fail through the paper button.** Assignment briefs and essays are Word documents and PDFs, and `read_file` refuses anything that is not plain text with "the chosen file could not be used". The `read` tool reads both.
2. **The buttons depend on the model choosing to call a tool.** A button only fills the message field with "Summarise a file I choose."; the model then has to call the picker tool. For the eye button's tool, the code records that the starter model answered in words instead of calling it in 8 of 16 tries, until the tool's wording was tuned; the paper button's tool depends on the model in the same way.
3. **`read` sends a picture to a model that cannot see it.** `describe_image` routes a picture to an installed vision model when the chat model has no vision; `read` does not.

There are also two tools, two hosts (`ThinTalkToolHost` and `WorkFolderToolHost`) and two file readers (`ChosenFileReader` and `WorkFolderFileTools`) doing one job.

## 2. Decision

**One reader, `read`. Two ways to hand it a file: the work folder, and a file the person picks.** A picked file stays where it is, and the person's pick is their permission for Astro to read that one file.

### Why not copy picked files into the work folder

This was the first proposal, and it reads well: everything in one place. It fails the most common case. A student who picks `essay.docx` and asks "fix the grammar" expects their essay fixed. With a copy, Astro would edit a different file in a folder they never opened, and the essay they hand in would be unchanged. Copies also double large files, and they go stale when the student keeps editing the original.

Leaving the file in place keeps one copy, and a change to a text file lands where the student looks. Changing a file outside the work folder already asks every time on a sheet that shows the change, so nothing new is needed to keep that safe.

A Word document or a PDF is the exception: it is read but never changed (section 3.7). Astro sees only its words, not its fonts, headings, pictures or comments, so "fix the grammar" gives the corrected words in the reply for the student to put into the essay themselves.

## 3. Design

### 3.1 Handing a file over

- **The pick is the permission to read.** Picking a file in the open panel is a deliberate act by the person. The file's resolved path joins the conversation's **handed-over files**, kept beside its work folder setting (`WorkFolderStore.Setting.handedOverFilePaths`). The list is capped at 50, dropping the oldest.
- **`read` of a handed-over file goes ahead without a sheet**, like a file inside the work folder. The approval rule gains one case: looking at a handed-over path is `goAhead`, checked after resolving links, so a link swapped in later does not inherit the permission.
- **Nothing else changes.** Editing a handed-over file outside the work folder still asks every time, showing the change. A file in a protected place can still be picked, because the person chose it themselves; only reading it is allowed, and changing it asks as before.
- **Commands are not widened.** A handed-over file does not make the sandbox let a command write next to it.

### 3.2 The paper and eye buttons open the panel themselves

The buttons stop depending on the model:

1. Pressing the paper or the eye button asks the host, through a new bridge call `chooseFileToHandOver`, to show the open panel at once. The eye button's panel accepts PNG and JPEG; the paper button's accepts any file, since `read` decides what it can read.
2. The picked file is handed over (3.1).
3. The message field is filled with the starter words and the file's place, shortened with `~`, for example: "Summarise this file: ~/Documents/English/essay.docx". Nothing is sent until the person presses Send.

The path is in the message the person sends, in plain sight. They see exactly what they handed over, and the model reads a normal message naming a file, which is what `read` expects. There is no hidden attachment for the page to carry.

Cancelling the panel leaves the message field as it was.

### 3.3 A typed request still works: `choose_file`

A student who types "summarise a file I choose" gets the same panel through one tool, `choose_file`, which replaces both `read_file` and `describe_image`. It opens the panel, hands the file over, and returns the same result `read` would for that file, so a small model needs only one call. Its description keeps the wording that made the starter model call the picker straight away. Its result also names the file's path, so Astro can edit or read further with `read`, `edit` and `offset`.

### 3.4 Pictures go to a model that can see

When `read` or `choose_file` returns a picture, the page checks whether the turn's chat model can see images (the daemon's vision model list):

- **It can:** the picture is attached, as today.
- **It cannot:** the page sends the picture to the first installed vision model with the person's question (or "Describe this image in detail.") and returns that model's description as text, saying which model looked. This is the routing `describe_image` does today, moved into a small `ImageDescriber` used by both tools.
- **No vision model is installed:** the result says so and tells the person where to add one, as `describe_image` does today.

### 3.5 What goes away

- The tools `read_file` and `describe_image`.
- The open panel and file reading in `ThinTalkToolHost` (`chooseFile`, `presentOpenPanel`) and `ChosenFileReader`'s text path. `ThinTalkToolHost` keeps only conversation search.
- `ToolApprovalPolicy`'s entries for the two tools.
- `ReadChosenFileTool.ts` and `DescribeChosenImageTool.ts`.

The panel moves to `WorkFolderToolHost`, next to the rest of the work folder's sheets, through the shared `ApprovalSheets`, so a stop still closes it.

### 3.6 When the model cannot use tools

Today, a model without tool calls gets the buttons' starter words and answers that it cannot open files. With this design, the buttons would hand a file over to a turn that cannot read it. So the paper and eye buttons are hidden when the chosen chat model cannot use tools, the same rule that already decides whether the work folder tools are offered (`ToolCatalog.toolsForTurn`).


### 3.7 Documents are read, never changed

Found in the live check on 2026-12-04: asked to fix the grammar of a picked `essay.docx`, Astro wrote the corrected words over it as plain text. The file kept its name and was no longer a Word document. `read` turns Word, PDF, RTF and OpenDocument files into their words, and `write` wrote those words back.

Changing a document faithfully needs its own structure: styles, tables, tracked changes, pictures. That is a large piece of engineering which the best office assistants have not finished either, so Astro does not attempt it:

- **The host refuses.** `write` and `edit` of a PDF, Word, RTF, OpenDocument, Pages, Numbers, Keynote, Excel, PowerPoint or ebook file is refused in `WorkFolderToolRequest`, before any sheet (`DocumentFormat`). A sheet asking "Let Astro change…" followed by a refusal would leave the person wondering what they agreed to. The refusal tells the model to give the changed words in its reply, and not to try a command instead.
- **The model is told first.** The `write`, `edit` and `choose_file` descriptions say these files cannot be changed, so a model usually answers in the reply without trying.
- **`edit` of a file that is not text no longer points at `write`.** Its old message, "Use write to create it", is what led the model to overwrite the document.

## 4. Where the code lives

| Piece | Place |
|---|---|
| Handed-over files and their cap | `ThinTalkCore/WorkFolderStore.swift` (the setting), `ThinTalkCore/WorkFolderToolPolicy.swift` (the `goAhead` case) |
| The open panel and the handover | `ThinTalkCanvas/WorkFolderToolHost.swift`, new bridge op beside `USE_WORK_FOLDER_TOOL` |
| `choose_file` | `web/src/workfolder/WorkFolderTools.ts`, with the other work folder tools; the panel is native, the tool is one more definition |
| Picture routing | new `web/src/workfolder/ImageDescriber.ts`, used by `WorkFolderTool` for any picture result |
| The buttons | `web/src/astro/AstroComposerChrome.ts` asks the bridge, then fills the field |

## 5. Tests

- **Policy:**
  - a handed-over file is read without a sheet;
  - a link later swapped in at that path is not;
  - editing a handed-over file outside the folder still asks;
  - writing or editing a Word document or a PDF is refused before any sheet, and the document's bytes are unchanged;
  - the oldest of 51 handed-over files is dropped.
- **Store:** handed-over files survive a restart and stay with their own conversation.
- **Page, with a fake bridge:**
  - the paper button fills the field with the starter words and the shortened path;
  - a cancelled panel leaves the field unchanged;
  - `choose_file` returns a Word document's text;
  - a picture for a model that cannot see comes back as a vision model's description, and as a plain sentence when there is none.
- **Live, in the Development app:**
  - the paper button with a Word document, then "fix the grammar", which answers with the corrected words and leaves the document as it was;
  - the eye button with the 9B starter model, which cannot see;
  - a typed "describe a photo I choose".

## 6. Order of work

1. Handed-over files in the store and the policy, with their tests.
2. The panel and the handover in `WorkFolderToolHost`, and the bridge call.
3. `choose_file` and `ImageDescriber`, then remove `read_file`, `describe_image` and the panel code in `ThinTalkToolHost`.
4. The buttons call the bridge; hide them for models without tools.
5. Live check in the Development app, then update section 3.2 of the work folder note.
