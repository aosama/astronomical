# Work folder tools for the chat window

Status: design for the first version. Written 2026-11-30. It replaces the earlier plan to run the Pi coding agent as a separate process (section 7 says why).

## 1. Who this is for and what they get

Students in high school, college and university, on their own Macs, with no subscription. In the chat window they can ask Astro to:

1. read a file: notes, an assignment brief, source code, a PDF, a Word document, a picture;
2. write a new file;
3. change part of an existing file;
4. look through a folder and search inside its files;
5. run a program or a command, and see what it printed;
6. open a web page and read it.

The model is given real tools and decides how to use them. Astronomical writes no instructions for individual abilities.

What is true on a new Mac: everything except point 5 works with nothing installed. Running Python or git needs Apple's free command line developer tools; macOS offers to install them the first time, and the app explains that when it happens.

## 2. First principles

- **The chat window already runs an agent loop** (Pi's `pi-agent-core`, in the page). What it lacks is tools that reach the Mac.
- **The page cannot reach the Mac; the Swift app around it can,** and it already owns the rule that matters: the list of tools is fixed in native code, and anything that needs a yes is asked on a native sheet (`ToolApprovalPolicy`, `ThinTalkToolHost`). The page renders model output, so it must never be able to invent a capability or answer its own question.
- **The wording of a tool decides whether a small model can use it.** With Pi's own `read`, `edit` and `bash` definitions the Ternary Bonsai 9B edited a file in a git repository, ran it and showed the diff correctly; with a made-up edit tool the same model failed. So the tool names, descriptions and argument shapes are Pi's (MIT licence), unchanged.
- **A question on a sheet informs the person; it is not a security boundary.** The boundary is what the operating system lets a command touch.

So: the tools are implemented natively in Swift, described to the model in Pi's words, approved natively, and commands run inside a macOS sandbox.

## 3. Design

### 3.1 The work folder

Every conversation has one folder the tools work in.

- **Chosen:** "Work in a folder…" beside the message box opens a folder picker. The home folder, the disk's root and the top-level folders (Documents, Desktop, Downloads, Library and the like) are refused with a sentence saying to pick or create a folder inside them: "inside the folder" must not mean "everything".
- **Not chosen:** the first time a tool needs a folder, the conversation gets one in `~/Documents/Astronomical/`, named by date and time ("Astro 2026-11-30 18.53"), and it becomes the conversation's folder, so its name shows on the folder button. A plain question creates nothing. In hand testing, a first version that kept these folders hidden inside the app's own folder, named by a code, left a student no way to find what Astro had made.
- **The choice is kept** with the conversation, in the app's own folder, by conversation id.
- A relative path a tool is given is relative to the work folder.

### 3.2 The tools

Names, descriptions and arguments follow Pi 1.7.0.

| Tool | What it does | Limits |
|---|---|---|
| `read` | Text files, with `offset` and `limit`; pictures, attached for a chat model that can see and described by an installed vision model for one that cannot; PDF and Word documents as their text | 2,000 lines or 15 KB a call; pictures up to 8 MB, text files up to 20 MB |
| `write` | Creates or replaces a text file, creating parent folders | Refuses PDF, Word and other documents |
| `edit` | Replaces exact text. Every `oldText` must appear exactly once in the original file and edits must not overlap | The file is left untouched unless every edit applies; refuses PDF, Word and other documents, and any file that is not text |
| `ls` | Lists a folder, folders marked with `/` | 500 entries |
| `grep` | Searches file contents, with a file-name filter | 100 matches; skips `.git`, binary and very large files; stops after 20,000 files or 15 s and says so |
| `bash` | Runs a shell command in the work folder; returns what it printed and its exit code | The last 15 KB; a time limit (120 s, at most 600 s); the reply ends when the command ends, even if it left a program running |
| `fetch` | Opens one web page and returns its readable text | Reads at most 2 MB and returns at most 15 KB; http and https only; off the main thread, and stopped with the turn |
| `choose_file` | Opens the open panel, hands the picked file over to the conversation, and returns it as `read` would, with its place | One file a call; the panel waits as long as the person takes |

Reading PDF and Word documents is not something Pi's `read` does. It is added because course material is mostly PDF, and macOS reads both natively. They are read as their words only, so they are never changed: `write` and `edit` refuse them before any sheet, and the model gives changed words in its reply (`DocumentFormat`; see `thin-talk-one-way-to-read-a-file.md` section 3.7).

`choose_file` is this app's own, and so is a file the person picks staying where it is: the pick is their permission for Astro to read that one file without a sheet, and changing it asks as any file outside the work folder does. The eye and paper buttons open the same panel themselves and put the file's place in the message field. [One way to read a file](thin-talk-one-way-to-read-a-file.md) explains why; it replaced the two picker tools, `read_file` and `describe_image`, that the buttons used before.

### 3.3 Approvals

Decided in native code, per call, with paths compared after resolving symbolic links, `..` and `~`:

| Call | Inside the work folder | Outside it |
|---|---|---|
| `read`, `ls`, `grep` | goes ahead | asks |
| `write`, `edit` | goes ahead | asks |
| `bash` | asks | asks |
| `fetch` | asks, and only for pages on the public internet | |

A sheet names the exact command, path or address and offers "Allow", "Stop Asking in This Conversation" and "Don't Allow".

**Stop Asking** turns every question above off for that conversation: commands, files outside the work folder and web pages all go ahead. Asking before each step made real work impossible in the first hand tests: a model exploring a folder runs a dozen commands and reads a dozen files. The choice is kept with the conversation, so it survives quitting the app, and the folder button's menu has "Ask Before Astro Acts" to turn asking back on.

Three kinds of call are asked about every time, even after Stop Asking, and their sheet offers no way to stop:

- anything that reads or changes a protected place: where keys, passwords or other apps' private data are kept (`~/.ssh`, the keychains, browser profiles and the like) and Astronomical's own folders, which hold the approval settings. One list (`ProtectedPlaces`) serves the file tools, the sandbox and the folder chooser;
- a change to a file outside the work folder;
- a change to a file that runs by itself later (anything under `.git/`, `.envrc`, shell start-up files, launch agents).

These are the ways a wrong or steered model does lasting harm, and real work rarely touches them, so asking costs little. Stop Asking holds only for the conversation on screen: the native side keeps which conversation it shows and does not take the page's word for it. A request is settled again after its sheet closes and must be the one the person saw, and `write` and `edit` refuse a path that ends in a symbolic link, so nothing can be swapped in between the yes and the change.

`fetch` opens only pages on the public internet: names such as `localhost` and `*.local`, and addresses on this Mac, private networks, link-local (cloud metadata), carrier-grade NAT and multicast are refused, before the request and again at every redirect. A program on this Mac is checked with `curl` in a command instead. Its sheet says the site sees the whole address, so the person can spot private text in it.

### 3.4 What a command can reach

Every `bash` command runs under a macOS sandbox profile (`sandbox-exec`) that starts from "deny everything" and allows what Python, venvs, git, node, the C compiler and local servers were seen to need:

- **Writing:** only the work folder, the temporary folders and the person's cache folder, and never `.git/hooks` or `.envrc`. `GIT_TEMPLATE_DIR` is empty so `git init` copies no hooks.
- **Other parts of macOS:** only a short list of system services. Opening apps, launchd jobs and the keychain are out of reach. Apple Events slip past the sandbox, so the programs that send them (`osascript`, `automator`, `shortcuts`) may not start. A compiled program, or a copy of one of those programs, can still send one; it then meets macOS's own consent prompt, which is the check that remains.
- **Its own folder:** always readable, even when it sits inside a folder that is otherwise closed off (a conversation's own folder lives inside the app's folder). A command can also read any folder's name and details, which a shell needs to start in its working folder.
- **Reading:** everything the person can read, except the places secrets live: `~/.ssh`, the keychains, browser profiles, `~/.aws`, `~/.config/gh`, `~/.gnupg`, `~/.netrc` and the app's own folders.
- **Network:** this Mac only (so a program can talk to a server it started, or to Astronomical), unless the person turns on "Let commands use the internet" for the conversation. That adds the name and certificate services HTTPS needs, but not the keychain's.
- **Environment:** a short explicit list (`HOME`, `PATH`, `LANG`, `TMPDIR`, `USER`, `SHELL`, `TERM`), never the app's own. `PATH` is the person's login-shell `PATH`, read once, so tools they installed are found.

The file tools run in the app itself, so their boundary is the approval table: they cannot write outside the work folder without a yes.

A sandboxed build of the app (the Mac App Store one) cannot do this and says so plainly; these tools are for the direct download.

### 3.5 When a command needs Apple's developer tools

On a Mac without them, `python3`, `git`, `make` and others are stand-ins that open Apple's install window. The runner checks for the tools before such a command; when they are missing it does not run the command, starts Apple's installer, and tells the model what happened in plain words so it can tell the person: press Install, wait for it to finish, ask again.

### 3.6 One of each mechanism

The chat window has two assistants, Astro and Ground Control, and three hosts that ask the person on a sheet (today's file and search tools, the coding tool connector, and the work folder tools). Nothing they share is written twice:

- **Conversation roles (page).** `ConversationRole` says how a turn is answered: which model, the temperature, the tools, whether the Tools switch applies, and the instructions. `AstroRole` and `GroundControl` implement it; `roleFor` picks the first role that answers a conversation, with Astro last. The turn runner reads only the role's `TurnSetup` and never names an assistant, so a new assistant (a tutor, say) is a new role, not new branches.
- **Shared instructions (page).** `SharedInstructions` holds the opening line and the rules every assistant with tools follows (tools do only what they say; report only what a tool returned; accept a no). Each was learned from a model getting it wrong, so one fix reaches every assistant.
- **One wording for unfinished tool uses (page).** `HostAnswer` turns "refused", "cancelled", "unavailable", "nothingChosen" and "failed" into the message the model reads, for every tool that hands work to the native side.
- **One approval sheet (Swift).** `ApprovalSheets` shows every question and panel, knows which call each belongs to, closes it when the page stops the turn, and remembers a stop that arrives before the sheet appears. The window has one, shared by all three hosts; each host decides only what to ask.

What stays separate on purpose: the coding tool connector writes a fixed recipe the person reviews, while the work folder tools write whatever the model chose. Folding one into the other would lose the connector's review.

### 3.7 Where the code lives

- **`ThinTalkCore` (pure, tested without a window):**
  - `WorkFolder`: the folder, path resolution, the refused folders, the files that run by themselves.
  - `WorkFolderFileTools`: `read`, `write`, `edit`, `ls`, `grep`, and the output limits.
  - `CommandSandboxProfile`: builds the profile text.
  - `CommandRunner`: environment, time limit, output limit, developer-tools check.
  - `WebPageText`: turns a page's HTML into readable text.
  - `WorkFolderToolPolicy`: the approval table.
  - `WorkFolderStore`: which folder each conversation uses.
- **`ThinTalkCanvas` (the window):**
  - `WorkFolderToolHost`: takes one call from the page, applies the policy, shows the sheet, runs the tool, returns the result.
  - `DocumentTextReader`: PDF and Word text through macOS.
  - the folder picker.
- **The page:** one small tool definition each, in Pi's words, that hands the call to the host; the folder control beside the message box; Astro's opening words say what is now true.

The agent loop, conversations, pictures, search and Ground Control stay as they are. `pi-agent-core` and `pi-ai` move from 1.4.0 to 1.7.0 separately, since the upgrade is not needed for any of this.

## 4. What is left out of the first version

- Web search. It needs a search provider, which is its own decision.
- Undo of file changes. New work folders are plain folders; a later version can offer `git init`.
- Long-running programs (servers left running) and interactive ones.
- A terminal the person types into.

## 5. Risks

- **Running commands is a new kind of harm for this app.** The sandbox, the short environment and the folder rules limit it. Text inside a file can still steer the model within the folder.
- **`sandbox-exec` is marked deprecated by Apple,** though it still ships and other coding agents on macOS use it.
- **Small models on long tasks are unmeasured.** Two short tasks passed on the 9B.
- **Models that cannot call tools get none of this;** they keep chatting as today.

## 6. Order of work

1. The work folder and the file tools (`read`, `write`, `edit`, `ls`, `grep`), with approvals.
2. The command runner with its sandbox, and the developer-tools check.
3. `fetch`.
4. Try it by hand with the Bonsai 9B and a larger model on real student tasks; then measure long tasks.

## 7. Why not the Pi coding agent as a separate process

That was the first design, and an independent review of it found the process shape sound. It was set aside because of what it costs for the same result:

- The page cannot host Pi, so the app would carry Node (about 140 MB against an 80 MB app) and a second process to supervise.
- Pi asks no one before acting and its protocol has a direct shell command, so the Swift app would have had to filter every message anyway.
- Pi's session files would replace the app's conversations, with a conversion of every existing one.
- Its search tools download programs at run time, which a signed, offline app cannot allow.
- It cannot read PDF or Word documents.

What is kept from Pi is what mattered in the trials: its agent loop, already in the page, and its tool wording.

## 8. This iteration's scope

An independent code review (2026-11-30) found reliability defects and security gaps. The reliability defects are fixed (one tool and one sheet at a time, the developer-tools check, a damaged settings file, read limits, commands that ignore a stop, fetch limits), and so are the security gaps, as sections 3.3 and 3.4 describe: a deny-by-default sandbox, protected app settings, protected work folders, files that run by themselves, `fetch` kept to the public internet, the conversation id and the check-then-use window.

One limit the sandbox cannot close: a command may write a repository's `.git/config`, which git itself needs, and a setting there (`core.hooksPath`, an alias, a pager) runs when the person later uses git outside Astronomical. The file tools ask about every `.git` file, so only a command can do this.

One gap is knowingly left for a later iteration: `grep` of a parent folder reads secret folders inside it, because the rules judge only the folder being searched. The fix is to skip protected folders during the search.
