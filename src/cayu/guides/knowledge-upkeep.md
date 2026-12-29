# Keep kept knowledge true

An agent's kept knowledge describes a world that changes: a price list is replaced, a
product is retired, a file is rewritten. Cayu doesn't guess when an entry went stale.
Your application says what each entry rests on, registers checks that look at those
sources again, and Cayu runs them and shows the model, and the people who answer for the
agent, which entries may be out of date.

In an app you write yourself, everything here is off until you turn it on. With no check
registered and no outcome reported, knowledge is used exactly as it was written. A project
`cayu new` makes with the `knowledge` capability starts with two parts on, the [ready-made
upkeep](#start-with-the-ready-made-upkeep) and the text that [asks the agent to remember
without being asked](#have-the-agent-remember-without-being-asked); everything else is off
there too. A project with organizations starts with the first only. A project made before Cayu
had them stays as it is when you upgrade. Take the steps in order; each one works without the
ones after it. The examples use a project made by `cayu new`; run every command as `uv run
--no-sync cayu ...` there.

## Start with the ready-made upkeep

`knowledge_upkeep(app)` registers one check: that an entry's `valid_until` date hasn't
passed. A new project with the `knowledge` capability already has it, in
`knowledge/maintenance.py` and in its agent's prompt. An existing or hand-written app adds
two lines, the call and the text in the agent's system prompt:

```python
from cayu.knowledge.upkeep import KNOWLEDGE_UPKEEP_PROMPT, knowledge_upkeep

knowledge_upkeep(app)
AgentSpec(..., system_prompt=f"{MY_PROMPT}\n{KNOWLEDGE_UPKEEP_PROMPT}")
```

In a project `cayu new` made earlier, put the call in `build_app()` (for the coding preset,
where `operations/coding.py` builds the `CayuApp`), and in `agents/agent.py` import the text
and add `_SYSTEM_PROMPT_PARTS.append(KNOWLEDGE_UPKEEP_PROMPT)` below the line that sets
`_AUTHORING_STATE`. In a Docker coding project also advance the `behavior_version` of
`PRIMARY_EXECUTION_PROFILE_IDENTITY` in that file, as the project's README asks after any
change to the primary prompt.

The text tells the agent to call `current_time` to work out a date. A project `cayu new`
makes today gives its agent that tool, but `knowledge_upkeep(app)` doesn't register it. In an
app you write yourself, or a project whose agent lacks it, add it to the agent's tools (see
`cayu guide tool-effects#the-current-time`), or use your own version of the text without that
sentence:

```python
from cayu.tools import current_time_tool

app.register_agent(AgentSpec(...), tools=[..., current_time_tool(app)])
```

A generated project holds the text itself, so one made with the earlier text, which starts
"When you remember something, say what it rests on", keeps it when you upgrade. To take the
current one, replace those sentences in `prompts/agent.py` (`prompts/coding.py` in the coding
preset) with this text, and in a Docker coding project advance `behavior_version` as above:

```text
When you remember something, also record where it comes from and how long it holds. `basis`: the file, record or document you checked it against; leave it out if you checked none. If the user names a source you haven't read, name it in the text, not in `basis`. `valid_until`: set it whenever the fact has an end, stated or implied (such as `for the rest of the month`). Call current_time first to work out the full date, and use the end of that day if no time is given. If you can't work out an end, leave it out. Never invent a source or an end.
```

Nothing changes for an app that adds neither. The text asks the agent to record as `basis`
what it checked the note against and, when the fact has an end, until when it holds. It
leaves out what it didn't check or can't work out: a source the user names but the agent
hasn't read goes in the note's text. It is a request, which the model may not follow, and an
entry with no date is never flagged by this check. Sessions already running keep the prompt
they started with; new sessions get the new one. Call `knowledge_upkeep` once: a second
call, or registering `valid_until_check()` as well, is refused with an error. Apps that
share one `KnowledgeChecks` object share its checks, so make the call for one of them only.

Once an entry's date has passed:

- the agent still sees its text, marked "May be out of date: Its valid-until date has
  passed", and is told to check it before relying on it;
- a person finds it with `cayu knowledge flags list`, when the app has a
  [notice store](#keep-flags-where-people-can-find-them), until someone gives
  it a new date, confirms it or archives it. Without a notice store only the agent is told.

What to do about a flagged entry:

- **It still holds as written:** `cayu knowledge confirm`. The flag doesn't come back for
  that revision. Confirm only once the flag is in the list: an entry confirmed before it is
  flagged is still flagged the next time it is read.
- **It needs a new date:** `cayu knowledge edit ENTRY_ID --revision N --valid-until TIME`, or
  `--remove-valid-until` if it no longer needs one. The entry keeps its text, id and history.
  The flag leaves the list without a confirmation, and the new revision isn't flagged by this
  check until the new date passes. If the entry has another open flag too, settle that one
  first. An earlier confirmation by a person doesn't carry over to the new revision, so if
  your app lets the model [correct or archive entries itself](#let-the-model-flag-what-it-was-told-is-wrong),
  confirm the new revision to protect it from that again.
- **Its text needs a change:** `cayu knowledge edit ENTRY_ID "..." --revision N`, with
  `--valid-until TIME` in the same command if you know the new date; then you are done. An
  edit without a date keeps the old `valid_until`, so the flag leaves the list and comes back
  on the new revision the next time the agent reads it: confirm it then. Confirming before
  that read doesn't stop it.

After any edit, one of the date included, each registered check that applies looks at the new
revision once more; for an agent's recheck that is a model run. (A `last_confirmed_at` that
your own code wrote with the entry still counts, as it did before the edit.) Until then
`cayu knowledge show` displays the source fingerprints and confirmation time first written
with the entry, not those a later check refreshed.

What it costs: no model run. Before the agent sees an active entry, Cayu reads that entry
again from the store, in three small reads, whether or not it has a date; a pending or
archived entry takes one. An active entry past its date takes one read more. The first time
it is flagged, Cayu also reads the store's identity, looks for an earlier flag in the notice
store, and writes the flag there.

If those reads take longer than two seconds for a result
(`KnowledgeChecks(deadline_seconds=...)`), the entries whose reads haven't finished are
marked "Not checked", those without a date too. Entries are read side by side, eight reads
at a time, so on a slow store that can be every entry in the result, not only the last ones.
For example, with 100 entries shown, a store that took 0.05 seconds per read left a few not
checked, and one that took 0.1 seconds left all 100. One result has at most 100 entries
checked; any beyond that are marked "Not checked" as well.

To see how often entries record a basis and a date, count them:

```python
from cayu.knowledge.upkeep import count_knowledge_upkeep

report = await count_knowledge_upkeep(
    app.knowledge_store, access_scope=app.knowledge_access_scope
)
print(report.pending)  # the agent's notes waiting for review
print(report.active)  # the entries in use
```

Each has `total`, `with_basis`, `with_valid_until`, `with_both`, `with_neither` and
`past_valid_until`. It only reads, and it counts every entry that scope admits, whoever
wrote it. An entry past its `expires_at` that hasn't been pruned is counted only when the
scope admits expired entries (`include_expired=True`). From the command line,
`cayu knowledge export --status pending`, and the same with `--status active`, prints one
JSON document per entry with its `basis` and `valid_until`; it leaves expired entries out.

Check it worked: `cayu knowledge add "A test." --valid-until 2020-01-01T00:00:00Z`, ask the
agent about it, then `cayu knowledge flags list` shows it.

### Have the agent remember without being asked

The upkeep text says how to write a note, not when. `KNOWLEDGE_REMEMBER_PROMPT` asks the
agent to save, without being asked, what a later session will need: how things are done here,
above all when the user corrects it, decisions, facts it looked up that will be needed again,
facts that hold for a while, with their end, and the user's preferences. It also says what to
leave out: details of the task at hand, small talk, how things are right now, the agent's own
guesses, what is already known, what the user wants kept private, and secrets.

A new project with the `knowledge` capability has it in its agent's prompt, directly before
the upkeep text, unless it was made with organizations. There, a note waiting for review can
be seen by the organization's other members, whatever the conversation's sharing choice, so
the text is left for you to add. An existing project stays as it is when you upgrade. To add
it in either, put this text, as one more quoted string with a comma after it, directly before
the string that starts "When you remember something" in `prompts/agent.py`; in the coding
preset, put it directly before that sentence in `prompts/coding.py`, and in a Docker coding
project advance `behavior_version` as above:

```text
Remember without being asked what a later session will need, using remember_knowledge. Save: how things are done here, above all when the user corrects you; decisions the user makes; facts you looked up in a file or tool result that will be needed again; facts that hold for a while, with their end; the user's preferences. Don't save: details of the task at hand, small talk, how things are right now, your own guesses or suggestions, what the knowledge tools or recalled memory already say, or what the user wants kept private. Never save a password, key, token or other secret, even when asked to.
```

If that file has no such sentence, because the project was made before the upkeep text existed
or because you appended `KNOWLEDGE_UPKEEP_PROMPT` in `agents/agent.py` as described above,
change `agents/agent.py` instead: import `KNOWLEDGE_REMEMBER_PROMPT` there too, and add
`_SYSTEM_PROMPT_PARTS.append(KNOWLEDGE_REMEMBER_PROMPT)` directly before the line that appends
`KNOWLEDGE_UPKEEP_PROMPT`. If nothing appends that one yet, add both lines, in that order, below
the line that sets `_AUTHORING_STATE`. The advice on `behavior_version` is the same.

In an app you write yourself, whose agent has the `remember_knowledge` tool, use the constant:

```python
from cayu.knowledge.upkeep import KNOWLEDGE_REMEMBER_PROMPT, KNOWLEDGE_UPKEEP_PROMPT

AgentSpec(
    ...,
    system_prompt=f"{MY_PROMPT}\n{KNOWLEDGE_REMEMBER_PROMPT}\n{KNOWLEDGE_UPKEEP_PROMPT}",
)
```

To leave it out of a new project, delete that text from the same file; the agent still has
`remember_knowledge` and still saves what it is asked to. Sessions already running keep the
prompt they started with.

**It means more to review.** In a generated project every note the agent saves is a proposal.
Automatic recall, `search_knowledge` and `list_knowledge` leave it out until a person keeps it
(`cayu knowledge list --status pending`, then `cayu knowledge keep` or `drop`). Until then the
agent can still open it with `read_knowledge` if it has the entry's id, which the session that
wrote it was given. An app whose `RememberKnowledgePolicy` keeps notes automatically has no
such review, so think twice before adding the text there.

The text also asks for facts the agent looked up in a file or a tool result, so a note may
repeat what an untrusted file or tool output said. It reaches the review queue, not the agent's
recall, until a person keeps it: check where such a fact comes from before you do.

A note still waiting for review can be proposed again, in other words, by a later session,
which doesn't find it when it searches; exactly the same text is recognised and not written
twice. Asking the agent to save unasked makes such repeats more likely. `refuse_similar` on
the `RememberKnowledgePolicy` refuses a new note whose words overlap a kept or waiting one's,
and `pending_caps` limits how many may wait; neither is set in a generated project. [Say what an entry rests
on](#say-what-an-entry-rests-on) describes both.

**It is no guard against secrets.** "Never save a password, key, token or other secret" is an
instruction to the model, which it may not follow. Nothing in this text checks a note before
it is stored, so look for secrets when you review, and keep them out of conversations.

**How much it helps depends on the model, and it has a cost.** A smaller model may follow the
text only partly. An agent that follows it makes more tool calls, uses more tokens and leaves
more notes to review. A shorter, more general wording can save too much, such as guesses or
what the user said not to remember, so before you change the text, measure what your own agent
saves and leaves out.

## Say what an entry rests on

A revision can carry a `basis`, the sources it rests on, and `valid_until`, when it is
expected to stop holding. Each basis item has a `kind` you choose (`file`,
`reference_row`, `api_record`, `document`, ...), a `reference` naming the source, and
optionally a `fingerprint` for the version seen (a commit, a hash, an ETag). An item with
no fingerprint tells a check to look at the source again rather than compare versions.
`valid_until` doesn't hide the entry after it passes; it is something a check reads.

The model gives both through `remember_knowledge`, whose `basis` and `valid_until`
arguments are described in the tool itself. `KNOWLEDGE_UPKEEP_PROMPT` asks for them in the
agent's prompt; add there what your agent's notes usually rest on. A person adds an entry
with them from the command line, through the running agent (`cayu serve --dev`, or
`--application NAME` for a Cloud Agent):

```bash
cayu knowledge add "Orders over 500 ship free on the standard plan." \
  --basis reference_row shipping_rates/free_threshold \
  --valid-until 2026-12-31T00:00:00Z
```

Application code writes the same fields on the entry:

```python
from datetime import UTC, datetime

from cayu.knowledge.records import KnowledgeBasisItem
from cayu.storage import KnowledgeEntry

await store.create_entry(
    KnowledgeEntry(
        id="free-shipping",
        namespace=namespace,
        text="Orders over 500 ship free on the standard plan.",
        basis=[
            KnowledgeBasisItem(
                kind="reference_row",
                reference="shipping_rates/free_threshold",
                observed_at=datetime.now(UTC),
            )
        ],
        valid_until=datetime(2026, 12, 31, tzinfo=UTC),
    )
)
```

Check it worked: `cayu knowledge show ENTRY_ID` lists `rests_on` and `valid_until`.

Entries with no basis are used normally. To make every write say what it rests on, give
the knowledge store a `KnowledgeBasisRequirement`. In a generated project that is one more
argument to `open_application_stores(...)` in `configuration/storage.py`:

```python
from cayu.knowledge.records import KnowledgeBasisRequirement

configured = open_application_stores(
    ...,
    knowledge_basis_requirement=KnowledgeBasisRequirement(exempt_kinds=("preference",)),
)
```

Every write path (the model's notes, the CLI, the server, edits and maintenance) then
refuses a new entry without a basis, and an edit that would drop one, while entries kept
before the rule stay as they are. Check
it worked: `cayu knowledge add "..."` without `--basis` is refused with a message saying
what a basis is. `RememberKnowledgePolicy(require_basis=True)` is the narrower switch that
asks it of the model's new notes only. A note without one is refused before your tool policy
sees the call, so nobody is asked to approve a note that can't be kept; the model is told
what is missing. Passing `same_as` to add a source to an existing entry needs no basis.

To keep repeats and floods out of the review queue, set `refuse_similar=SimilarNoteRule(
word_threshold=...)` and `pending_caps=(PendingNoteCap(labels=(...), most=...),)` on the same
policy (both from `cayu.knowledge.note_rules`); the numbers are yours to choose. The store
checks them as it writes, and the model is told which entry it repeated or that the queue is
full. Add `rejected=True` to the similar rule to refuse what a reviewer already dropped as
well; dropped notes are never trimmed, so name `scope_labels` to keep that check small. For
a rule of your own, give `RememberKnowledgeTool` a `note_refusal` function that returns the
reason to refuse a note, or `None`.

To check a note with your own code before it is kept, such as whether its quote is in the
source, still let the model use `remember_knowledge`. Give `RememberKnowledgeTool` a
`KnowledgeActivationPolicy` as `activation_policy=`, and a `RememberKnowledgePolicy` as
`policy=` whose `governance` is `KnowledgeGovernanceConfig(mode="policy_automatic",
policy_identity=..., policy_version=...)`. The activation policy answers `activate`,
`route_to_review` or `reject` for each new note, and Cayu keeps its
code and annotations with a note it stored (`load_entry_activation_receipt`). It is shown
the note's text and session (`request.candidate_entry`) and what the note rests on and until
when it holds (`request.candidate_validity.basis` and `.valid_until`). The receipt doesn't
repeat those two; the stored revision has them.

When it rejects a note, the model is told the `code` you gave the decision, such as
`quote_not_in_source`, and the code is published with the call's result. Choose it from a
fixed set of your own; never build it from the note's text.

Keep notes out of the structured answer's schema: the basis rule, the refusal told to the
model while it can still correct the note, and the activation receipt come with
`remember_knowledge`, whereas code that writes pending entries itself has to rebuild them.
Store the page text shown to the model under the `RunRequest` session id before the run and
read it by `request.candidate_entry.source_id`, so each quote is checked against what the
model was shown rather than a page that changed since. Ask the model to end each note's text
with `Quote: "..."` (`remember_knowledge` has no quote field, and a basis item holds only a
kind, a reference and a fingerprint), and pass `request_sha256=request.fingerprint` with the
same `policy_identity` and `policy_version` as `KnowledgeGovernanceConfig` on every decision
(a decision without that digest is refused):

```python
import hashlib
import re
from collections.abc import Mapping
from uuid import uuid4

from cayu import AgentSpec, CayuApp, Message, RunOutcome, RunRequest, run_to_completion
from cayu.context import StructuredOutputSpec
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDecision,
    KnowledgeActivationDisposition,
    KnowledgeActivationRequest,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
)
from cayu.tools import RememberKnowledgePolicy, RememberKnowledgeTool

POLICY_IDENTITY = "app.page-quote"
POLICY_VERSION = "1"
_QUOTE_RE = re.compile(r'Quote:\s*"([^"]+)"\s*\Z')

SUMMARY_OUTPUT = StructuredOutputSpec(
    name="page_summary",
    json_schema={
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": False,
    },
)


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


class PageQuotePolicy:
    """Route a note to review only when its ending quote appears in the shown page."""

    def __init__(self, shown_pages: Mapping[str, str]) -> None:
        self._shown_pages = shown_pages

    async def decide_activation(
        self,
        request: KnowledgeActivationRequest,
    ) -> KnowledgeActivationDecision:
        session_id = request.candidate_entry.source_id
        source_text = None if session_id is None else self._shown_pages.get(session_id)
        if source_text is None:
            return self._decision(request, KnowledgeActivationDisposition.REJECT, "source_unknown")

        match = _QUOTE_RE.search(request.candidate_entry.text)
        quote = "" if match is None else _collapse_whitespace(match.group(1))
        if not quote:
            return self._decision(request, KnowledgeActivationDisposition.REJECT, "quote_missing")

        if quote not in _collapse_whitespace(source_text):
            return self._decision(
                request, KnowledgeActivationDisposition.REJECT, "quote_not_in_source"
            )

        return self._decision(
            request, KnowledgeActivationDisposition.ROUTE_TO_REVIEW, "quote_checked"
        )

    def _decision(
        self,
        request: KnowledgeActivationRequest,
        disposition: KnowledgeActivationDisposition,
        code: str,
    ) -> KnowledgeActivationDecision:
        return KnowledgeActivationDecision(
            request_sha256=request.fingerprint,
            disposition=disposition,
            policy_identity=POLICY_IDENTITY,
            policy_version=POLICY_VERSION,
            code=code,
        )


def register_page_reader(
    app: CayuApp,
    shown_pages: Mapping[str, str],
    *,
    model: str,
) -> None:
    governance = KnowledgeGovernanceConfig(
        mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
        policy_identity=POLICY_IDENTITY,
        policy_version=POLICY_VERSION,
    )
    app.register_agent(
        AgentSpec(
            name="page-reader",
            model=model,
            system_prompt=(
                "Summarize the page in the structured answer. For each durable fact "
                "worth keeping, call remember_knowledge with a basis naming the page "
                'and end the note text with Quote: "..." copied from the page.'
            ),
        ),
        tools=[
            RememberKnowledgeTool(
                activation_policy=PageQuotePolicy(shown_pages),
                policy=RememberKnowledgePolicy(
                    require_basis=True,
                    governance=governance,
                ),
            )
        ],
    )


async def summarize_page(
    app: CayuApp,
    pages: Mapping[str, str],
    shown_pages: dict[str, str],
    *,
    url: str,
    session_id: str | None = None,
) -> RunOutcome:
    run_session_id = session_id or f"page-{uuid4().hex}"
    page_text = pages[url]
    if shown_pages.setdefault(run_session_id, page_text) != page_text:
        raise ValueError("Use a new session ID for a different page snapshot.")
    digest = hashlib.sha256(page_text.encode("utf-8")).hexdigest()
    return await run_to_completion(
        app,
        RunRequest(
            agent_name="page-reader",
            session_id=run_session_id,
            messages=[
                Message.text(
                    "user",
                    f"Page URL: {url}\nPage SHA-256: {digest}\n\n{page_text}",
                )
            ],
            structured_output=SUMMARY_OUTPUT,
        ),
    )
```

To tell the model in words what to fix, refuse the note with `note_refusal` instead: its
reason reaches the model and is published the same way. The reason of a guard in the agent's
`GuardedToolPolicy` doesn't: `remember_knowledge` keeps its arguments out of events, so the
model reads only "Tool call denied by policy."

## Keep flags where people can find them

A flag says one exact revision may no longer hold, and why. It is an inbox notice, so it
is kept only when the app has a notice store.
A generated project has one with no wiring: `open_application_stores(...)` builds it in
the project's database beside the other stores (in the SQLite file, or on PostgreSQL's
shared pool, so it adds no connections), and a `CayuApp` built on those stores uses it.
An app that builds its stores another way passes `CayuApp(notice_store=...)`;
`open_application_stores(..., notices=False)` builds none. Without a
notice store a check's verdict is still shown to the model, but no flag is kept for a
person, and `cayu knowledge flags list` through the agent says it keeps none.

The model sees a flagged revision marked "May be out of date: <title> <text>" wherever it
reads kept knowledge (the knowledge tools and automatic recall), with a note to check it
against the task before relying on it. A person finds and settles flags from the command
line, on a local store or through a running or Cloud Agent:

```bash
cayu knowledge flags list                  # open flags, oldest first
cayu knowledge flags show ENTRY_ID         # why, with the flagged text beside the current one
cayu knowledge flags summary --json        # open count and the oldest one's age
cayu knowledge confirm ENTRY_ID --revision N --reason "Checked with the source"
cayu knowledge edit ENTRY_ID --revision N --file corrected.md
cayu knowledge edit ENTRY_ID --revision N --valid-until 2027-06-30T00:00:00Z
cayu knowledge archive ENTRY_ID --reason "No longer offered"
```

Confirming records that the revision is still correct and acknowledges its flags; editing
publishes a new revision, and archiving retires the entry, which settles the flag on the
old one. Check it worked: `cayu knowledge flags list` no longer lists it.

The notice store keeps each flag with who confirmed it and their reason, so you need no
table of your own: read them in code with `list_knowledge_flags(app.notice_store,
statuses=("open", "acknowledged"))` from `cayu.knowledge.flags`. It keeps the latest round
only. When a resolved flag is raised again, its earlier text and confirmation are replaced.

`cayu knowledge show ENTRY_ID` says when the entry was last confirmed and, as
`last_confirmed_by`, who or what did: a person, or the registered checks with the ids of
those that found it still correct. That is for people; the model sees only when.

## Check facts against pages a scan already read

When a scheduled job reads a set of web pages and compares them with facts a person approved,
keep the pages' latest text and digests in your application's own storage and keep the facts in
Cayu's knowledge store. The scan fetches each page once, the check reads only the stored text,
never the network, and a judge reads only the active facts that have no open flag.

Draft each candidate fact as a `pending` entry whose text is the sentence quoted from the page
word for word, and whose basis names the page and its digest. Put the quote in `entry.text`,
not in `entry.metadata`: keeping a check's correction replaces the entry's text and basis and
leaves its metadata as it was, so a quote kept in metadata would stay on the old wording. A
person then keeps or drops each pending fact (`cayu knowledge list --status pending`, then
`cayu knowledge keep` or `cayu knowledge drop`, or `KnowledgeReviewWorkflow.approve`).

```python
import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime

from cayu.knowledge.records import KnowledgeBasisItem, KnowledgeEntry, KnowledgeStatus


@dataclass(frozen=True)
class StoredPage:
    text: str
    digest: str


def page_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def draft_page_fact(
    app,
    *,
    entry_id: str,
    url: str,
    page: StoredPage,
    sentence: str,
    namespace: str = "default",
) -> KnowledgeEntry:
    return await app.knowledge_store.create_entry(
        KnowledgeEntry(
            id=entry_id,
            namespace=namespace,
            status=KnowledgeStatus.PENDING,
            text=sentence,
            basis=[
                KnowledgeBasisItem(
                    kind="docs_page",
                    reference=url,
                    fingerprint=page.digest,
                    observed_at=datetime.now(UTC),
                )
            ],
        ),
        access_scope=app.knowledge_access_scope,
    )
```

Register a check with `basis_kinds={"docs_page"}` that reads only from your stored pages
(shown here as a dictionary `pages` standing in for a table in your application's database).
Checks also run when entries are shown to a model, so a check that fetched URLs itself would
hit the network on every use.

- Return `still_correct(refreshed=[...])` with the page's new digest when the quoted sentence
  is still in the stored text. A changed digest alone isn't a contradiction: another part of
  the page may have changed while the quoted fact still holds.
- Return `wrong(...)` with a `KnowledgeCorrection` when the page has a sentence for the same
  thing with another value. Facts here have the form `Refund window: 30 days`, so the check
  looks for the single line with the same label and puts the page's new digest in the
  correction's `basis`.
- Return `cannot_tell()` when the page couldn't be read, or when it changed and code can't
  tell whether the fact still holds (the line disappeared, changed shape, or matched more than
  one line). Such a fact shows as "Not checked" until a person or [an agent's
  recheck](#a-check-run-by-an-agent) looks.

```python
from cayu.knowledge.checks import (
    KnowledgeBasisRefresh,
    KnowledgeCheck,
    KnowledgeCheckVerdict,
    KnowledgeCorrection,
)
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence


def docs_page_check(pages: dict[str, StoredPage]) -> KnowledgeCheck:
    async def check_docs_page(subject) -> KnowledgeCheckVerdict:
        refreshed: list[KnowledgeBasisRefresh] = []
        for item in subject.validity.basis:
            if item.kind != "docs_page":
                continue
            page = pages.get(item.reference)
            if page is None:
                return KnowledgeCheckVerdict.cannot_tell()
            lines = [line.strip() for line in page.text.splitlines() if line.strip()]
            quote = subject.entry.text.strip()
            label, sep, _ = quote.partition(":")
            matches = (
                [line for line in lines if line.startswith(f"{label.strip()}:")]
                if sep and label.strip()
                else []
            )
            if len(matches) > 1:
                return KnowledgeCheckVerdict.cannot_tell()
            if quote in lines:
                refreshed.append(
                    KnowledgeBasisRefresh(
                        kind="docs_page",
                        reference=item.reference,
                        fingerprint=page.digest,
                    )
                )
                continue
            if len(matches) == 1:
                updated_line = matches[0]
                return KnowledgeCheckVerdict.wrong(
                    "docs_page_changed",
                    KnowledgeContradictionEvidence(
                        source=item.reference,
                        summary=f"Page now says: {updated_line}",
                    ),
                    title="Documentation page changed",
                    correction=KnowledgeCorrection(
                        text=updated_line,
                        basis=(
                            KnowledgeBasisRefresh(
                                kind="docs_page",
                                reference=item.reference,
                                fingerprint=page.digest,
                            ),
                        ),
                    ),
                )
            return KnowledgeCheckVerdict.cannot_tell()
        return KnowledgeCheckVerdict.still_correct(refreshed=refreshed)

    return KnowledgeCheck(
        id="docs-pages",
        reasons={"docs_page_changed"},
        run=check_docs_page,
        basis_kinds={"docs_page"},
    )
```

As the scan fetches each page once and saves its text and digest, call
`recheck_knowledge_on_change(...)` right away for each page whose digest changed, and for no
other page. Rechecking each changed page before moving on (and restoring the previous stored
page if the recheck raises) means a fetch error on a later page cannot leave an earlier page's
new digest saved without its recheck having run. Use `recheck_knowledge_on_change` rather than
`maintenance.run()` here: it checks only the entries resting on the pages that changed, and
runs at once even on an entry confirmed within the last hour, whereas a scheduled maintenance
pass skips entries confirmed within the last hour. If a page has many facts and
`report.complete` is false, pass `report.resume_after` back as `after` to finish. Keep the
maintenance pass (see **On a schedule** under [When checks run](#when-checks-run)) for entries
whose pages the scan no longer reads.

```python
from collections.abc import Awaitable, Callable

from cayu.knowledge.on_change import KnowledgeChangeRecheck, recheck_knowledge_on_change


async def scan_pages(
    app,
    urls: list[str],
    *,
    fetch_page: Callable[[str], Awaitable[str]],
    pages: dict[str, StoredPage],
    deadline_seconds: float,
) -> dict[str, KnowledgeChangeRecheck]:
    reports: dict[str, KnowledgeChangeRecheck] = {}
    for url in urls:
        text = await fetch_page(url)
        digest = page_digest(text)
        previous = pages.get(url)
        pages[url] = StoredPage(text=text, digest=digest)
        if previous is not None and previous.digest != digest:
            try:
                reports[url] = await recheck_knowledge_on_change(
                    app.knowledge_checks,
                    app.knowledge_store,
                    app,
                    kind="docs_page",
                    reference=url,
                    fingerprint=digest,
                    access_scope=app.knowledge_access_scope,
                    deadline_seconds=deadline_seconds,
                )
            except BaseException:
                pages[url] = previous
                raise
    return reports
```

To pass only the currently approved, unflagged facts for a page to a judge, read them with
`list_entries(KnowledgeListQuery(statuses=[KnowledgeStatus.ACTIVE], basis_kind="docs_page",
basis_reference=url, ...))` page by page and filter out revisions with an open flag or a
non-`None` check state, as **Facts your own code puts in a prompt** under [When checks
run](#when-checks-run) shows. Because the check reads `pages`, the checks at use make no
network requests either. When a person keeps a waiting correction, Cayu publishes it as the
entry's next revision with the new wording and digest, and the next comparison reads that
revision.

```python
from cayu import Message, RunRequest, run_to_completion
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    MAX_KNOWLEDGE_CHECKS_PER_USE,
    KnowledgeCheckBinding,
    scoped_knowledge_reader,
)
from cayu.knowledge.records import KnowledgeRevisionRef, KnowledgeStatus
from cayu.knowledge.search import KnowledgeListQuery, encode_knowledge_list_cursor


async def approved_facts_for_page(app, url: str) -> list[str]:
    store, scope = app.knowledge_store, app.knowledge_access_scope
    reader = scoped_knowledge_reader(store, scope)
    checks = KnowledgeCheckBinding(
        app.knowledge_checks, notices=app.notice_store, writer=app
    )
    query = KnowledgeListQuery(
        statuses=[KnowledgeStatus.ACTIVE],
        basis_kind="docs_page",
        basis_reference=url,
        limit=MAX_KNOWLEDGE_CHECKS_PER_USE,
    )
    approved: list[str] = []
    seen: set[str] = set()
    while True:
        page = await store.list_entries(query, access_scope=scope)
        entries = [item.entry for item in page.entries if item.entry.id not in seen]
        if entries:
            seen.update(entry.id for entry in entries)
            refs = [
                KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
                for entry in entries
            ]
            notes = await knowledge_use_notes(
                refs,
                flags=app.notice_store,
                knowledge=reader,
                checks=checks,
                reader_scope=scope,
            )
            if notes.flags_unavailable:
                return []
            approved.extend(
                entry.text
                for entry, ref in zip(entries, refs, strict=True)
                if not notes.flags_for(ref) and notes.check_state(ref) is None
            )
        if not (page.truncated and page.entries):
            break
        query = query.model_copy(
            update={
                "cursor": encode_knowledge_list_cursor(page.entries[-1].entry),
                "count_total": False,
            }
        )
    return approved


async def compare_page(app, url: str, page: StoredPage):
    facts = await approved_facts_for_page(app, url)
    fact_lines = "\n".join(f"- {fact}" for fact in facts) or "(none)"
    prompt = (
        f"Page: {url}\n\n"
        f"Approved facts:\n{fact_lines}\n\n"
        f"Current page text:\n{page.text}"
    )
    return await run_to_completion(
        app,
        RunRequest(agent_name="page-judge", messages=[Message.text("user", prompt)]),
    )
```

## Register a check

A check is an async function your application writes, since only it knows how to read its
sources. It is given one revision (`subject.entry`) and what it rests on as last confirmed
(`subject.validity.basis`), and answers with one of three verdicts:

- `KnowledgeCheckVerdict.still_correct()`: the entry holds; Cayu records a confirmation.
- `KnowledgeCheckVerdict.wrong(reason, evidence, title=...)`: it no longer holds; Cayu
  raises a flag on that revision for `reason`, a code the check owns.
  Write `evidence` to name what was found, not when: after a person acknowledges a flag,
  returning different evidence text opens a new occurrence, so a timestamp or run id in the
  evidence would reopen the flag on every run.
- `KnowledgeCheckVerdict.cannot_tell()`: the source couldn't be read just now.

When the check knows the fix, `wrong(..., correction=KnowledgeCorrection(text=...))` carries
it. By default it waits for review as a proposal (`cayu knowledge list --status pending`),
the model reads it in place of the wrong text, marked unreviewed, and `cayu knowledge keep
PROPOSAL_ID --revision N` publishes it as the entry's next revision (`--revision` fences
`keep` and `drop` to the revision you read). `cayu knowledge flags show ENTRY_ID`
names the proposal.
Pass `KnowledgeChecks(show_proposed=False)` to keep writing proposals for review while
hiding both the wrong text and the unreviewed correction from the model until the flag is
settled (refused with `wrong="withhold"`, which writes no correction).
When the same check later finds the same revision wrong for the same reason with another
text, title or basis, it writes the newer wording as the next pending revision of that
same proposal entry; after a person drops one wording, that wording stays dropped while a
different wording from the same check is proposed as the next revision.
With `KnowledgeChecks(wrong="correct")`, or where the application's rule for new knowledge
keeps it without review (`KnowledgeChecks(governance=..., activation_policy=...)`, the
rule its knowledge tools are given), the correction is published at once as the entry's
next revision in the check's name, and `cayu knowledge flags show ENTRY_ID` says a check
applied it.

```python
from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeCheckVerdict,
)
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence


async def shipping_rows_exist(subject):
    for item in subject.validity.basis:
        if item.kind != "reference_row":
            continue
        row = await rates.get(item.reference)  # your own client
        if row is None:
            return KnowledgeCheckVerdict.wrong(
                "rate_row_removed",
                KnowledgeContradictionEvidence(
                    source="shipping-rates", summary=f"{item.reference} no longer exists."
                ),
                title="Rests on a shipping rate that was removed",
            )
    return KnowledgeCheckVerdict.still_correct()


app.knowledge_checks.register(
    KnowledgeCheck(
        id="shipping-rows",
        reasons={"rate_row_removed"},
        run=shipping_rows_exist,
        basis_kinds={"reference_row"},
    )
)
```

Register checks where the app is built; a generated project's `knowledge/maintenance.py`
shows where. `KnowledgeChecks` is the registry behind `app.knowledge_checks`; pass your own
as `CayuApp(knowledge_checks=KnowledgeChecks([...]))` to set its options. A check runs only
on active entries it applies to (`basis_kinds`, `entry_kinds`, `namespaces`, `applies`),
and skips entries with no basis unless it sets `without_basis=True`. Treat each
`reference` as untrusted input: the model may have written it.

`valid_until_check()` is the check Cayu ships. It needs no code of yours: it flags an entry
once its `valid_until` has passed, with the reason `valid_until_passed`. `knowledge_upkeep(app)`
registers it, so register it yourself only in an app that doesn't make that call.

Check it worked: ask the agent something that finds an entry with a past `valid_until`,
then `cayu knowledge flags list` shows it flagged.

### A check run by an agent

Some facts only an agent can recheck: read the file again, query the system, judge.
`agent_knowledge_check(...)` builds a check whose verdict comes from a run of one of your
registered agents. A recheck costs a model run, so it takes two required settings, with
no defaults: `budget`, the causal budget its runs are charged to, and `timeout_seconds`,
at most the registry's `MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS` (60).

Its spend is bounded by your own limits on that budget and whatever else already limits
the application. To bound each recheck too, pass `cap`, a priced `BudgetLimit` with a
`reservation`, the most tokens one of its model steps may use: each step reserves that
against the cap before it is sent, so a recheck never spends more than its cap.

```python
from cayu.budgets import BudgetLimit, BudgetReservation
from cayu.knowledge.agent_checks import agent_knowledge_check

app.register_agent(AgentSpec(name="note-rechecker", model=...), tools=[ReadFile()])
app.knowledge_checks.register(
    agent_knowledge_check(
        id="file-notes",
        reason="file_changed",
        app=app,
        agent_name="note-rechecker",
        budget="knowledge-rechecks",
        cap=BudgetLimit.usd(  # optional: the most one recheck may cost
            "0.20",
            reservation=BudgetReservation(max_input_tokens=50_000, max_output_tokens=4_000),
        ),
        timeout_seconds=60,
        basis_kinds={"file"},
    )
)
```

An agent check runs on a scheduled pass and when a source changes. At use it runs only when
you say who pays: `at_use="budget"` charges `budget`, `at_use="session"` the session
reading the entry, as its subagents are charged; each recheck stays under `cap`, if you
set one. Give it
`at_use_wait_seconds=`, how long the model waits for it (at most 60): the registry's
two-second deadline is too short for a model run. Without `at_use`, an entry it applies to
shows as "Not checked" until a recheck has confirmed it. When a source
changes, the caller waits for each agent run and its budget is charged, so size the
deadline and the cap for that. Give the recheck
agent read-only tools. Check it worked: `cayu session list` shows each recheck as a session
of its own.

## Propose an edit from your own source

When your application mirrors a source people edit, such as a facts file, propose its new
wording and let a person keep or drop it. Attach what identifies the wording, and compare
it with the kept revision on the next pass:

```python
from cayu.knowledge.edits import propose_knowledge_edit

entry = await store.get_entry(fact.id)
if entry.metadata.get("facts_sha256") != fact.sha256:
    await propose_knowledge_edit(
        store,
        entry,
        text=fact.text,
        proposer="facts-file",
        reason="facts.md changed.",
        metadata={"facts_sha256": fact.sha256},
    )
```

The entry stays as it is until a person keeps the edit. The revision it then becomes has
your `metadata` and records `proposer` and `reason`. Proposing the same edit of the same
revision again writes nothing, also after it was dropped. Another `reason` makes it another
edit, so keep anything that changes on every pass, such as the time, out of it. When the
entry already has this text, nothing is proposed and the outcome is `unchanged`.

Check it worked: `cayu knowledge list --status pending` lists it, `cayu knowledge show
PROPOSAL_ID` says which revision it edits, who proposed it and why, and `cayu knowledge
keep PROPOSAL_ID` publishes it.

## When checks run

A check needs at least one of the three triggers below. `cayu check` warns about a
registered check that has none (`KNOWLEDGE_CHECK_NO_TRIGGER`).

**At use.** Once a check is registered, it runs on the exact revisions about to be shown,
on every built-in path that shows kept knowledge, before the model sees them. Each check is bounded
by a timeout and each result by a deadline. A plain check runs on every use, so a changed
source is caught soon, but not again within a minute of a confirmation
(`plain_floor`). A check run by an agent costs a model run, so it runs only when the
entry isn't confirmed yet or a plain check, which runs first, refreshed one of its
fingerprints to another value, couldn't tell, or newly found it wrong; and never twice
within ten minutes (`recheck_floor`); a change seen sooner shows the entry as "Not
checked" until then. A run that couldn't tell counts the same way: whichever session
of that process asks next, the agent isn't run again on that entry for those ten minutes.
A change you report with `recheck_knowledge_on_change` runs it regardless.
For it to be spared, a plain check must return the
fingerprints it read (`still_correct(refreshed=[...])`), in the same format your
`read_fingerprints` gives. An entry whose fingerprints no plain check returns can't be
seen to change: a recheck there holds in the session for up to a day and for at least an hour
(`unwatched_floor`). `fresh_for` sets a time window instead, of at most that long: a check
whose watched basis kind just changed runs inside it.
`KnowledgeChecks(at_use=False)` keeps only the other triggers.
`KnowledgeChecks(exempt_at_use=...)` does the same for the entries it names, such as one
that is costly to recheck and used constantly.

An exemption reads what the entry carries: its kind, its namespace, or a metadata key your
application chose. A person moves an existing entry in or out of one from the command line
by editing that, which publishes a new revision as a text edit does:

```bash
cayu knowledge edit ENTRY_ID --revision N --kind price_list
cayu knowledge edit ENTRY_ID --revision N --metadata recheck=never
cayu knowledge edit ENTRY_ID --revision N --remove-metadata recheck
```

Check it worked: `cayu knowledge show ENTRY_ID` through the agent says whether its checks
exempt the entry (on every trigger, or only at use) and which checks apply to its current
revision. A local store has no application to ask, so there it says it can't tell.

An edit must name something to change; one the entry already has succeeds without a new
revision. An edit that keeps the text (only the kind, title, metadata, basis or date
changes, also when the edit gives the text the entry already has) is
refused while the revision has an open flag, since it would settle the flag without anyone
checking the text: confirm or edit the text first, then change the rest. The one exception is
the flag `valid_until_passed`, which a new date, or removing the date, settles; the same edit
can change the rest. Text that differs only in line endings, in spaces or tabs at the end
of lines, or in empty lines or a newline at the end is the text the entry already has: the
stored text stays as it is. Moving an entry to a kind your store
requires a basis for (`KnowledgeBasisRequirement`) is refused when the entry records none:
give one in the same edit with `--basis KIND REFERENCE [FINGERPRINT]`.

**Facts your own code puts in a prompt.** Cayu's knowledge tools and automatic recall run
checks and attach flags automatically. Code of your own that reads entries and puts them
into a message has to call `knowledge_use_notes` (`cayu.knowledge.at_use`) itself: read
the active entries in the reader's scope, then call `knowledge_use_notes` once with their
exact `KnowledgeRevisionRef`s just before building the prompt. It runs the registered
checks itself, so a separate `check_knowledge_at_use` call isn't needed.

Code that builds a message before a run (a task handler, a route) has nothing bound in its
context, so pass the flag store, a reader bound to the reader's scope
(`scoped_knowledge_reader(store, scope)` from `cayu.knowledge.checks`, which also works
when the application's store was created without a bound `access_scope`), the check
binding and the reader's scope explicitly:
`knowledge_use_notes(refs, flags=app.notice_store, knowledge=scoped_knowledge_reader(store, scope), checks=KnowledgeCheckBinding(app.knowledge_checks, notices=app.notice_store, writer=app), reader_scope=scope)`.
Without `checks=` no check runs and nothing says so. Inside a tool or a custom
`ContextPolicy`, the runtime already binds the flag store and the checks: pass
`flags=current_knowledge_flag_store()` (from the same module), still pass `knowledge=`
(the store you read the entries with; without it no check runs either), and leave `checks`
out.

To mark facts as Cayu's tools do, put `notes.check_lines(ref)` and the title and optional
text of each flag in `notes.flags_for(ref)` beside each entry, leave out the text of any
revision in `notes.withheld`, and append `notes.note` once if present (it also warns when
flags couldn't be read). To give the model approved facts only, leave out every revision
that has a flag or is in `withheld`, `unchecked` or `rechecking`
(`notes.check_state(ref) is None` checks all three), and treat `flags_unavailable` as
"can't tell" (don't print the notes in this mode, because for a wrong fact they can hold
a proposed correction nobody has reviewed). Approved-only filtering needs the default
`KnowledgeChecks(unchecked="mark")` or `"withhold"`; with `"silent"`, the notes don't
name what couldn't be checked:

```python
from cayu import Message, RunRequest, run_to_completion
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    MAX_KNOWLEDGE_CHECKS_PER_USE,
    KnowledgeCheckBinding,
    scoped_knowledge_reader,
)
from cayu.knowledge.records import KnowledgeRevisionRef, KnowledgeStatus
from cayu.knowledge.search import KnowledgeListQuery
from cayu.tasks import complete_managed_task, fail_managed_task


async def handle_order_check(app, task, worker_id):
    store, scope = app.knowledge_store, app.knowledge_access_scope
    page = await store.list_entries(
        KnowledgeListQuery(statuses=[KnowledgeStatus.ACTIVE], limit=MAX_KNOWLEDGE_CHECKS_PER_USE),
        access_scope=scope,
    )
    entries = [item.entry for item in page.entries]
    refs = [KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision) for entry in entries]
    notes = await knowledge_use_notes(
        refs,
        flags=app.notice_store,
        knowledge=scoped_knowledge_reader(store, scope),
        checks=KnowledgeCheckBinding(
            app.knowledge_checks, notices=app.notice_store, writer=app
        ),
        reader_scope=scope,
    )
    if notes.flags_unavailable:
        approved = []
    else:
        approved = [
            entry.text
            for entry, ref in zip(entries, refs, strict=True)
            if not notes.flags_for(ref) and notes.check_state(ref) is None
        ]
    facts = "\n".join(f"- {text}" for text in approved)
    prompt = f"{task.input['request']}\n\nApproved facts:\n{facts}"
    outcome = await run_to_completion(
        app,
        RunRequest(agent_name="order-checker", messages=[Message.text("user", prompt)]),
    )
    if not outcome.ok:
        await fail_managed_task(
            app.task_store,
            task,
            worker_id,
            {"status": outcome.status.value, "error": outcome.error},
        )
        return
    await complete_managed_task(
        app.task_store, task, worker_id, {"session_id": outcome.session_id}
    )
```

One call checks at most `MAX_KNOWLEDGE_CHECKS_PER_USE` revisions (100) and marks the rest
as not checked, so pass more than that in several calls. The notes carry only flags and
check state: anything else your application keeps on an entry, such as a reviewer's remark
in `entry.metadata`, is yours to add when you format the prompt.

**On a schedule.** Entries nobody uses are rechecked by the flag maintenance pass, which
also resolves flags whose cause is gone. Run it as a worker. In a generated project, add an
entrypoint to `operations/workers.py`:

```python
from cayu.knowledge.checks import knowledge_check_producer
from cayu.knowledge.flag_maintenance import (
    KnowledgeFlagMaintenance,
    run_knowledge_flag_maintenance_worker,
)

from knowledge.retrieval import KNOWLEDGE_NAMESPACE, build_knowledge_scope


async def run_knowledge_checks(app, stop):
    scope = build_knowledge_scope()
    store, notices = app.knowledge_store, app.notice_store
    maintenance = KnowledgeFlagMaintenance(
        store,
        notices,
        writer=app,
        namespace=KNOWLEDGE_NAMESPACE,
        access_scope=scope,
        producers=[
            knowledge_check_producer(
                app.knowledge_checks,
                store,
                notices,
                namespace=KNOWLEDGE_NAMESPACE,
                access_scope=scope,
            )
        ],
    )
    # How long an unused entry may go unchecked is yours to choose.
    await run_knowledge_flag_maintenance_worker(maintenance, stop, interval_seconds=3600)
```

and declare it in `pyproject.toml`:

```toml
[tool.cayu.workers]
knowledge-checks = "operations.workers:run_knowledge_checks"
```

Check it worked: `cayu worker knowledge-checks --processes 1` runs a pass at once, then
`cayu knowledge flags summary --json` shows what it found. On Cayu Cloud the worker runs as
the Agent's `[worker]`.

When a pass is part of work with its own money limit, say who pays for the agent rechecks
it starts. They are charged to that causal budget instead of the one each check names, and
run under its limits:

```python
from cayu.budgets import BudgetLimit, BudgetReservation
from cayu.knowledge.agent_checks import KnowledgeRecheckCharge

budget = f"weekly-review-{week}"  # its own budget, so the limit counts this week's work only
await maintenance.run(
    rechecks=KnowledgeRecheckCharge(
        budget,
        budget_limits=(
            BudgetLimit.usd(
                left_this_month,
                scope="causal",
                key=budget,
                reservation=BudgetReservation(max_input_tokens=50_000, max_output_tokens=4_000),
            ),
        ),
    )
)
```

The limit counts everything ever charged to that budget, unless it has a `window`. It is a
hard ceiling only while everything charged there runs under this same limit: what other
work spent counts, but reserves nothing against it, so the rechecks in flight can pass it
by their own steps. A budget used for the pass alone avoids that. A recheck the limit refuses counts as can't
tell, and its entry waits for a later pass. `run_knowledge_flag_maintenance_worker` takes
the same `rechecks=`. Check it worked: the recheck's session in `cayu session show
SESSION_ID --json` names the budget it was charged to.

**When a source changes.** When your application knows a source just changed (an upload,
a webhook, a push), it says so, naming the source as a basis item does, and every check
that applies runs at once on the entries resting on it, fresh or not:

```python
from cayu.knowledge.on_change import recheck_knowledge_on_change

report = await recheck_knowledge_on_change(
    app.knowledge_checks,
    app.knowledge_store,
    app,
    kind="reference_row",
    reference="shipping_rates/free_threshold",
    access_scope=build_knowledge_scope(),
    deadline_seconds=20,  # within your handler's own timeout
)
```

From the command line, through the running agent:

```bash
cayu knowledge changed reference_row shipping_rates/free_threshold --deadline-seconds 20
```

Check it worked: the report says how many entries rest on the source and how many were
confirmed, flagged or couldn't be told; when `complete` is false, pass `resume_after` back
as `after` to go on.

## Flag knowledge that rejected work relied on

An entry used in work a person then rejected is probably wrong, but one rejection proves
little. Your application reports each outcome, and sets how many separate ones flag a
revision. Cayu records which revisions each session was shown, so the report needs only the
session that did the work:

```python
from cayu.knowledge.outcomes import RejectedWorkFlags, report_knowledge_outcome

from knowledge.retrieval import KNOWLEDGE_NAMESPACE, build_knowledge_scope

overrides = RejectedWorkFlags(
    app.knowledge_store,
    app.session_store,
    app.notice_store,
    outcomes=2,  # your number; Cayu has none
    namespace=KNOWLEDGE_NAMESPACE,
    access_scope=build_knowledge_scope(),
    writer=app,
)

# When a reviewer rejects the agent's answer to an order:
outcome = await report_knowledge_outcome(
    app,
    session_id=session_id,  # the session that did the work
    key=f"order-{order_id}",  # reports with the same key count once
    evidence="The reviewer removed the discount.",
)
await overrides.flag(outcome.refs)
```

The outcome counts the revisions the model read or was given a preview of: what it read
with `read_knowledge`, what `search_knowledge` answered with, what automatic recall put in
its context, or what `list_knowledge` previewed. Entries `find_knowledge` listed by title
only count when you pass `shown={"text", "preview", "listed"}`.

`overrides.producer()` is the same rule as a producer for the maintenance pass above, which
also counts outcomes reported from the command line:

```bash
cayu knowledge outcomes report --session SESSION_ID --key order-1042 \
  --evidence "The reviewer removed the discount."
cayu knowledge outcomes list ENTRY_ID
```

Check it worked: `cayu knowledge outcomes list ENTRY_ID` lists the outcome, and once the
count is reached, `cayu knowledge flags list` shows the flag. Cayu counts nothing on its own:
with no outcome reported, nothing here runs.

## Let the model flag what it was told is wrong

When a user tells the agent that something it knows is wrong, or its own work shows it,
the model can flag the entry itself with `flag_knowledge`. Add the tool next to the other
knowledge tools; in a generated project that is `build_agent_tools()` in
`tools/registration.py`:

```python
from cayu.tools import FlagKnowledgeTool

tools.append(FlagKnowledgeTool())
```

The model names the exact entry and revision it read, says who showed it is wrong (the
user, or its work) and why, and may give the corrected text. The tool refuses a revision
the session wasn't recently shown, or one that is no longer the entry's current kept
revision. It raises a flag with the reason `reported_wrong`, worded as the agent's report
("The agent reports a user said this is wrong"), so every later use shows "May be out of
date" until a person settles it with the commands above. The model's reason isn't put in
the inbox: it is in the call's result in the session's transcript, and on the proposed
correction, which waits for review (`cayu knowledge list --status pending`, then `cayu
knowledge keep PROPOSAL_ID`). Calling it twice the same way raises one flag and writes one
proposal, and one session raises at most 10 flags in any 24 hours
(`max_flags_per_window=`, `flag_window=`); the model is told when it can flag again.

Under a member's access policy, the model flags only entries that member could write. The
limit rolls, so a session that serves a user for months can raise up to 10 flags a day, about
300 a month.

Tell the model in the agent's prompt when to flag: for example, only after the user says
so plainly, or after it checked the source itself. Check it worked: after the model flags
an entry, `cayu knowledge flags list` shows the flag, and the session's transcript shows
the `flag_knowledge` call's result with the reason the model gave (`reason_text`).

## Let the model revise or retire what it knows

With `revise_knowledge` the model proposes a better text for a kept entry, and with
`retire_knowledge` that an entry goes out of use. Give them the policy `remember_knowledge`
has:

```python
from cayu.tools import RetireKnowledgeTool, ReviseKnowledgeTool

tools.append(ReviseKnowledgeTool(policy=policy))
tools.append(RetireKnowledgeTool(policy=policy))
```

Each needs the entry and revision the model was shown and a reason. By default the change
waits for a person like any proposal (`cayu knowledge list --status pending`), and the entry
stays in use until `cayu knowledge keep PROPOSAL_ID`: that publishes the new text as the
entry's next revision, or archives the entry. The model can change only entries in the
policy's namespace, with its required labels and of its allowed kinds.

With automatic governance your `activation_policy` is asked instead, and a change it activates
is made at once. `request.candidate_retirement` is set for a retirement, with the model's
reason, and `request.expected_revision` names the revision that would be replaced. Write the rule for that
question: one that keeps whatever a model writes lets the model change any entry the policy
covers. A revision a person confirmed with `cayu knowledge confirm` is only ever proposed,
even after a check confirms it again, and after a person's edit that keeps its text (a new
title, kind, metadata, date or basis). After new text or a kept correction, confirm the new
revision to protect it. That protection spares no check.

The model can cite what it saw for and against the change. A source on record against the old
text stays with the new one, and keeps limiting its confidence, until the model cites that
source itself. `RememberKnowledgePolicy(require_change_evidence=True)` refuses a change that
cites nothing.

Keeping such a proposal publishes it as you were shown it, with what still speaks against it
and the limited confidence. To settle the contradiction yourself, write the text you stand
behind with `cayu knowledge edit ENTRY_ID "..." --revision N`: a person's new text has neither
the old evidence nor a confidence that evidence limited. Another title, kind or date, or the
same text again, keeps both.

Check it worked: after the model revises an entry, `cayu knowledge show PROPOSAL_ID` prints
which entry it corrects (or `retires`), why, and how much spoke for and against each text.

## Merge notes that say the same

An agent that remembers things writes the same rule down more than once, in other words.
`KnowledgeConsolidation` looks for such notes and merges them. You name two agents, one that
writes the merged note and one that looks for what is wrong with it, and run a pass whenever
you like. Nothing runs until you do:

```python
from cayu.knowledge.agent_maintenance import (
    agent_maintenance_evaluator,
    agent_maintenance_planner,
)
from cayu.knowledge.consolidation import KnowledgeConsolidation

asks = dict(
    store=knowledge, access_scope=scope, budget="knowledge-merges", timeout_seconds=300, attempts=2
)
consolidation = KnowledgeConsolidation(
    knowledge,
    access_scope=scope,
    planner=agent_maintenance_planner(app, "note-merger", **asks),
    evaluator=agent_maintenance_evaluator(app, "merge-reviewer", **asks),
)
report = await consolidation.run(since=last_since)
last_since = report.since  # Keep it where your schedule keeps its state.
```

`scope` has to allow active and pending notes. Both agents' runs are sessions charged to the
causal budget you name, so your limits for it apply.

Each merge waits in the inbox. `cayu inbox show` and `cayu knowledge show` say what it was made
from. Keep it, and the merged note is kept and the notes it replaces are archived, in one
write. Drop it, and nothing changes; the same merge isn't proposed again until one of the notes
changes.

Try it first with `run(dry_run=True)`. That asks the agents, so it costs what a pass costs, and
writes no knowledge. The real pass then reads the same answers back.

What becomes of a group of notes that look alike (`report.groups`, each with `outcome` and
`reason`):

| Outcome | What happened |
| --- | --- |
| `planned` | A dry run would have proposed this merge |
| `proposed` | The merge waits for a person |
| `applied` | Your policy kept it: the notes it replaces are archived |
| `waiting`, `decided` | The same notes have a merge that waits, or that somebody decided. No model was asked |
| `declined` | The planner says they aren't one note. When only some of them are, the pass asks about those instead |
| `refused` | Your `validate` rule, the evaluator, a check of the pipeline or your policy refused it, or the plan didn't replace every note. A pass looks at it again only when something in the store changed |
| `source_changed` | A note changed after the pass read it. Nothing was merged |
| `too_many_notes`, `too_large` | More than the 50 notes one merge takes, or more text than the pipeline takes. Nothing is cut |
| `attempts_used` | The agents' runs failed as often as `attempts` allows. It is asked again when a note changes |
| `budget_refused` | A budget refused the question. The pass stops there; `report.not_reached` counts the groups it didn't look at |
| `failed` | It couldn't be finished, and a later pass tries again |

**What a pass costs.** With `since` from the last report, a pass over a store where nothing
changed reads one number and ends. Otherwise it reads every note in its scope and compares
them, without a model. It asks the agents only about a group they haven't answered yet, also
when an earlier pass died in between. The pass's own proposals count as a change, so the next
one reads the notes once more and finds everything answered. `since` is `None` when something
is left to finish. Leave `since` out after you change the agents, your rule or the attempts,
because no note changed then.

**Which notes are compared.** Only notes with the same namespace, visibility and labels, since
those decide who can read them: a label that holds a user or a job keeps their notes apart. Of
those, `similarity` says which look alike, by their words unless you give another part. Notes
that are alike through a third one are one group. If groups grow too large, use a stricter one,
such as `LexicalKnowledgeSimilarity` with a higher `word_threshold`. `namespace`, `labels` and
`kinds` narrow the pass.

A new note that looks like the notes of a waiting merge makes a larger group, and so a second
merge beside the first. Keep one, and the next pass closes the other. The same happens when you
edit a note that a waiting merge was made from: the next pass closes that merge, which nobody
could keep any more, and may propose a new one. `report.closed` counts them.

**Your own rule.** `validate` gets the notes and the planned text before the evaluator is
asked, and returns why it refuses the merge, or `None`:

```python
def validate(merge):
    if any("legal" in note.aspects for note in merge.notes):
        return "Legal notes are merged by hand."
```

**Letting a policy decide.** Give `policy`, and in `governance` the automatic mode and the
policy's name and version. It can approve, reject, or leave a merge to a person; see
`cayu guide docs/memory-foundation#policy-governed-maintenance-authority`.
A merge that was left to a person stays with them, also when you add a policy later.

Two passes may run at once, and may both propose. Whichever applies second finds the notes
changed and applies nothing.

A pass only merges. To correct or retire a single note, give an agent on a schedule the tools
of [the section above](#let-the-model-revise-or-retire-what-it-knows).

Check it worked: write the same rule twice in different words, run a pass, and find the merge
with `cayu inbox list`.

## What a call waiting for approval rests on

When a tool call stops for a person's approval in a session that can reach kept knowledge,
Cayu writes down what it rests on in the same checkpoint write that makes it wait: every
revision the session was shown before the request, the store it came from (`store_id`)
and how it was shown. The record never changes afterwards, so a later reader in any
process reads the same list. Read it with
`knowledge_reliance_from_checkpoint(await sessions.load_checkpoint(session_id), approval_id)`
from `cayu.knowledge.reliance`.

`complete` is `False` when the list may be missing something, and `incomplete_because`
says why:

- `unreported_read`: a tool or a context policy took the knowledge store without
  recording what it showed. A tool that records what it shows takes the store with
  `ctx.reported_knowledge_store()`, and a context policy with
  `request.reported_knowledge_store()`, as Cayu's knowledge tools and automatic recall
  do. Whichever
  policy builds a step's context (the agent's, one it hands the step to, or the overflow
  policy) is watched the same way, so no policy needs a declaration.
- `store_unnamed`: a lookup named no store, so its revisions can't be checked.
- `revision_unnamed`: a lookup recorded before lookups named revisions returned entries.
- `inherited`: the session is a fork or a child whose parent is gone, so what the parent
  was shown can't be read.

A fork or a child rests on what its parent was shown before the child began (the parent's
lookups numbered before the child's first event), and so on up the line, so those
revisions are in its record too, each naming the session it was shown in. A fork made at
an earlier point of its source's transcript holds what the source was shown up to the
fork's creation, which can be more than the copied transcript held.

An environment without a knowledge store gets no record.

Not built yet: showing the record on the Inbox card and in `cayu inbox show`, and checking
it when an approved call runs.

## Defaults and the option that changes each

| What | Default | Change it with |
| --- | --- | --- |
| Rechecking | Off: nothing runs until a check is registered. A new project with the `knowledge` capability registers one, for `valid_until` dates | `knowledge_upkeep(app)`, `app.knowledge_checks.register(...)`, or `CayuApp(knowledge_checks=KnowledgeChecks([...]))` |
| Checks at use | On once a check is registered | `KnowledgeChecks(at_use=False)`; a tool's `checks=False`; `AutomaticRecallContextPolicy(check_knowledge=False)` |
| Exemptions | None: every check runs on every entry it applies to | `KnowledgeChecks(exempt_kinds=[...])` and `exempt=` (a rule over the entry) on every trigger; `exempt_at_use=` at use only. Flags already raised still show |
| A recheck that can't finish | The entry is shown marked "Not checked" | `KnowledgeChecks(unchecked="silent")` says nothing; `unchecked="withhold"` hides its text |
| An agent recheck whose model can't tell | Nobody is asked | `KnowledgeChecks(ask_on_cannot_tell=True)` raises one flag on the revision for a person to confirm, edit or archive; what the model is shown stays as `unchecked` says |
| Waiting for that person | The model is not held back | `KnowledgeChecks(ask_wait=timedelta(...))` withholds the revision while its question is open, for at most that long after it was asked; `KnowledgeReviewWaitTool(checks)` lets the model sleep until then |
| While a recheck at use runs | The model waits for the verdict | `KnowledgeChecks(while_rechecking="proceed")`, or a check's own `while_rechecking`: the entry is shown at once, marked "Being rechecked" |
| How long "still correct" lasts | Until what the entry rests on changes: plain checks run on every use (resting a minute after a confirmation, an hour on a scheduled pass), agent rechecks only after a change (not within ten minutes of a confirmation); with no fingerprint, up to a day within a session and at least an hour (a day on a scheduled pass) | `KnowledgeChecks(fresh_for=timedelta(...))` for a time window (at most that long: a check whose watched basis kind just changed runs inside it), or a check's own `fresh_for` (`"every_use"`, `"until_changed"` or a `timedelta`); `KnowledgeChecks(plain_floor=..., recheck_floor=..., unwatched_floor=...)` |
| Scheduled rechecks | Off | A worker running `run_knowledge_flag_maintenance_worker` |
| Agent rechecks at use | Off: not checked, nothing spent | `agent_knowledge_check(at_use="budget" or "session", at_use_wait_seconds=...)` |
| Entries with no basis | Used normally | `KnowledgeBasisRequirement` on the store; `mark_unrecheckable=True` on a tool or recall marks them "Not recheckable" |
| A wrong verdict that knows the fix | Proposed under the application's rule for new knowledge, given as `KnowledgeChecks(governance=..., activation_policy=...)`; with none given, for a person to keep or drop. Shown to the model in place of the wrong text | `KnowledgeChecks(show_proposed=False)` queues the correction for review while withholding both the wrong text and the unreviewed correction from the model; `KnowledgeChecks(wrong="correct")` publishes it as the next revision at once; `wrong="withhold"` writes no correction and hides the text until the flag is settled |
| A correction an agent recheck gives | Proposed for review | `agent_knowledge_check(correct_directly=True)` lets the registry's setting apply |
| Flags shown to the model | On when the app has a notice store | `CayuApp(show_knowledge_flags=False)`; a tool's `flags=False` |
| Rejected work | Nothing counted | The application reports outcomes and sets `RejectedWorkFlags(outcomes=...)` |
| The model flagging an entry it was told is wrong | Off: no such tool | Register `FlagKnowledgeTool()`; its correction is proposed for review, and one session raises at most 10 flags in any 24 hours (`max_flags_per_window=`, `flag_window=`) |
| The model changing a kept entry | Off: no such tool | Register `ReviseKnowledgeTool(policy=...)` or `RetireKnowledgeTool(policy=...)`; a person decides, unless the policy's governance asks your `activation_policy`. A revision a person confirmed is only proposed |
| Merging notes that say the same | Off: nothing runs | Run `KnowledgeConsolidation(...).run()` on a schedule; a person decides each merge, unless you give a `policy` |

Not built yet: pausing a session to ask a person about a flag.

## Reference

Every behaviour here, with its bounds and edge cases, is described in Cayu's
`cayu guide docs/memory-foundation`: `cayu guide docs/memory-foundation#knowledge-flags`,
`cayu guide docs/memory-foundation#what-knowledge-rests-on`,
`cayu guide docs/memory-foundation#checking-knowledge-against-what-it-rests-on`,
`cayu guide docs/memory-foundation#flagging-knowledge-when-work-that-relied-on-it-is-rejected`
and `cayu guide docs/memory-foundation#letting-the-model-flag-knowledge-it-was-told-is-wrong`.
Storing and searching knowledge is `cayu guide references#knowledge`.
