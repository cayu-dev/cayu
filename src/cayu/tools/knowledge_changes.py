"""``revise_knowledge`` and ``retire_knowledge``: the model changes a kept entry it was shown.

``remember_knowledge`` writes new notes and ``flag_knowledge`` marks a kept one as doubtful.
With these a model replaces a kept entry with a better one, or takes it out of use, each
with a reason. Both follow the same ``RememberKnowledgePolicy`` as ``remember_knowledge``:

- by default the change waits for a person as one pending proposal
  (``cayu.knowledge.corrections``), and the entry stays as it is. ``cayu knowledge keep``
  publishes the new text as the entry's next revision, or archives the entry;
- with automatic or autonomous ``governance`` the application's ``activation_policy`` is
  asked (``KnowledgeActivationRequest.expected_revision`` and ``candidate_retirement`` say
  what for). When it activates, the change is made at once, recorded with the reason, the session
  and the decision; when it rejects, nothing is written.

A revision a person confirmed is never changed without a person: the change is proposed
whatever the policy says. The tools act only on a revision this session was recently shown,
while it is the entry's current kept one, and only on an entry the policy would let the model
write: in its namespace, with its required labels, of an allowed kind. The same call again
changes nothing more and answers the same.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, ClassVar, Literal

from cayu._validation import copy_json_value
from cayu.knowledge._change_evidence import (
    CONTRADICTED_BY,
    ChangeEvidence,
    change_evidence,
    confidence_asked_for,
    entry_loader,
    evidence_change_note,
    evidence_of,
    named_sources,
    rated_confidence,
    same_sources,
)
from cayu.knowledge._model_retirements import settle_model_knowledge_retirement
from cayu.knowledge.access import knowledge_not_admitted
from cayu.knowledge.activation_contracts import KnowledgeGovernanceMode
from cayu.knowledge.checks import (
    KnowledgeBasisRefresh,
    KnowledgeCorrection,
    current_knowledge_checks,
)
from cayu.knowledge.corrections import (
    KNOWLEDGE_RETIREMENT,
    KNOWLEDGE_REVISION,
    ModelCorrectionOutcome,
    knowledge_correction_applied,
    knowledge_correction_id,
    model_correction_author,
    rests_on_what_was_given,
    settle_model_knowledge_correction,
)
from cayu.knowledge.evidence_confidence import (
    KNOWLEDGE_CONFIDENCE_METADATA_KEY,
    requested_confidence,
    unit_confidence,
)
from cayu.knowledge.flags import StoreFlags
from cayu.knowledge.governance import KnowledgeActivationPolicy
from cayu.knowledge.maintenance import (
    MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES,
    KnowledgeContradictionEvidence,
)
from cayu.knowledge.outcomes import _current_knowledge_session_reads
from cayu.knowledge.records import (
    MAX_KNOWLEDGE_REVISION,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.tools._cited_evidence import (
    CITED_SOURCE_SCHEMA,
    CitedEntryUnreadable,
    CitedSource,
    CountsAsEvidence,
    cited_evidence,
    cited_sources,
    supporting_sources_that_count,
)
from cayu.tools._errors import structured_invalid_arguments, tool_argument_validation
from cayu.tools._knowledge_change import (
    CHANGE_SHOWN,
    MAX_CHANGE_REASON_CHARS,
    bounded,
    confirmed_by_person,
    current_entry,
    reason_arg,
    refusal,
    revision_arg,
    writes_refused,
)
from cayu.tools._redaction import active_secret_redactor
from cayu.tools._terminal_bounds import (
    DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
    bounded_terminal_result,
    spec_with_terminal_payload_bound,
)
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.display import ToolDisplay
from cayu.tools.knowledge import (
    DEFAULT_REMEMBER_KNOWLEDGE_MAX_BYTES,
    MAX_REMEMBER_KNOWLEDGE_MAX_BYTES,
    RememberKnowledgePolicy,
    RememberKnowledgeTool,
    _copy_remember_knowledge_policy,
    _knowledge_not_admitted_result,
    _missing_knowledge_store_result,
    _optional_arg_string,
    _optional_basis_args,
    _policy_for_running_agent,
    _remember_existing_entry_is_live,
    _require_arg_string,
    _require_knowledge_store,
    _validate_bounded_positive_int,
)

_LOG = logging.getLogger(__name__)
_STORE_METHODS = ("get_entry",)
# Where an archive the model made says which tool made it, beside the reviewer's decision.
_RETIRED_BY = "retired_by"

#: What became of a change: it waits for a person, was made, was turned down by the
#: application's rule or by a person, was proposed otherwise before, changes nothing, or
#: couldn't be written.
KnowledgeChangeOutcome = Literal[
    "proposed", "applied", "rejected", "already_proposed", "dropped", "unchanged", "not_written"
]

_ENTRY_PROPERTIES: dict[str, Any] = {
    "entry_id": {
        "type": "string",
        "minLength": 1,
        "pattern": "\\S",
        "description": "The id of the knowledge entry you were shown.",
    },
    "revision": {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_KNOWLEDGE_REVISION,
        "description": "The exact revision you were shown.",
    },
    "reason": {
        "type": "string",
        "minLength": 1,
        "maxLength": MAX_CHANGE_REASON_CHARS,
        "pattern": "\\S",
        "description": (
            "One or two sentences on why, for whoever reviews it, without personal details "
            "such as names, contact details or account numbers."
        ),
    },
}


async def _reviewed(store: Any, entry_id: str) -> KnowledgeEntry | None:
    """``entry_id`` as a reviewer of this scope reads it, archived too, or ``None`` when it
    can't be read. Then a change is only proposed: ``settle_model_knowledge_correction``
    makes none at once unless it can tell that nobody decided on it before."""

    try:
        found = await store.get_review_entry(entry_id)
    except asyncio.CancelledError:
        raise
    except Exception as error:
        _LOG.info("%r couldn't be read as its reviewer: %s", entry_id, type(error).__name__)
        return None
    return found if isinstance(found, KnowledgeEntry) else None


class _ChangeKnowledgeTool(Tool):
    """What revising and retiring share: the policy, the checks and the answer."""

    #: What the tool asks for, as a proposal's record names it; also the flag-free reason
    #: code that, with the revision, gives the proposal its id.
    _change: ClassVar[str]
    _nothing: ClassVar[str]

    #: Whether the entry leaves its evidence behind, so that what speaks against it is kept.
    _carries: ClassVar[bool] = True
    #: The evidence arguments the tool takes.
    _cites: ClassVar[str] = "`supporting` or `contradicting`"

    def __init__(
        self,
        spec: ToolSpec | None = None,
        *,
        policy: RememberKnowledgePolicy | dict[str, Any] | None = None,
        activation_policy: KnowledgeActivationPolicy | None = None,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        """``policy`` is ``remember_knowledge``'s: its ``governance`` says who decides, and its
        namespace, required labels and allowed kinds which entries the model may change.
        ``activation_policy`` is the rule automatic and autonomous governance ask. Give it
        only when it is written for this question too: a rule that keeps whatever a model
        writes lets the model change any such entry it was shown. ``refuse_similar``,
        ``pending_caps`` and ``copy_session_labels`` are about new notes and do nothing here."""

        self._policy = (
            RememberKnowledgePolicy() if policy is None else _copy_remember_knowledge_policy(policy)
        )
        if activation_policy is not None and not callable(
            getattr(activation_policy, "decide_activation", None)
        ):
            raise TypeError("activation_policy must implement `decide_activation`.")
        if self._policy.governance.mode is KnowledgeGovernanceMode.REVIEWED:
            if activation_policy is not None:
                raise ValueError("Reviewed governance cannot configure an activation policy.")
        elif activation_policy is None:
            raise ValueError("Automatic and autonomous governance require activation_policy.")
        self._activation_policy = activation_policy
        super().__init__(
            spec=spec_with_terminal_payload_bound(
                type(self).spec if spec is None else spec,
                max_terminal_payload_bytes,
                default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
            )
        )

    @property
    def _publish_arguments(self) -> bool:
        """Keep the reason and the text out of terminal audit and transcript projections, as
        ``remember_knowledge`` keeps its text."""

        return False

    @property
    def retain_arguments_for_model(self) -> bool:
        return True

    def _replacement(
        self, args: dict, ctx: ToolContext
    ) -> tuple[str | None, str | None, tuple[KnowledgeBasisRefresh, ...] | None]:
        """The new text, title and basis the call gives; none for a retirement."""

        return None, None, None

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        store = _require_knowledge_store(ctx, methods=_STORE_METHODS, tool_name=self.spec.name)
        if store is None:
            return _missing_knowledge_store_result()
        if await knowledge_not_admitted("read"):
            return _knowledge_not_admitted_result()
        with tool_argument_validation():
            ref = revision_arg(args)
            text, title, basis = self._replacement(args, ctx)
            cited = cited_sources(args)
            requested = self._confidence(args)
            # Stored on the change and shown to whoever reviews it.
            reason = bounded(
                active_secret_redactor(ctx).redact_text(reason_arg(args)),
                MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES,
            )
        session = _current_knowledge_session_reads()
        if session is None:
            return self._refused("shown_unknown", ref, "what you were shown can't be told here.")
        if not await session.was_shown(ref, CHANGE_SHOWN):
            return self._refused(
                "not_shown",
                ref,
                f"revision {ref.revision} of {ref.entry_id!r} wasn't shown to you recently in "
                "this session. Read it again with read_knowledge, then decide.",
            )
        entry = await current_entry(store, ref.entry_id)
        if entry is not None and entry.status is KnowledgeStatus.PENDING:
            return self._refused(
                "proposal",
                ref,
                f"{ref.entry_id!r} waits for review, so it isn't kept knowledge yet. A person "
                "keeps or drops it; tell the user what is wrong with it.",
            )
        if (
            entry is None
            or entry.status is not KnowledgeStatus.ACTIVE
            or entry.revision != ref.revision
        ):
            if await self._made_before(
                store, entry, ref, text, title, basis, cited=cited, requested=requested
            ):
                return self._result(ref, "applied", reason, replayed=True)
            return self._refused(
                "not_current",
                ref,
                f"revision {ref.revision} of {ref.entry_id!r} is no longer the entry's current "
                "kept revision. Read it again and decide on what it says now.",
            )
        policy = _policy_for_running_agent(self._policy)
        if not _policy_covers(policy, entry):
            return self._refused(
                "outside_policy",
                ref,
                f"{ref.entry_id!r} isn't among the entries you may change here. Tell the user "
                "what should change.",
            )
        if text is not None and policy.require_basis and not (basis or entry.basis):
            return self._refused(
                "basis_required", ref, "say what the new text rests on, in `basis`."
            )
        if policy.require_change_evidence and not cited:
            return self._refused(
                "evidence_required",
                ref,
                f"say what you saw that speaks for this, in {self._cites}.",
            )
        if any(source.is_entry and source.reference == ref.entry_id for source in cited):
            return self._refused(
                "cited_itself", ref, "an entry says nothing for or against itself. Leave it out."
            )
        # A proposal is a new entry with this one's labels.
        denied = await writes_refused(ref, "create", entry.labels, nothing=self._nothing)
        if denied is not None:
            return denied
        correction = KnowledgeCorrection(
            text=entry.text if text is None else text,
            title=title,
            basis=basis,
            session_id=ctx.session_id,
        )
        proposal_id = knowledge_correction_id(ref, self._change)
        binding = current_knowledge_checks()
        flags = (
            []
            if binding is None or binding.notices is None
            else [await StoreFlags.of(binding.notices, store, writer=binding.writer)]
        )
        confirmed = await confirmed_by_person(flags, store, ref)
        # What the call cites is recorded now; what stays from the old text keeps its date.
        dated = entry.model_copy(update={"updated_at": datetime.now(UTC)})
        try:
            support = await change_evidence(
                store, entry, cited_evidence(cited, dated), carry=self._carries
            )
            earlier = await self._proposed_before(
                store, proposal_id, correction, entry, support, requested
            )
            if earlier is None:
                support = await self._rated(store, entry, support, cited, requested)
        except CitedEntryUnreadable as unread:
            return self._refused(
                "cited_entry",
                ref,
                f"there is no entry {unread.source.reference} at revision "
                f"{unread.source.version} that this session can read. Cite entries as "
                "read_knowledge or search_knowledge shows them, or leave this one out.",
            )
        except Exception as error:
            _LOG.info(
                "%s couldn't weigh the evidence of %s@%d: %s",
                self.spec.name,
                entry.id,
                entry.revision,
                type(error).__name__,
            )
            return self._refused(
                "evidence_unknown", ref, "what speaks for and against it couldn't be read."
            )
        if earlier is not None:
            return self._result(
                ref,
                earlier,
                reason,
                proposal_id=proposal_id,
                person_confirmed=confirmed,
                replayed=earlier == "proposed",
                evidence=support,
            )

        async def may_change() -> bool:
            # Read again just before a direct change: a person may have confirmed the
            # revision, or the work lost its knowledge writes, since the checks above.
            return (
                not await confirmed_by_person(flags, store, ref)
                and await writes_refused(ref, "modify", entry.labels, nothing=self._nothing) is None
            )

        decides = policy.governance.mode is not KnowledgeGovernanceMode.REVIEWED and not confirmed
        asked: dict[str, Any] = {
            "tool": self.spec.name,
            "evidence": KnowledgeContradictionEvidence(source="agent", summary=reason),
            "at": datetime.now(UTC),
            "author": model_correction_author(ctx.agent_name or policy.default_created_by),
            "governance": policy.governance if decides else None,
            "activation_policy": self._activation_policy if decides else None,
            "support": support,
        }
        outcome = await self._settle(store, entry, correction, reason, ctx, asked, may_change)
        if outcome == "applied":
            # What was asked about the revision is settled: it is no longer the current one.
            for listed in flags:
                for flag in (await listed.current([ref], statuses=("open",))).get(ref, []):
                    await listed.resolve(ref, flag.reason)
        return self._result(
            ref,
            outcome,
            reason,
            proposal_id=proposal_id,
            person_confirmed=confirmed,
            evidence=support,
        )

    def _confidence(self, args: dict) -> float | None:
        """The confidence the call states; none for a retirement."""

        return None

    async def _rated(
        self,
        store: Any,
        entry: KnowledgeEntry,
        support: ChangeEvidence,
        cited: tuple[CitedSource, ...],
        requested: float | None,
    ) -> ChangeEvidence:
        """``support`` once every cited entry could be read; a revision weighs it too."""

        await supporting_sources_that_count(
            cited, entry_loader(store), is_live=_remember_existing_entry_is_live, counts=None
        )
        return support

    async def _proposed_before(
        self,
        store: Any,
        proposal_id: str,
        correction: KnowledgeCorrection,
        entry: KnowledgeEntry,
        support: ChangeEvidence,
        requested: float | None,
    ) -> KnowledgeChangeOutcome | None:
        """What this revision's earlier proposal by this tool means for this call: the same
        one still waiting (``proposed``), another, or one a person turned down."""

        found = await _reviewed(store, proposal_id)
        if found is None:
            return None
        if found.status is KnowledgeStatus.ARCHIVED:
            return "dropped"
        title = entry.title if correction.title is None else correction.title
        waits_alike = (
            (found.text, found.title) == (correction.text, title)
            and found.status is KnowledgeStatus.PENDING
            and rests_on_what_was_given(found, entry, correction.basis)
            and self._asked_alike(found, entry, requested)
            and same_sources(await evidence_of(store, found), support.rows)
        )
        return "proposed" if waits_alike else "already_proposed"

    def _asked_alike(
        self, written: KnowledgeEntry, replaced: KnowledgeEntry, requested: float | None
    ) -> bool:
        """Whether ``written`` was asked for with this confidence in place of ``replaced``."""

        return True

    async def _made_before(
        self,
        store: Any,
        entry: KnowledgeEntry | None,
        ref: KnowledgeRevisionRef,
        text: str | None,
        title: str | None,
        basis: tuple[KnowledgeBasisRefresh, ...] | None,
        *,
        cited: tuple[CitedSource, ...],
        requested: float | None,
    ) -> bool:
        """Whether this same call already changed the entry past ``ref``."""

        raise NotImplementedError

    async def _settle(
        self,
        store: Any,
        entry: KnowledgeEntry,
        correction: KnowledgeCorrection,
        reason: str,
        ctx: ToolContext,
        asked: dict[str, Any],
        may_change: Callable[[], Awaitable[bool]],
    ) -> ModelCorrectionOutcome:
        """Propose the change, or make it once the application's rule agrees."""

        raise NotImplementedError

    def _refused(self, code: str, ref: KnowledgeRevisionRef, why: str) -> ToolResult:
        return refusal(code, ref, f"{self._nothing}: {why}")

    def _result(
        self,
        ref: KnowledgeRevisionRef,
        outcome: KnowledgeChangeOutcome,
        reason: str,
        *,
        proposal_id: str | None = None,
        person_confirmed: bool = False,
        replayed: bool = False,
        evidence: ChangeEvidence | None = None,
    ) -> ToolResult:
        retires = self._change == KNOWLEDGE_RETIREMENT
        what = "retirement" if retires else "revision"
        waiting = proposal_id if outcome in ("proposed", "already_proposed", "dropped") else None
        line = {
            "proposed": (
                f"Your {what} of {ref.entry_id!r} waits for review as {proposal_id}. The entry "
                "stays as it is until a person keeps your proposal."
            ),
            "already_proposed": (
                f"{self._nothing}: another {what} of this revision was proposed before, as "
                f"{proposal_id}. Tell the user what else should change."
            ),
            "dropped": (
                f"{self._nothing}: a person already decided on a {what} of this revision "
                f"({proposal_id}) and the entry stands. Tell the user if you still think it "
                "should change."
            ),
            "applied": (
                f"Retired {ref.entry_id!r}; it is no longer used."
                if retires
                else f"{ref.entry_id!r} now says this, as revision {ref.revision + 1}."
            ),
            "rejected": f"{self._nothing}: the application's rule turned it down.",
            "unchanged": (
                f"{self._nothing}: the entry already says this. What you cite is recorded only "
                "with another text."
            ),
            "not_written": (
                f"{self._nothing}: the store couldn't write it. Tell the user what should change."
            ),
        }[outcome]
        if person_confirmed and outcome == "proposed":
            line += " A person confirmed this revision, so only a person changes it."
        changed = (
            evidence.record()
            if evidence is not None and not replayed and outcome in ("proposed", "applied")
            else {}
        )
        note = evidence_change_note(changed, retires=retires)
        if note is not None:
            line += f" {note}"
        return ToolResult(
            content=line,
            structured={
                "entry_id": ref.entry_id,
                "revision": ref.revision,
                "outcome": outcome,
                # What the model gave, redacted, as the change records it.
                "reason": reason,
                "proposal_id": waiting,
                "new_revision": ref.revision + 1 if outcome == "applied" else None,
                "person_confirmed": person_confirmed,
                "replayed": replayed,
                **changed,
            },
            is_error=outcome in ("already_proposed", "dropped", "rejected", "not_written"),
        )


class ReviseKnowledgeTool(_ChangeKnowledgeTool):
    """The model replaces the text of a kept entry it was shown, with a reason.

    The new revision keeps the entry's id, kind, labels and dates. It rests on ``basis``, or
    on the same sources, to be checked again. What supported the old text stays with the old
    revision. What contradicts it goes along, and keeps limiting the confidence, until a call
    names that source itself, on either side (``cayu.knowledge._change_evidence``).
    """

    _change = KNOWLEDGE_REVISION
    _nothing = "Nothing was revised"
    spec = ToolSpec(
        display=ToolDisplay(verb="Revised", noun="knowledge entry", plural="knowledge entries"),
        name="revise_knowledge",
        parallel_safe=False,
        # One proposal or one next revision per revision named, whoever asks again.
        effect=ToolEffect.IDEMPOTENT,
        description=(
            "Replace a kept knowledge entry you were shown with a better text, when you know "
            "what it should say. Give the exact entry_id and revision you were shown, the "
            "whole new text and why, and cite what you saw for and against it: what "
            "supported the old text isn't carried over, and what contradicted it is until you "
            "cite it yourself. Unless the application decides by itself, it waits for a "
            "person and the entry stays as it is until then. Use this instead of remembering "
            "a second note about the same thing."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                **_ENTRY_PROPERTIES,
                "text": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "The whole entry as it should read.",
                },
                "title": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Optional: a new title.",
                },
                "basis": {
                    **RememberKnowledgeTool.spec.input_schema["properties"]["basis"],
                    "description": (
                        "Optional list of what the new text rests on, in place of the entry's "
                        "sources: the files, symbols, records or documents you checked it "
                        "against."
                    ),
                },
                "supporting": {
                    "type": "array",
                    "description": "Optional list of sources you saw that support the new text.",
                    "items": CITED_SOURCE_SCHEMA,
                },
                "contradicting": {
                    "type": "array",
                    "description": (
                        "Optional list of sources you saw that speak against the new text. Cite "
                        "them even when you still think it holds."
                    ),
                    "items": CITED_SOURCE_SCHEMA,
                },
            },
            "required": ["entry_id", "revision", "text", "reason"],
        },
    )

    def __init__(
        self,
        spec: ToolSpec | None = None,
        *,
        policy: RememberKnowledgePolicy | dict[str, Any] | None = None,
        activation_policy: KnowledgeActivationPolicy | None = None,
        counts_as_evidence: CountsAsEvidence | None = None,
        max_text_bytes: int = DEFAULT_REMEMBER_KNOWLEDGE_MAX_BYTES,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        """As ``RememberKnowledgeTool``: ``policy`` and ``activation_policy`` decide,
        ``counts_as_evidence`` says which cited entries count under the policy's
        ``evidence_confidence``, and a new text is at most ``max_text_bytes``."""

        if counts_as_evidence is not None and not callable(counts_as_evidence):
            raise TypeError("counts_as_evidence must be callable.")
        self._counts_as_evidence = counts_as_evidence

        self._max_text_bytes = _validate_bounded_positive_int(
            max_text_bytes, "max_text_bytes", maximum=MAX_REMEMBER_KNOWLEDGE_MAX_BYTES
        )
        super().__init__(
            spec,
            policy=policy,
            activation_policy=activation_policy,
            max_terminal_payload_bytes=max_terminal_payload_bytes,
        )
        rule = self._policy.evidence_confidence
        if counts_as_evidence is not None and rule is None:
            raise ValueError("counts_as_evidence requires the policy's evidence_confidence.")
        if rule is not None:
            schema = copy_json_value(self.spec.input_schema, "input_schema")
            schema.setdefault("properties", {})["confidence"] = {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": (
                    "Optional: how sure you are that the new text holds, from 0 to 1. It is "
                    "lowered to what the cited evidence supports."
                ),
            }
            self.spec = self.spec.model_copy(update={"input_schema": schema})
            self._validate_spec()

    def _confidence(self, args: dict) -> float | None:
        if self._policy.evidence_confidence is None or args.get("confidence") is None:
            return None
        return unit_confidence(args["confidence"], "confidence")

    async def _rated(
        self,
        store: Any,
        entry: KnowledgeEntry,
        support: ChangeEvidence,
        cited: tuple[CitedSource, ...],
        requested: float | None,
    ) -> ChangeEvidence:
        counted = await supporting_sources_that_count(
            cited,
            entry_loader(store),
            is_live=_remember_existing_entry_is_live,
            counts=self._counts_as_evidence,
        )
        rated = rated_confidence(
            entry,
            support,
            requested=requested,
            rule=self._policy.evidence_confidence,
            counted=counted,
        )
        return replace(support, rated=rated)

    def _asked_alike(
        self, written: KnowledgeEntry, replaced: KnowledgeEntry, requested: float | None
    ) -> bool:
        asked = confidence_asked_for(replaced, requested, self._policy.evidence_confidence)
        # Without one the revision has none, or the application's own number.
        return (
            KNOWLEDGE_CONFIDENCE_METADATA_KEY not in written.metadata
            if asked is None
            else requested_confidence(written) == asked
        )

    def _replacement(
        self, args: dict, ctx: ToolContext
    ) -> tuple[str | None, str | None, tuple[KnowledgeBasisRefresh, ...] | None]:
        text = _require_arg_string(args, "text")
        if len(text.encode("utf-8")) > self._max_text_bytes:
            raise ValueError(f"`text` must be at most {self._max_text_bytes} bytes.")
        title = _optional_arg_string(args, "title")
        items = _optional_basis_args(args, "basis")
        basis = tuple(KnowledgeBasisRefresh(**item) for item in items) or None
        # The record's own bounds on a title, before anything is read.
        KnowledgeCorrection(text=text, title=title, basis=basis, session_id=ctx.session_id)
        return text, title, basis

    async def _made_before(
        self,
        store: Any,
        entry: KnowledgeEntry | None,
        ref: KnowledgeRevisionRef,
        text: str | None,
        title: str | None,
        basis: tuple[KnowledgeBasisRefresh, ...] | None,
        *,
        cited: tuple[CitedSource, ...],
        requested: float | None,
    ) -> bool:
        applied = None if entry is None else knowledge_correction_applied(entry)
        if (
            entry is None
            or entry.status is not KnowledgeStatus.ACTIVE
            or applied is None
            or applied.applied_by != "model"
            or applied.check_id != self.spec.name
            or (applied.corrected, applied.reason) != (ref, self._change)
            or entry.text != text
        ):
            return False
        # What the call left out came from the revision it replaced.
        replaced = await store.get_entry(ref.entry_id, revision=ref.revision)
        if not (
            isinstance(replaced, KnowledgeEntry)
            and entry.title == (replaced.title if title is None else title)
            and rests_on_what_was_given(entry, replaced, basis)
            and self._asked_alike(entry, replaced, requested)
        ):
            return False
        try:
            support = await change_evidence(store, replaced, cited_evidence(cited, replaced))
            return same_sources(await evidence_of(store, entry), support.rows)
        except Exception as error:
            _LOG.info("The evidence of %r couldn't be read: %s", entry.id, type(error).__name__)
            return False

    async def _settle(
        self,
        store: Any,
        entry: KnowledgeEntry,
        correction: KnowledgeCorrection,
        reason: str,
        ctx: ToolContext,
        asked: dict[str, Any],
        may_change: Callable[[], Awaitable[bool]],
    ) -> ModelCorrectionOutcome:
        return await settle_model_knowledge_correction(
            store,
            entry,
            correction,
            reason=self._change,
            title=reason,
            change=self._change,
            may_publish=may_change,
            **asked,
        )


class RetireKnowledgeTool(_ChangeKnowledgeTool):
    """The model takes a kept entry it was shown out of use, with a reason.

    The entry is archived as ``cayu knowledge archive`` does it: its revisions stay, with who
    retired it and why, and nothing finds it any more.
    """

    _change = KNOWLEDGE_RETIREMENT
    _nothing = "Nothing was retired"
    _carries = False
    _cites = "`contradicting`"
    spec = ToolSpec(
        display=ToolDisplay(verb="Retired", noun="knowledge entry", plural="knowledge entries"),
        name="retire_knowledge",
        parallel_safe=False,
        effect=ToolEffect.IDEMPOTENT,
        description=(
            "Take a kept knowledge entry you were shown out of use, when it no longer holds "
            "and there is nothing better to say in its place. Give the exact entry_id and "
            "revision you were shown and why, and cite what you saw against it. Unless the "
            "application decides by itself, it waits for a person and the entry stays in use "
            "until then. If you know what the entry should say instead, revise it."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                **_ENTRY_PROPERTIES,
                "contradicting": {
                    "type": "array",
                    "description": "Optional list of sources you saw that speak against the entry.",
                    "items": CITED_SOURCE_SCHEMA,
                },
            },
            "required": ["entry_id", "revision", "reason"],
        },
    )

    async def _made_before(
        self,
        store: Any,
        entry: KnowledgeEntry | None,
        ref: KnowledgeRevisionRef,
        text: str | None,
        title: str | None,
        basis: tuple[KnowledgeBasisRefresh, ...] | None,
        *,
        cited: tuple[CitedSource, ...],
        requested: float | None,
    ) -> bool:
        from cayu.storage._knowledge_rejection import ARCHIVE_METADATA_KEY

        found = await _reviewed(store, ref.entry_id)
        if (
            found is None
            or found.status is not KnowledgeStatus.ARCHIVED
            or found.revision != ref.revision + 1
        ):
            return False
        decision = found.metadata.get(ARCHIVE_METADATA_KEY)
        annotations = decision.get("annotations") if isinstance(decision, dict) else None
        return (
            isinstance(annotations, dict)
            and annotations.get(_RETIRED_BY) == self.spec.name
            and annotations.get(CONTRADICTED_BY, []) == named_sources(cited_evidence(cited, found))
        )

    async def _settle(
        self,
        store: Any,
        entry: KnowledgeEntry,
        correction: KnowledgeCorrection,
        reason: str,
        ctx: ToolContext,
        asked: dict[str, Any],
        may_change: Callable[[], Awaitable[bool]],
    ) -> ModelCorrectionOutcome:
        async def retire(decision: dict[str, Any]) -> bool:
            against = named_sources(asked["support"].rows)
            return await self._retire(store, entry, reason, ctx, decision, against)

        return await settle_model_knowledge_retirement(
            store,
            entry,
            session_id=ctx.session_id,
            retire=retire,
            may_retire=may_change,
            **asked,
        )

    async def _retire(
        self,
        store: Any,
        entry: KnowledgeEntry,
        reason: str,
        ctx: ToolContext,
        decision: dict[str, Any],
        against: list[dict[str, str | None]],
    ) -> bool:
        """Archive the revision as ``cayu knowledge archive`` does, in the agent's name."""

        from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

        raw, scope = store.knowledge_check_identity()
        material = json.dumps([entry.id, entry.revision], ensure_ascii=False)
        try:
            await KnowledgeReviewWorkflow(raw, access_scope=scope).archive_reviewed(
                entry.id,
                expected_revision=entry.revision,
                operation_id="retire_knowledge_"
                + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32],
                reviewer_identity=ctx.agent_name or self._policy.default_created_by,
                reviewer_version=self.spec.name,
                reason=reason,
                annotations={
                    _RETIRED_BY: self.spec.name,
                    "session_id": ctx.session_id,
                    "activation": decision,
                    **({CONTRADICTED_BY: against} if against else {}),
                },
            )
        except Exception as error:
            # A store that can't archive this way, a scope that can't write it, or an entry
            # that changed meanwhile.
            _LOG.info(
                "%s couldn't archive %s@%d: %s",
                self.spec.name,
                entry.id,
                entry.revision,
                type(error).__name__,
            )
            return False
        return True


def _policy_covers(policy: RememberKnowledgePolicy, entry: KnowledgeEntry) -> bool:
    """Whether ``policy`` would let the model write an entry like this one."""

    return (
        entry.namespace == policy.default_namespace
        and all(entry.labels.get(key) == value for key, value in policy.require_labels.items())
        and (policy.allowed_kinds is None or entry.kind in policy.allowed_kinds)
    )


__all__ = ["KnowledgeChangeOutcome", "RetireKnowledgeTool", "ReviseKnowledgeTool"]
