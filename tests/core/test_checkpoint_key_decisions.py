"""Every key the runtime keeps in a session's checkpoint is decided: at rest, or work.

A proposal nobody can answer any more is closed, and a question asked again, only when
nothing in the checkpoint may still be work. An undecided key counts as work, so forgetting
one leaves such a session waiting for ever. This finds the keys in the source.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path

import pytest

import cayu
from cayu.runtime._failed_session_debts import (
    DEBT_CHECKPOINT_KEYS,
    FAILED_SESSION_RULES,
    OTHER_CHECKPOINT_KEYS,
)
from cayu.runtime._session_abandonment import (
    _AT_REST_CHECKPOINT_KEYS,
    _AT_REST_WHEN,
    _WORK_CHECKPOINT_KEYS,
    held_work,
)

# What the scan also finds, in a record that isn't a session's checkpoint or that is inside one.
NOT_CHECKPOINT_KEYS = frozenset(
    {
        # In a stop's payload, which is kept under ``pending_session_interrupt``.
        "ambiguous_user_input_supersession_intent",
        "approval_close_intent",
        "interruption_origin",
        "session_run_operation_id",
        "user_input_supersession_intent",
        # In ``context_compaction``, or a compaction call's or failure's payload.
        "_cayu_automatic_compaction_failure_disposition",
        "_cayu_compaction_provider_failure",
        "_cayu_context_build_termination_diagnostics",
        "compacted_transcript_cursor",
        "compaction_attempt_id",
        "compaction_model_calls_unrepresented",
        "handed_over",
        "no_progress",
        "progress",
        "summary_start",
        # In ``incomplete_session_recovery_claim``.
        "lost_run_epoch",
        "run_epoch",
        # In ``pending_completion_finalization``.
        "turn_completed",
        # In its ``discarded`` and in ``settled_copy_back``.
        "interaction_id",
        # In a pause's or a stored model completion's payload.
        "assistant_message_state",
        "assistant_publication",
        "options",
        "publish_arguments",
        "quarantined_assistant_message",
        "question",
        "tool_calls",
        "tool_exposure",
        "tool_name",
        # In a pending action's projection.
        "__cayu_pending_source_linkage__",
        "__cayu_terminal_result_valid__",
        "stored_decision",
        # In a session's, an event's or a tool policy's metadata, or a task's failure.
        "cayu:approval_gate",
        "cayu:approved_arguments_reauthorization",
        "cayu:business_approval",
        "cayu:dry_run",
        "cayu:execution_profile",
        "cayu:fork_execution_profile",
        "cayu:fork_source_snapshot",
        "cayu:model_target_projection",
        "cayu:prompt_anatomy_transition",
        "cayu:runtime_build_provenance",
        "cayu:taint_labels",
        "cayu:tool_policy_reauthorization",
        "cayu_scrub",
        # A held call's plan, inside ``pending_tool_round``: as long as it is there, that is work.
        "held_tool_call_replaces",
        "runtime_task_failure",
    }
)

_CHECKPOINT = re.compile(r"(^|_)checkpoint$")
_KEY_CONSTANT = re.compile(r"^_*[A-Z][A-Z0-9_]*_KEY$")


def _name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else getattr(node, "attr", "")


def _is_checkpoint(node: ast.AST) -> bool:
    if isinstance(node, ast.BoolOp):  # ``checkpoint or {}``
        return _is_checkpoint(node.values[0])
    return _CHECKPOINT.search(_name(node)) is not None


def _keys_in(sources: dict[str, str]) -> dict[str, set[str]]:
    """Each key with the places that use it as one of a session's checkpoint."""

    trees = {name: ast.parse(text) for name, text in sources.items()}
    constants: dict[str, set[str]] = defaultdict(set)
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign | ast.AnnAssign):
                target = node.targets[0] if isinstance(node, ast.Assign) else node.target
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    constants[_name(target)].add(node.value.value)
    found: dict[str, set[str]] = defaultdict(set)
    for name, values in constants.items():
        if re.search(r"CHECKPOINT\w*_KEY$", name):
            for value in values:
                found[value].add(name)

    def use(key: ast.AST | None, place: str, *, literal: bool) -> None:
        if literal and isinstance(key, ast.Constant) and isinstance(key.value, str):
            found[key.value].add(place)
        elif key is not None and _KEY_CONSTANT.match(_name(key)):
            for value in constants.get(_name(key), ()):
                found[value].add(place)

    for file, tree in trees.items():
        for node in ast.walk(tree):
            place = f"{file}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.Subscript):
                # A write through a constant counts whatever the copy is called.
                known = _is_checkpoint(node.value)
                if known or isinstance(node.ctx, ast.Store):
                    use(node.slice, place, literal=known)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                known = _is_checkpoint(node.func.value)
                if node.args and (
                    (known and node.func.attr in {"get", "pop"}) or node.func.attr == "setdefault"
                ):
                    use(node.args[0], place, literal=known)
            elif isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.In | ast.NotIn):
                if _is_checkpoint(node.comparators[0]):
                    use(node.left, place, literal=True)
            elif isinstance(node, ast.Dict) and any(
                key is None and _is_checkpoint(value)
                for key, value in zip(node.keys, node.values, strict=True)
            ):
                for key in node.keys:
                    use(key, place, literal=True)
    return found


@pytest.fixture(scope="module")
def keys() -> dict[str, set[str]]:
    root = Path(cayu.__file__).parent
    texts = {
        str(path.relative_to(root)): path.read_text(encoding="utf-8")
        for path in root.rglob("*.py")
        if "data" not in path.relative_to(root).parts
    }
    return _keys_in({name: text for name, text in texts.items() if "checkpoint" in text.lower()})


def test_every_checkpoint_key_has_one_decision(keys) -> None:
    tables = (_AT_REST_CHECKPOINT_KEYS, frozenset(_AT_REST_WHEN), _WORK_CHECKPOINT_KEYS)
    decided = frozenset().union(*tables)
    assert len(decided) == sum(map(len, tables)), "a key is in two tables"
    undecided = {
        key: sorted(places)[:3]
        for key, places in keys.items()
        if key not in decided | NOT_CHECKPOINT_KEYS
    }
    assert not undecided, (
        "Decide in _session_abandonment.py whether a stopped session that keeps one of these "
        "may still be work (_WORK_CHECKPOINT_KEYS) or not (_AT_REST_CHECKPOINT_KEYS). A key "
        f"of another record goes in NOT_CHECKPOINT_KEYS here: {undecided}"
    )
    assert not decided - keys.keys(), "the runtime no longer uses these"
    assert not NOT_CHECKPOINT_KEYS - keys.keys(), "the scan no longer finds these"
    assert not NOT_CHECKPOINT_KEYS & decided


def test_every_checkpoint_key_is_decided_for_the_sweeps_of_failed_sessions(keys) -> None:
    decided = DEBT_CHECKPOINT_KEYS | OTHER_CHECKPOINT_KEYS
    assert not DEBT_CHECKPOINT_KEYS & OTHER_CHECKPOINT_KEYS
    assert decided == keys.keys() - NOT_CHECKPOINT_KEYS, (
        "Decide in _failed_session_debts.py whether a sweep has something to finish for a "
        "failed session that keeps the key (DEBT_CHECKPOINT_KEYS) or not (OTHER_CHECKPOINT_KEYS)."
    )
    # A sweep never reads again what it settled by the same rules. So a key that is new here
    # needs the next number too, or the sessions that were settled before it are missed.
    assert (FAILED_SESSION_RULES, sorted(DEBT_CHECKPOINT_KEYS)) == (
        4,
        [
            "abandoned_session",
            "active_invocation_execution_profile",
            "environment_factory_allocation_intents",
            "environment_factory_allocation_receipts",
            "environment_factory_reconnect",
            "held_tool_calls_taken",
            "incomplete_session_recovery_claim",
            "initial_transcript_pending",
            "invocation_terminal_decision",
            "pending_completion_finalization",
            "settled_invocation_terminal_decision",
            "unsaved_bind",
        ],
    )


@pytest.mark.parametrize(
    "source",
    [
        'NEW_CHECKPOINT_KEY = "new"',
        '_NEW_KEY = "new"\ndef f(copied):\n    copied[_NEW_KEY] = 1',
        '_NEW_KEY = "new"\ndef f(copied):\n    copied.setdefault(_NEW_KEY, {})',
        'def f(checkpoint):\n    checkpoint["new"] = 1',
        'def f(checkpoint):\n    return (checkpoint or {}).get("new")',
        'def f(session_checkpoint):\n    return "new" in session_checkpoint',
        'def f(checkpoint):\n    return {**checkpoint, "new": 1}',
    ],
)
def test_a_new_key_is_found(source) -> None:
    assert set(_keys_in({"new.py": source})) == {"new"}


@pytest.mark.parametrize(
    ("checkpoint", "held"),
    [
        (None, set()),
        ({"checkpoint_schema_version": 1, "pending_tool_approval_knowledge": {}}, set()),
        (
            {"approval_resolution_intent": {}, "approval_resolution_knowledge": {}},
            {"approval_resolution_intent"},
        ),
        ({"an_unknown_record": None}, {"an_unknown_record"}),
        ({"session_operations": {"active_operation_id": None, "records": {}}}, set()),
        ({"session_operations": {"active_operation_id": "op"}}, {"session_operations"}),
        ({"session_operations": {}}, {"session_operations"}),
        ({"session_operations": None}, {"session_operations"}),
        ({"workspace_checkpoints": {"local": {"phase": "durable"}}}, set()),
        (
            {"workspace_checkpoints": {"a": {"phase": "durable"}, "b": {"phase": "mutating"}}},
            {"workspace_checkpoints"},
        ),
        ({"workspace_checkpoints": {"local": "durable"}}, {"workspace_checkpoints"}),
    ],
)
def test_only_what_may_be_work_holds_a_session(checkpoint, held) -> None:
    assert held_work(checkpoint) == held
