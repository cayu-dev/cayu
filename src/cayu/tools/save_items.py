"""A tool the model saves many results with in one call, each checked on its own.

Structured output checks one whole answer and makes the model resend all of it. An
agent that reviews many items in one session (twenty transactions, say) needs the
opposite: keep every item that passes the agent's own rules, and refuse only the
rest, each with its problems, so the model resends just those.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from cayu._validation import copy_durable_json_object, require_durable_clean_nonblank
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.tools._terminal_bounds import (
    DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES,
    bounded_terminal_result,
    fit_items,
    terminal_payload_limit,
    tool_terminal_payload_bound,
)
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec

#: ``check(ctx, item)`` returns the value to keep for an item, or raises ``ItemRefused``.
ItemCheck = Callable[[ToolContext, dict[str, Any]], Any]
#: ``keep(ctx, kept)`` stores the accepted values of one call, by item key.
ItemKeep = Callable[[ToolContext, dict[str, Any]], Awaitable[None] | None]


class ItemRefused(Exception):
    """Raised by a ``SaveItemsTool`` check to refuse one item, naming each problem."""

    def __init__(self, *problems: str) -> None:
        if not problems or any(
            type(problem) is not str or not problem.strip() for problem in problems
        ):
            raise ValueError("ItemRefused needs at least one problem, as non-blank text.")
        super().__init__("; ".join(problems))
        self.problems: tuple[str, ...] = problems


class SaveItemsTool(Tool):
    """Save many results in one call: keep the items that pass, refuse the rest.

    The model passes ``items``, a list of objects matching ``item_schema``, each
    named by its ``key`` field (a string or an integer). Every item is checked on
    its own: first against ``item_schema``, then by ``check(ctx, item)``, which
    returns the value to keep (the item itself, or a normalized form) or raises
    ``ItemRefused`` with its problems. ``check`` may be async. An item whose key is
    missing or repeated in the call is refused without being checked. Any other
    exception from ``check`` fails the call before ``keep`` runs.

    ``keep(ctx, kept)`` then stores the call's accepted values, a dict of key to
    value, once per call that accepts any; it may be async. It is the caller's
    durable store, for example one row per ``(ctx.session_id, key)``. If it raises,
    the call fails.

    The result lists the kept keys and, for each refused item, its key (or its
    position when it has none) and problems, in ``content`` for the model and in
    ``structured`` as ``{"kept": [...], "refused": [{"index", "key", "problems"}]}``.
    A call that refused any item is an error result, so the model resends only
    those; a call that refused none succeeds, so a ``ToolCompletionPolicy`` naming
    this tool can end the run on it. The result is fit to
    ``max_terminal_payload_bytes``, by default ``DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES``
    because it is a list of short records: when the refused items do not all fit,
    it lists as many whole ones as do, in order, says how many more were refused,
    and sets ``structured["items_omitted"]`` to that count. When not even the first
    fits whole, the longest texts are shortened instead.

    ``effect`` defaults to ``IDEMPOTENT``: ``keep`` writes each value under its
    key, so replaying a call writes the same keys again. Pass ``EXTERNAL`` when
    ``keep`` appends instead. ``identity`` names the behavior of ``check`` and
    ``keep`` for the session's execution profile; bump its versions when they
    change.
    """

    def __init__(
        self,
        *,
        name: str,
        description: str,
        item_schema: Mapping[str, Any],
        key: str,
        check: ItemCheck,
        keep: ItemKeep,
        identity: ExecutionProfileBehaviorIdentity,
        effect: ToolEffect = ToolEffect.IDEMPOTENT,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        schema = copy_durable_json_object(item_schema, "item_schema")
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as error:
            raise ValueError(f"item_schema is not a valid JSON Schema: {error.message}") from None
        if type(key) is not str:
            raise TypeError("key must be the name of the field that names each item.")
        if not callable(check) or not callable(keep):
            raise TypeError("check and keep must be callables.")
        if type(identity) is not ExecutionProfileBehaviorIdentity:
            raise TypeError("identity must be an ExecutionProfileBehaviorIdentity.")
        super().__init__(
            ToolSpec(
                name=name,
                description=description,
                input_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["items"],
                    "properties": {
                        "items": {
                            "type": "array",
                            "minItems": 1,
                            # The runtime checks a call against its input schema before
                            # ``run`` and refuses the whole call on one bad item, so the item
                            # schema is described here and enforced per item in ``run``.
                            "items": {"type": "object"},
                            "description": (
                                f"The results to save, each named by its {key!r} and "
                                "matching this JSON Schema: "
                                f"{json.dumps(schema, separators=(',', ':'), sort_keys=True)}. "
                                "Items that are refused come back with their problems; "
                                "resend only those."
                            ),
                        }
                    },
                },
                # Two calls in one round could save the same key in either order.
                parallel_safe=False,
                effect=effect,
                max_terminal_payload_bytes=tool_terminal_payload_bound(
                    max_terminal_payload_bytes,
                    default=DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES,
                ),
                execution_profile_identity=identity,
            )
        )
        self.key = require_durable_clean_nonblank(key, "key")
        self._validator = Draft202012Validator(schema)
        self._check = check
        self._keep = keep

    @bounded_terminal_result
    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        items = args.get("items")
        if type(items) is not list or not items:
            return ToolResult(content="Pass items: a list of at least one item.", is_error=True)
        kept: dict[str, Any] = {}
        refused: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, entry in enumerate(items):
            if not isinstance(entry, dict):
                refused.append({"index": index, "key": None, "problems": ["must be an object."]})
                continue
            item = cast("dict[str, Any]", entry)
            key, problems = self._admit(item, seen)
            if key is not None and not problems:
                try:
                    value = self._check(ctx, item)
                    if inspect.isawaitable(value):
                        value = await value
                except ItemRefused as refusal:
                    problems = list(refusal.problems)
                else:
                    kept[key] = value
            if problems:
                refused.append({"index": index, "key": key, "problems": problems})
        if kept:
            stored = self._keep(ctx, dict(kept))
            if inspect.isawaitable(stored):
                await stored
        return _result(
            list(kept),
            refused,
            len(items),
            max_bytes=ctx.max_terminal_payload_bytes
            or terminal_payload_limit(self.spec.max_terminal_payload_bytes),
        )

    def _admit(self, item: dict[str, Any], seen: set[str]) -> tuple[str | None, list[str]]:
        """The item's key, and its problems before ``check``: schema and key."""

        value = item.get(self.key)
        key = str(value) if type(value) in (str, int) and str(value).strip() else None
        problems = [
            f"{'/'.join(map(str, error.absolute_path)) or 'item'}: {error.message}"
            for error in self._validator.iter_errors(item)
        ]
        if key is None:
            problems.append(f"{self.key} must be a non-blank string or an integer.")
        elif key in seen:
            problems.append(
                f"{self.key} {key!r} appears more than once in this call; send it once."
            )
        else:
            seen.add(key)
        return key, problems


def _result(
    kept: list[str], refused: list[dict[str, Any]], total: int, *, max_bytes: int
) -> ToolResult:
    header = f"Kept {len(kept)} of {total}" + (f": {', '.join(kept)}." if kept else ".")
    if not refused:
        return ToolResult(content=header, structured={"kept": kept, "refused": []})
    header += f"\nRefused {len(refused)}; fix these and send only them again:\n"
    lines = []
    for item in refused:
        name = item["key"] if item["key"] is not None else f"item {item['index']}"
        lines.append(f"- {name}: {' '.join(item['problems'])}")
    try:
        fitted = fit_items(
            lines,
            max_bytes=max_bytes,
            header=header,
            omitted=_more_refused,
            structured={"kept": kept},
            records=refused,
            records_field="refused",
            is_error=True,
        )
    except ValueError:
        fitted = None
    if fitted is not None and (fitted.structured or {}).get("refused"):
        return fitted
    # Not even the first refusal fits whole (a problem that echoes a long field,
    # or kept keys that fill the room): the generic fit shortens the text instead,
    # so the model still sees which items to fix and why.
    return ToolResult(
        content=header + "\n".join(lines),
        structured={"kept": kept, "refused": refused},
        is_error=True,
    )


def _more_refused(count: int) -> str:
    return (
        f"- {count} more refused, not listed for room. Fix the items above, then send "
        "every item not kept again to see the rest."
    )
