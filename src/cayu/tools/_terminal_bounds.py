"""Declared terminal payload bounds for Cayu's built-in tools.

A deferred tool round reserves the result size each of its tools declares in
``ToolSpec.max_terminal_payload_bytes`` from capacity shared by the whole
process. A tool without a declaration reserves the largest terminal result the
durable event limit admits, ``MAX_TOOL_TERMINAL_PAYLOAD_BYTES``. Every built-in
declares a smaller bound, except ``subagent`` with a foreground child unless the
application sets its bound (see ``_subagent_terminal_payload_bound``). The
declaration is honest only if the tool keeps its
result inside it: ``bounded_terminal_result`` fits whatever ``run`` returns to
the declared bound, keeping as much of the result as fits and saying in the
result that it was cut.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import wraps
from typing import Any, TypeVar

from cayu._validation import DURABLE_EVENT_LIMITS, JsonUtf8SizeCounter, _json_string_body_size
from cayu.tools._redaction import active_secret_redactor_snapshot, record_ambiguous_secret_output
from cayu.tools.base import (
    MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES,
    Tool,
    ToolContext,
    ToolResult,
    ToolSpec,
    enforced_terminal_payload_bound,
)
from cayu.vaults import SecretRedactor

KIB = 1024
MIB = 1024 * KIB

# A smaller declaration is accepted and rounded up to this.
MIN_TOOL_TERMINAL_PAYLOAD_BYTES = MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES
# The terminal event carries the whole result beside up to 64 KiB of runtime
# envelope, and Cayu stores no event larger than the durable event limit.
# Public, so a tool whose result really can be that large declares it by name.
MAX_TOOL_TERMINAL_PAYLOAD_BYTES = DURABLE_EVENT_LIMITS.max_bytes - 64 * KIB

# What the registration warning and ``cayu check`` add for a tool without a bound.
UNBOUNDED_TOOL_ADVICE = (
    "If its result really can be as large as Cayu stores, declare "
    "cayu.tools.MAX_TOOL_TERMINAL_PAYLOAD_BYTES, which reserves the same as declaring "
    "nothing. In-process tools can read ctx.max_terminal_payload_bytes. To compute the "
    "bound from a declaration, use cayu.tools.terminal_payload_limit(...)."
)

# Defaults. Tools that return file text, command output, diffs or child results
# use the larger one; tools that return short records use the smaller one.
DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES = 1 * MIB
DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES = 256 * KIB

TERMINAL_PAYLOAD_TRUNCATION_FIELD = "terminal_payload_truncated"

# Room for the runtime's redaction placeholders beside the measured result.
TERMINAL_PAYLOAD_FIT_MARGIN_BYTES = 4 * KIB
# String fitting never cuts a value to fewer bytes than this, so identifiers,
# digests, statuses and paths survive intact.
_MIN_KEPT_STRING_BYTES = 512
# A reduced structured result keeps scalar fields up to this size, and names
# at most this many omitted fields with keys up to this size.
_KEPT_SCALAR_MAX_BYTES = 512
_KEPT_KEY_MAX_BYTES = 128
_MAX_LISTED_OMITTED_FIELDS = 64
_UNBOUNDED = 2**63 - 1

_ToolT = TypeVar("_ToolT", bound=Tool)
_RunMethod = Callable[[_ToolT, ToolContext, dict[str, Any]], Awaitable[ToolResult]]


def tool_terminal_payload_bound(value: object, *, default: int) -> int:
    """Validate an application's bound for a built-in tool, or return ``default``.

    A bound below ``MIN_TOOL_TERMINAL_PAYLOAD_BYTES`` is rounded up to it, so
    the tool's own framing and the runtime's failure results still fit.
    """

    if value is None:
        return default
    if type(value) is not int:
        raise TypeError("max_terminal_payload_bytes must be an integer number of bytes.")
    if not 1 <= value <= MAX_TOOL_TERMINAL_PAYLOAD_BYTES:
        raise ValueError(
            "max_terminal_payload_bytes must be a positive number of bytes no larger "
            f"than {MAX_TOOL_TERMINAL_PAYLOAD_BYTES}."
        )
    return max(value, MIN_TOOL_TERMINAL_PAYLOAD_BYTES)


def spec_with_terminal_payload_bound(spec: ToolSpec, value: object, *, default: int) -> ToolSpec:
    """Return ``spec`` declaring the application's bound, its own, or ``default``.

    An explicit ``value`` always wins. Otherwise a bound the spec already
    declares is kept, rounded up like an explicit one, and a spec without one
    gets ``default``.
    """

    if value is None and spec.max_terminal_payload_bytes is not None:
        if spec.max_terminal_payload_bytes >= MIN_TOOL_TERMINAL_PAYLOAD_BYTES:
            return spec
        value = spec.max_terminal_payload_bytes
    bound = tool_terminal_payload_bound(value, default=default)
    if spec.max_terminal_payload_bytes == bound:
        return spec
    return spec.model_copy(update={"max_terminal_payload_bytes": bound})


def terminal_payload_limit(max_terminal_payload_bytes: int | None) -> int:
    """The largest result a tool declaring ``max_terminal_payload_bytes`` may return.

    The runtime enforces the declaration rounded up to
    ``MIN_TOOL_TERMINAL_PAYLOAD_BYTES``, and stores no terminal result larger
    than ``MAX_TOOL_TERMINAL_PAYLOAD_BYTES`` whatever the tool declares.
    """

    enforced = enforced_terminal_payload_bound(max_terminal_payload_bytes)
    if enforced is None:
        return MAX_TOOL_TERMINAL_PAYLOAD_BYTES
    return min(enforced, MAX_TOOL_TERMINAL_PAYLOAD_BYTES)


def application_tool_declares_no_bound(
    tool: object, max_terminal_payload_bytes: int | None
) -> bool:
    """Whether to tell an application that its tool declares no terminal bound.

    Application implementations and process-isolated application specs are
    reported, because such a tool reserves the largest terminal result Cayu can
    store for every call. Cayu's own tools declare a bound, except ``subagent``
    with a foreground child, and MCP tools, which have no declaration to set.
    """

    if max_terminal_payload_bytes is not None:
        return False
    from cayu.tools.isolated import ProcessIsolatedTool

    if isinstance(tool, ProcessIsolatedTool):
        return True
    module = type(tool).__module__
    return not (module == "cayu" or module.startswith("cayu."))


def json_payload_bytes(value: Any) -> int:
    """Return the compact UTF-8 JSON size Cayu measures for durable payloads."""

    counter = JsonUtf8SizeCounter(_UNBOUNDED, canonical_durable_numbers=True)
    if not counter.value(value) or counter.encountered_unsupported_value:
        raise ValueError("Tool result has no bounded durable JSON size.")
    return _UNBOUNDED - counter.remaining


def tool_result_payload_bytes(result: ToolResult) -> int:
    """Return the size the runtime compares with ``max_terminal_payload_bytes``."""

    return json_payload_bytes(result.model_dump(mode="json"))


def tool_result_fits(result: ToolResult, max_bytes: int | None) -> bool:
    """Whether ``fit_tool_result`` would return ``result`` unchanged."""

    if max_bytes is None:
        return True
    return tool_result_payload_bytes(result) <= max_bytes - TERMINAL_PAYLOAD_FIT_MARGIN_BYTES


def fit_tool_result(result: ToolResult, max_bytes: int | None) -> ToolResult:
    """Return ``result``, or the most of it that fits in ``max_bytes``.

    The longest strings are cut first, in ``content`` and inside ``structured``
    alike, each keeping its start and end around a visible marker, so every
    field and identifier stays in place. Only when that cannot fit, for example
    a listing with too many entries, ``structured`` is reduced to its short
    scalar fields. Either way ``is_error`` is kept, ``content`` ends with a
    notice, and ``structured`` names the original and maximum sizes under
    ``terminal_payload_truncated``.
    """

    if max_bytes is None:
        return result
    budget = max_bytes - TERMINAL_PAYLOAD_FIT_MARGIN_BYTES
    observed = tool_result_payload_bytes(result)
    if observed <= budget:
        return result
    note: dict[str, Any] = {"original_bytes": observed, "max_bytes": max_bytes}
    notice = (
        f"\n[Result truncated: the complete result was {observed} bytes and this tool "
        f"returns at most {max_bytes} bytes.]"
    )
    dumped = result.model_dump(mode="json")
    structured = dumped["structured"]
    artifacts = dumped["artifacts"]
    if artifacts and json_payload_bytes(artifacts) > budget // 4:
        note["artifacts_omitted"] = len(artifacts)
        artifacts = []
    fitted = _fit_strings(
        content=dumped["content"],
        structured=structured,
        artifacts=artifacts,
        is_error=result.is_error,
        note=note,
        notice=notice,
        budget=budget,
    )
    if fitted is not None:
        return fitted
    return _fit_reduced(
        content=dumped["content"],
        structured=structured,
        artifacts=artifacts,
        is_error=result.is_error,
        note=note,
        notice=notice,
        budget=budget,
    )


ITEMS_OMITTED_FIELD = "items_omitted"


def _items_not_shown(count: int) -> str:
    return f"[{count} more not shown]"


def fit_items(
    items: Sequence[str],
    *,
    max_bytes: int,
    header: str = "",
    separator: str = "\n",
    omitted: Callable[[int], str] = _items_not_shown,
    structured: Mapping[str, Any] | None = None,
    records: Sequence[Any] | None = None,
    records_field: str = "items",
    is_error: bool = False,
) -> ToolResult:
    """Return a result listing as many whole ``items`` as fit in ``max_bytes``.

    ``content`` is ``header`` followed by the items joined with ``separator``.
    When they do not all fit, it keeps the longest leading run of items that
    does, followed by ``omitted(count)`` for the rest, and ``structured`` gains
    ``items_omitted: count``. ``records``, one JSON value per item, are listed
    under ``structured[records_field]`` for the same items. Items are never cut,
    so the same input always gives the same result. ``max_bytes`` is a tool's
    ``ToolContext.max_terminal_payload_bytes``; the size is the one the runtime
    measures, less the room it keeps for redaction placeholders
    (``TERMINAL_PAYLOAD_FIT_MARGIN_BYTES``), as ``fit_tool_result`` does.
    Raises ``ValueError`` when ``header``, ``structured`` and the omission note
    leave no room even for none of the items.
    """

    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer.")
    items = tuple(items)
    if any(type(item) is not str for item in items):
        raise TypeError("items must be strings.")
    listed_records = None if records is None else tuple(records)
    if listed_records is not None and len(listed_records) != len(items):
        raise ValueError("records must have one value per item.")
    base = dict(structured or {})
    for reserved in (ITEMS_OMITTED_FIELD, *(() if records is None else (records_field,))):
        if reserved in base:
            raise ValueError(f"structured must not set {reserved!r}.")
    budget = max_bytes - TERMINAL_PAYLOAD_FIT_MARGIN_BYTES

    def result(content: str, kept: int, count: int) -> ToolResult:
        noted: dict[str, Any] | None = dict(base)
        if listed_records is not None:
            noted[records_field] = list(listed_records[:kept])
        if count:
            noted[ITEMS_OMITTED_FIELD] = count
        if structured is None and not noted:
            noted = None
        return ToolResult(content=content, structured=noted, is_error=is_error)

    # A string's escaped JSON size is the sum of its parts', and a list's is the
    # sum of its values' plus a comma between each, so each candidate is sized
    # from prefix sums instead of being built.
    shell_bytes = tool_result_payload_bytes(result("", 0, 0))
    noted_shell_bytes = tool_result_payload_bytes(result("", 0, 1)) - 1  # less the digit "1"
    header_bytes = _json_string_body_size(header)
    separator_bytes = _json_string_body_size(separator)
    prefix = [0]
    for index, item in enumerate(items):
        size = _json_string_body_size(item) + separator_bytes
        if listed_records is not None:
            size += json_payload_bytes(listed_records[index]) + 1  # and its comma
        prefix.append(prefix[-1] + size)

    def listed(kept: int) -> int:
        # Each kept item brought a separator and, with records, a comma; the
        # last of either is not there when nothing follows it.
        trailing = separator_bytes + (0 if listed_records is None else 1)
        return prefix[kept] - (trailing if kept else 0)

    if shell_bytes + header_bytes + listed(len(items)) <= budget:
        return result(header + separator.join(items), len(items), 0)
    for kept in range(len(items) - 1, -1, -1):
        rest = len(items) - kept
        note = omitted(rest)
        if type(note) is not str:
            raise TypeError("omitted must return a string.")
        size = (
            noted_shell_bytes
            + len(str(rest))
            + header_bytes
            + listed(kept)
            + (separator_bytes if kept else 0)
            + _json_string_body_size(note)
        )
        if size <= budget:
            fitted = result(header + separator.join((*items[:kept], note)), kept, rest)
            if tool_result_payload_bytes(fitted) > budget:  # pragma: no cover - sizes are exact.
                raise RuntimeError("A fitted item list exceeds its measured size.")
            return fitted
    raise ValueError(
        "header, structured and the omission note do not fit in max_bytes "
        f"({max_bytes} bytes, of which {TERMINAL_PAYLOAD_FIT_MARGIN_BYTES} are kept for "
        "redaction placeholders)."
    )


def fit_redacted_tool_result(
    ctx: ToolContext, result: ToolResult, max_bytes: int | None
) -> ToolResult:
    """Fit ``result`` after redacting the invocation's registered secrets.

    The size is judged on the redacted result, because the runtime redacts
    before it enforces the bound and a placeholder can be longer than the
    secret it replaces. A cut could otherwise split a secret so that the
    runtime's later redaction no longer recognizes, and so publishes, the part
    that remains. A cut result is bound to the registry revision it was
    redacted with.
    """

    if max_bytes is None:
        return result
    snapshot = active_secret_redactor_snapshot(ctx)
    redactor = snapshot.redactor
    redacted = redact_tool_result_with(redactor, result) if redactor.has_values else result
    if tool_result_fits(redacted, max_bytes):
        # Fits as the runtime will publish it; the runtime still redacts it,
        # so a tool's own framing and attested fields are left as they are.
        return result
    fitted = fit_tool_result(redacted, max_bytes)
    if fitted is not redacted:
        record_ambiguous_secret_output(ctx, snapshot)
    return fitted


def redacted_tool_result_bytes(ctx: ToolContext, result: ToolResult) -> int:
    """The size of ``result`` as the runtime stores it, with the invocation's secrets redacted."""

    redactor = active_secret_redactor_snapshot(ctx).redactor
    return tool_result_payload_bytes(
        redact_tool_result_with(redactor, result) if redactor.has_values else result
    )


def redact_tool_result_with(redactor: SecretRedactor, result: ToolResult) -> ToolResult:
    """Return ``result`` with ``redactor``'s secrets replaced everywhere."""

    dumped = result.model_dump(mode="json")
    return ToolResult(
        content=redactor.redact_text(dumped["content"]),
        structured=redactor.redact_json(dumped["structured"]),
        artifacts=redactor.redact_json(dumped["artifacts"]),
        is_error=result.is_error,
        no_outside_content=result.no_outside_content,
    )


def call_payload_bound(tool: Tool, ctx: ToolContext) -> int | None:
    """The most this call of ``tool`` may return: its declaration, or less if ``ctx`` says so.

    A tool run by another tool gets the smaller of both tools' bounds in its context. A
    built-in reads its bound here, never from its own spec, or it would outgrow that one.
    """

    declared = enforced_terminal_payload_bound(tool.spec.max_terminal_payload_bytes)
    given = ctx.max_terminal_payload_bytes
    if declared is None or given is None:
        return declared if given is None else given
    return min(declared, given)


def bounded_terminal_result(run: _RunMethod[_ToolT]) -> _RunMethod[_ToolT]:
    """Fit every result of a built-in tool's ``run`` to the bound of its call."""

    @wraps(run)
    async def wrapper(self: _ToolT, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        result = await run(self, ctx, args)
        if type(result) is not ToolResult:
            return result
        return fit_redacted_tool_result(ctx, result, call_payload_bound(self, ctx))

    return wrapper


def json_string_body_bytes(text: str) -> int:
    """Escaped JSON size of ``text`` without its quotes."""

    return _json_string_body_size(text)


def cut_text_to_json_bytes(text: str, max_bytes: int) -> str:
    """Keep the start and end of ``text`` around a marker within about ``max_bytes``."""

    return _cut_string(text, _json_string_body_size(text), max_bytes)


def prefix_within_json_bytes(text: str, max_bytes: int) -> str:
    """Longest prefix of ``text`` whose escaped JSON string body fits in ``max_bytes``."""

    if max_bytes <= 0:
        return ""
    if _json_string_body_size(text) <= max_bytes:
        return text
    low, high = 0, min(len(text), max_bytes)
    while low < high:
        middle = (low + high + 1) // 2
        if _json_string_body_size(text[:middle]) <= max_bytes:
            low = middle
        else:
            high = middle - 1
    return text[:low]


def _string_sizes(value: Any, sizes: list[int]) -> None:
    if type(value) is str:
        sizes.append(_json_string_body_size(value))
    elif type(value) is dict:
        for item in value.values():
            _string_sizes(item, sizes)
    elif type(value) is list:
        for item in value:
            _string_sizes(item, sizes)


def _cut_marker(omitted: int) -> str:
    return f"\n[... {omitted} bytes truncated ...]\n"


def _cut_string(value: str, size: int, cap: int) -> str:
    if size <= cap:
        return value
    head = prefix_within_json_bytes(value, cap // 2)
    rest = value[len(head) :]
    tail = prefix_within_json_bytes(rest[::-1], cap - _json_string_body_size(head))[::-1]
    omitted = size - _json_string_body_size(head) - _json_string_body_size(tail)
    return head + _cut_marker(omitted) + tail


def _cut_strings(value: Any, cap: int) -> Any:
    if type(value) is str:
        return _cut_string(value, _json_string_body_size(value), cap)
    if type(value) is dict:
        return {key: _cut_strings(item, cap) for key, item in value.items()}
    if type(value) is list:
        return [_cut_strings(item, cap) for item in value]
    return value


def _fit_strings(
    *,
    content: str,
    structured: dict[str, Any] | None,
    artifacts: list[Any],
    is_error: bool,
    note: dict[str, Any],
    notice: str,
    budget: int,
) -> ToolResult | None:
    """Cut the longest strings to one common length until the result fits."""

    noted = {**({} if structured is None else structured)}
    noted[TERMINAL_PAYLOAD_TRUNCATION_FIELD] = note
    sizes: list[int] = []
    _string_sizes(content, sizes)
    _string_sizes(structured, sizes)
    marker_bytes = _json_string_body_size(_cut_marker(10**12))
    whole = ToolResult(
        content=content + notice, structured=noted, artifacts=artifacts, is_error=is_error
    )
    excess = tool_result_payload_bytes(whole) - budget

    def removed(cap: int) -> int:
        return sum(size - cap - marker_bytes for size in sizes if size > cap)

    if not sizes or removed(_MIN_KEPT_STRING_BYTES) < excess:
        return None
    # The largest common cap that removes enough, found by bisection.
    low, high = _MIN_KEPT_STRING_BYTES, max(sizes)
    while low < high:
        middle = (low + high + 1) // 2
        if removed(middle) >= excess:
            low = middle
        else:
            high = middle - 1
    cap = low
    for _ in range(8):
        candidate = ToolResult(
            content=_cut_strings(content, cap) + notice,
            structured={
                **_cut_strings({} if structured is None else structured, cap),
                TERMINAL_PAYLOAD_TRUNCATION_FIELD: note,
            },
            artifacts=artifacts,
            is_error=is_error,
        )
        if tool_result_payload_bytes(candidate) <= budget:
            return candidate
        if cap == _MIN_KEPT_STRING_BYTES:
            return None
        cap = max(_MIN_KEPT_STRING_BYTES, cap * 3 // 4)
    return None


def _fit_reduced(
    *,
    content: str,
    structured: Any,
    artifacts: list[Any],
    is_error: bool,
    note: dict[str, Any],
    notice: str,
    budget: int,
) -> ToolResult:
    """Keep short scalar structured fields and as much content as fits."""

    # Kept fields, their keys and the omission list share a quarter of the
    # budget, so the rest is always left for content.
    kept_budget = budget // 4
    reduced: dict[str, Any] = {}
    omitted: list[str] = []
    for key, value in (structured or {}).items():
        cost = json_payload_bytes(key) + json_payload_bytes(value) + 2
        if (
            (value is None or type(value) in {bool, int, float, str})
            and cost <= _KEPT_SCALAR_MAX_BYTES + _KEPT_KEY_MAX_BYTES
            and cost <= kept_budget
        ):
            reduced[key] = value
            kept_budget -= cost
        elif len(omitted) < _MAX_LISTED_OMITTED_FIELDS and len(key) <= _KEPT_KEY_MAX_BYTES:
            omitted.append(key)
    if omitted:
        note = {**note, "structured_fields_omitted": omitted}
    reduced[TERMINAL_PAYLOAD_TRUNCATION_FIELD] = note
    shell = ToolResult(content=notice, structured=reduced, artifacts=artifacts, is_error=is_error)
    remaining = budget - tool_result_payload_bytes(shell)
    if remaining < 0:  # pragma: no cover - kept fields use at most a quarter of the budget.
        raise RuntimeError("A fitted tool result cannot hold its truncation notice.")
    size = _json_string_body_size(content)
    if size > remaining:
        content = _cut_string(content, size, max(0, remaining - 64))
    return ToolResult(
        content=content + notice, structured=reduced, artifacts=artifacts, is_error=is_error
    )
