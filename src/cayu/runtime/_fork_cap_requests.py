"""Hold each provider request of a capped fork inside its cap's reservation.

A fork controller's per-fork cap reserves one step's worst case, the
reservation's tokens, before each dispatch. That bounds the fork's spend only if
the request itself cannot use more: its input must fit the reserved input
tokens, and the provider must stop output at the reserved output tokens. Input
is bounded by the serialized size in bytes of everything the request carries to
an adapter (messages, tools, tool projections and options such as a native
structured-output schema), which is at least its token count for text; input
whose tokens bytes cannot bound (files, peer content, tool-result artifacts,
provider-hosted tools) is refused. Output is clamped through the adapter's own
output-token option, and an adapter that declares none is refused.

An ordinary step's output is held to its budget reservations the same way, so a
reservation-bearing budget is never charged more output than it reserved.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from cayu._fork_controller_errors import ForkControllerDenied
from cayu._validation import compact_json_utf8_size
from cayu.artifacts.attachments import RESOLVED_FILE_ATTACHMENTS_OPTION
from cayu.budgets.base import (
    BudgetLimit,
    BudgetReservation,
    _is_reserved_session_cap,
    fork_controller_total_owner,
)
from cayu.messages import FilePart, PeerContentPart, ToolResultPart
from cayu.providers.base import ModelProvider, ModelRequest


class ForkCapRequestRefused(ForkControllerDenied):
    """A capped fork's provider request could exceed its cap's reservation."""


def fork_cap_reservation(limits: Iterable[BudgetLimit]) -> tuple[int, int] | None:
    """The tightest reserved (input, output) tokens among a session's fork caps.

    A knowledge recheck's cap (``reserved_session_cap``) is held the same way.
    A controller total reserves each step against its own reservation too, so
    it joins the minimum: a request held only to a looser per-fork reservation
    could use more than the total reserved for it.
    """

    caps = [
        limit.reservation
        for limit in limits
        if (_is_reserved_session_cap(limit) or fork_controller_total_owner(limit) is not None)
        and limit.reservation is not None
    ]
    if not caps:
        return None
    return (
        min(reservation.max_input_tokens for reservation in caps),
        min(reservation.max_output_tokens for reservation in caps),
    )


def request_input_token_upper_bound(request: ModelRequest) -> int | None:
    """An upper bound on the request's input tokens, or ``None`` when bytes cannot bound it."""

    if request.options.get(RESOLVED_FILE_ATTACHMENTS_OPTION):
        return None
    if request.hosted_tools:
        # A provider-hosted tool adds results the request's bytes can't bound.
        return None
    for message in request.messages:
        for part in message.content:
            if isinstance(part, FilePart | PeerContentPart):
                return None
            if isinstance(part, ToolResultPart) and part.artifacts:
                return None
    # Every text token covers at least one byte, and the JSON framing adds more
    # bytes per message than a provider adds tokens for roles and separators.
    # The whole request counts, not only messages and tools: an adapter also
    # sends option fields (a native structured-output schema, instructions)
    # and tool projections. Counting fields it doesn't send can only make the
    # bound more conservative.
    try:
        return compact_json_utf8_size(request.model_dump(mode="json"))
    except (TypeError, ValueError):
        return None


def _option_path(provider: ModelProvider) -> tuple[str, ...]:
    path = provider.output_token_option_path()
    if path is None:
        raise ForkCapRequestRefused(
            f"Provider {provider.name!r} cannot cap a request's output tokens, so it cannot "
            "run a fork under a per-fork cap."
        )
    return path


def _require_input_within(request: ModelRequest, max_input_tokens: int) -> None:
    bound = request_input_token_upper_bound(request)
    if bound is None:
        raise ForkCapRequestRefused(
            "A request with files, hosted tools or other input its size can't bound cannot "
            "run under a per-fork cap."
        )
    if bound > max_input_tokens:
        raise ForkCapRequestRefused(
            f"The request may use up to {bound} input tokens, more than the per-fork cap "
            f"reserves ({max_input_tokens}); raise the reservation's max_input_tokens."
        )


def bound_fork_cap_request(
    request: ModelRequest, provider: ModelProvider, limits: Iterable[BudgetLimit]
) -> ModelRequest:
    """Clamp output to the reservation and refuse input that may not fit it."""

    reserved = fork_cap_reservation(limits)
    if reserved is None:
        return request
    max_input_tokens, max_output_tokens = reserved
    path = _option_path(provider)
    _require_input_within(request, max_input_tokens)
    return _clamp_output_tokens(request, path, max_output_tokens)


class ReservedOutputRequestRefused(ValueError):
    """A model request would produce more output than its budget reservations fund."""


# The option names adapters read an output-token cap from. Lowering one never
# raises what a request may spend, so a clamp lowers every one it finds beside
# the adapter's own field: an older alias left above the cap could still win.
_OUTPUT_CAP_OPTION_NAMES = frozenset(
    {"max_output_tokens", "max_tokens", "max_completion_tokens", "maxTokens"}
)


def reserved_output_tokens(reservations: Iterable[BudgetReservation | None]) -> int | None:
    """The fewest output tokens any of a step's reservations funds, if any funds some.

    A reservation of zero output tokens prices input only, so it sets no output
    figure and does not stop another reservation's figure from applying.
    """

    caps = [
        reservation.max_output_tokens
        for reservation in reservations
        if reservation is not None and reservation.max_output_tokens > 0
    ]
    return min(caps) if caps else None


def bound_reserved_output_request(
    request: ModelRequest, provider: ModelProvider, max_output_tokens: int | None
) -> ModelRequest:
    """Hold an ordinary step's output within the output its budget reservations fund.

    A reservation prices one dispatch's worst case from its ``max_output_tokens``.
    A request allowed more output could cost more than was reserved, so a hard
    budget could end above its cap by the difference. When the adapter reports
    the cap it will send (``request_controls``) and that cap is already within
    the reservation, the request is left exactly as it is. Otherwise its output
    caps are lowered to the reservation's, never raised. If the adapter would
    still send more (for example it raises the cap above a thinking budget), the
    request is refused before any dispatch. An adapter that cannot cap output,
    and a step with no funded output figure, leave the request as it is.
    """

    if max_output_tokens is None or max_output_tokens < 1:
        return request
    path = provider.output_token_option_path()
    if path is None:
        return request
    if _sent_output_cap_within(provider, request, max_output_tokens) is True:
        return request
    bounded = _clamp_output_tokens(request, path, max_output_tokens, lower_aliases=True)
    if _sent_output_cap_within(provider, bounded, max_output_tokens) is False:
        raise ReservedOutputRequestRefused(
            f"The request would let the model write more than the {max_output_tokens} output "
            "tokens its budget reservation funds, even with its output cap lowered (a thinking "
            "budget at or above that figure does this). Raise the reservation's "
            "max_output_tokens or lower the thinking budget."
        )
    return bounded


def _sent_output_cap_within(
    provider: ModelProvider, request: ModelRequest, max_output_tokens: int
) -> bool | None:
    """Whether the cap the adapter reports it will send is within the figure.

    ``None`` when the adapter does not report its controls.
    """

    controls = provider.request_controls(request)
    if controls is None:
        return None
    sent = controls.max_output_tokens
    return sent is not None and 0 < sent <= max_output_tokens


def _clamp_output_tokens(
    request: ModelRequest,
    path: tuple[str, ...],
    max_output_tokens: int,
    *,
    lower_aliases: bool = False,
) -> ModelRequest:
    options: dict[str, Any] = deepcopy(request.options)
    target: dict[str, Any] = options
    for key in path[:-1]:
        nested = target.get(key)
        if not isinstance(nested, dict):
            nested = {}
            target[key] = nested
        target = nested
    current = target.get(path[-1])
    if not (type(current) is int and 0 < current <= max_output_tokens):
        target[path[-1]] = max_output_tokens
    if lower_aliases:
        for key, value in target.items():
            if key in _OUTPUT_CAP_OPTION_NAMES and type(value) is int and value > max_output_tokens:
                target[key] = max_output_tokens
    return request.model_copy(update={"options": options})


def require_fork_cap_request(
    request: ModelRequest, provider: ModelProvider, limits: Iterable[BudgetLimit]
) -> None:
    """Refuse a request someone else built that may exceed the reservation.

    For dispatches the runtime cannot rewrite, such as a compactor's: its output
    cap must already be set within the reservation.
    """

    reserved = fork_cap_reservation(limits)
    if reserved is None:
        return
    max_input_tokens, max_output_tokens = reserved
    path = _option_path(provider)
    _require_input_within(request, max_input_tokens)
    value: Any = request.options
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    if not (type(value) is int and 0 < value <= max_output_tokens):
        raise ForkCapRequestRefused(
            "This request does not cap its output tokens within the per-fork cap's "
            f"reservation ({max_output_tokens})."
        )
