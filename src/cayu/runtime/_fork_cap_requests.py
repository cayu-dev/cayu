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
from cayu.context.base import ContextUsageState, _counted_prefix, context_input_coverage
from cayu.messages import (
    FilePart,
    Message,
    MessageRole,
    PeerContentPart,
    ProviderStatePart,
    ToolResultPart,
)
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


# Provider options that make a service add input the request only names.
_NAMED_INPUT_OPTIONS = (
    # OpenAI Responses: a stored conversation, a stored prompt.
    "conversation",
    "prompt",
    # Chat Completions services: a data source, a cached context.
    "data_sources",
    "cached_content",
)
# Options that let a service run tools of its own. It can go back to the model with their
# results several times in one call, so not even the context window bounds what it counts.
_SERVICE_TOOL_OPTIONS = (
    # Anthropic Messages: tools of remote servers, a container with skills.
    "mcp_servers",
    "container",
    # Chat Completions services: web search, plugins.
    "web_search_options",
    "plugins",
)
# Options that carry more of a provider's own fields.
_NESTED_OPTIONS = ("extra_body", "google", "additionalModelRequestFields")


def _sets(options: Any, names: tuple[str, ...]) -> bool:
    return isinstance(options, dict) and (
        # An empty list or name adds nothing. An empty object can switch a tool on.
        any(options.get(name) not in (None, "", []) for name in names)
        or any(_sets(options.get(name), names) for name in _NESTED_OPTIONS)
    )


def _sends(request: ModelRequest, provider: ModelProvider, names: tuple[str, ...]) -> bool:
    """Whether the adapter sends one of these options, not only metadata or another's section."""

    return any(
        _sets(sent, names) for sent in provider.request_fingerprint_options(request).values()
    )


def _service_runs_tools(request: ModelRequest, provider: ModelProvider) -> bool:
    return bool(request.hosted_tools) or _sends(request, provider, _SERVICE_TOOL_OPTIONS)


def _request_input_bytes_bound(
    request: ModelRequest,
    provider: ModelProvider,
    *,
    allow_provider_kept: bool = False,
) -> int | None:
    if request.options.get(RESOLVED_FILE_ATTACHMENTS_OPTION):
        return None
    if _service_runs_tools(request, provider):
        # A provider-hosted tool adds results the request's bytes can't bound.
        return None
    if _sends(request, provider, _NAMED_INPUT_OPTIONS):
        return None
    if not allow_provider_kept and _provider_keeps(request):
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


def request_input_token_upper_bound(request: ModelRequest, provider: ModelProvider) -> int | None:
    """An upper bound on the request's input tokens, or ``None`` when bytes cannot bound it."""

    return _request_input_bytes_bound(request, provider, allow_provider_kept=False)


def _sized_input_tokens(
    request: ModelRequest,
    provider: ModelProvider,
    counted: tuple[int, int] | None = None,
) -> int | None:
    sized = request_input_token_upper_bound(request, provider)
    if counted is not None:
        tokens, count = counted
        if tokens > 0 and 0 <= count <= len(request.messages):
            tail = request.messages[count:]
            if not _provider_keeps(request) or _single_leading_assistant_response_ref(tail):
                rest = request.model_copy(update={"messages": tail})
                rest_size = _request_input_bytes_bound(rest, provider, allow_provider_kept=True)
                if rest_size is not None:
                    counted_size = tokens + rest_size
                    sized = counted_size if sized is None else min(sized, counted_size)
    return sized


def _counted_messages_prefix(
    usage: ContextUsageState,
    messages: list[Message],
    *,
    provider_name: str,
    model: str,
) -> tuple[int, int] | None:
    counted = _counted_prefix(
        usage,
        messages,
        provider_name=provider_name,
        model=model,
    )
    if counted is not None:
        return counted
    coverage = usage.input_coverage
    if (
        usage.last_input_tokens is None
        or coverage is None
        or usage.last_provider_name != provider_name
        or usage.last_requested_model != model
    ):
        return None
    # A fork overlay is rebuilt after the selected history on every step and never
    # transcribed, so on later steps it shifts behind the new turn's messages.
    if coverage.message_count < 1 or len(messages) <= coverage.message_count:
        return None
    prefix_len = coverage.message_count - 1
    prefix = messages[:prefix_len]
    trailing_indices = (-1,) if len(messages) == coverage.message_count + 1 else (-1, -2)
    for index in trailing_indices:
        candidate = [*prefix, messages[index]]
        if (
            context_input_coverage(candidate, transcript_cursor=coverage.transcript_cursor)
            == coverage
        ):
            return (usage.last_input_tokens, prefix_len)
    return None


def counted_input_prefix(
    usage: ContextUsageState,
    request: ModelRequest,
    *,
    provider_name: str,
    model: str,
) -> tuple[int, int] | None:
    """The provider's counted prefix ``(tokens, count)`` for ``request``, including its answer.

    Returns ``None`` unless ``usage`` reports a positive input count covering an exact prefix
    of ``request.messages`` for ``provider_name`` and ``model`` (allowing a single trailing
    layer, such as a fork overlay, that shifted behind the new turn). When ``request`` carries
    provider-kept ``response_ref`` state, ``usage.last_output_tokens`` must also be positive
    and the tail must carry only a single leading assistant ``response_ref``.
    """

    counted = _counted_messages_prefix(
        usage,
        request.messages,
        provider_name=provider_name,
        model=model,
    )
    if counted is None:
        return None
    tokens, count = counted
    # Usage normalization fills in 0 for an omitted counter on generic providers, so a
    # non-positive count does not prove the prefix was actually measured.
    if tokens <= 0:
        return None
    tail = request.messages[count:]
    if _provider_keeps(request):
        if (
            usage.last_output_tokens is None
            or usage.last_output_tokens <= 0
            or not _single_leading_assistant_response_ref(tail)
        ):
            return None
        return (tokens + usage.last_output_tokens, count)
    # The answer comes back as input; include its reported count when available.
    return (tokens + (usage.last_output_tokens or 0), count)


def _option_path(provider: ModelProvider) -> tuple[str, ...]:
    path = provider.output_token_option_path()
    if path is None:
        raise ForkCapRequestRefused(
            f"Provider {provider.name!r} cannot cap a request's output tokens, so it cannot "
            "run a fork under a cap."
        )
    return path


def _require_input_within(
    request: ModelRequest,
    provider: ModelProvider,
    max_input_tokens: int,
    counted: tuple[int, int] | None = None,
) -> None:
    if _service_runs_tools(request, provider):
        bound = None
    else:
        bound = request_input_token_upper_bound(request, provider)
        if bound is None:
            sized = (
                _sized_input_tokens(request, provider, counted)
                if _provider_keeps(request)
                else None
            )
            window = _context_window(provider, request.model)
            bound = min((size for size in (sized, window) if size is not None), default=None)
    if bound is None:
        raise ForkCapRequestRefused(
            "A request with hosted tools, or with files or other input its size can't bound "
            "and a model without a known context window, cannot run under a fork's cap."
        )
    if bound > max_input_tokens:
        raise ForkCapRequestRefused(
            f"The request may use up to {bound} input tokens, more than the fork's cap "
            f"reserves ({max_input_tokens}); raise the reservation's max_input_tokens."
        )


def _context_window(provider: ModelProvider, model: str) -> int | None:
    from cayu.providers._output_caps import bundled_model_catalog

    info = bundled_model_catalog().resolve(
        provider_name=provider.billing_provider_name or provider.name, model=model
    )
    return None if info is None else info.context_window


def bound_fork_cap_request(
    request: ModelRequest,
    provider: ModelProvider,
    limits: Iterable[BudgetLimit],
    *,
    counted: tuple[int, int] | None = None,
) -> ModelRequest:
    """Clamp output to the reservation and refuse input that may not fit it."""

    reserved = fork_cap_reservation(limits)
    if reserved is None:
        return request
    max_input_tokens, max_output_tokens = reserved
    path = _option_path(provider)
    _require_input_within(request, provider, max_input_tokens, counted)
    return _clamp_output_tokens(request, path, max_output_tokens)


class CallSizeUnknown(ValueError):
    """Nothing bounds what a model call can use, so a spending ceiling can't hold it."""


async def call_size(
    provider: ModelProvider,
    provider_name: str,
    request: ModelRequest,
    counted: tuple[int, int] | None = None,
) -> BudgetReservation:
    """The most tokens one call can use, which a spending ceiling holds before it is sent.

    Output is the cap the adapter reports it will send, or else the model's own limit, or
    its context window. Input is the request's size in bytes, or the model's context window
    when that is smaller or bytes can't bound the input (files, hosted tools, a conversation
    the provider keeps). ``counted`` is what the provider last counted for the first messages
    of this very request with its answer to them, and how many those messages are: that count
    then stands for their bytes. The rest of the request is sized whole, tools and options
    included, since they can have changed since the count. The
    limits come from the bundled model catalog, and for a model it doesn't list from the
    service itself.
    """

    from cayu.providers._output_caps import bundled_model_catalog

    info = bundled_model_catalog().resolve(provider_name=provider_name, model=request.model)
    if info is None:
        served = await provider.served_model_catalog()
        info = (
            None
            if served is None
            else served.resolve(provider_name=provider_name, model=request.model)
        )
    window = None if info is None else info.context_window
    sized = _sized_input_tokens(request, provider, counted)
    max_input_tokens = min((size for size in (sized, window) if size is not None), default=None)
    if max_input_tokens is None:
        raise CallSizeUnknown(
            f"{provider_name}/{request.model} has no known context window, which has to bound "
            "a request with files, hosted tools or a conversation the provider keeps. An entry for the model in the catalog its "
            "provider serves gives it one."
        )
    output_limit = None if info is None else info.max_output_tokens
    max_output_tokens = min(
        (cap for cap in (_sent_output_cap(provider, request), output_limit) if cap is not None),
        default=window,
    )
    if max_output_tokens is None:
        raise CallSizeUnknown(
            f"{provider_name}/{request.model} has no known output limit or context window, and "
            f"the request sets no output cap. Set {_output_option(provider)} in the agent's "
            "provider_options."
        )
    return BudgetReservation(
        max_input_tokens=max(max_input_tokens, 1), max_output_tokens=max_output_tokens
    )


def _response_ref_count(message: Message) -> int:
    return sum(
        1
        for part in message.content
        if isinstance(part, ProviderStatePart) and part.state.get("type") == "response_ref"
    )


def _has_provider_kept_state(messages: Iterable[Message]) -> bool:
    return any(_response_ref_count(message) > 0 for message in messages)


def _provider_keeps(request: ModelRequest) -> bool:
    """Whether the provider adds earlier turns it kept, which aren't in the request's bytes."""

    return _has_provider_kept_state(request.messages)


def _single_leading_assistant_response_ref(messages: list[Message]) -> bool:
    """Whether ``messages`` has one ``response_ref`` on its leading assistant reply only."""

    return (
        bool(messages)
        and messages[0].role is MessageRole.ASSISTANT
        and _response_ref_count(messages[0]) == 1
        and not _has_provider_kept_state(messages[1:])
    )


def _output_option(provider: ModelProvider) -> str:
    path = provider.output_token_option_path()
    return "an output cap" if path is None else ".".join(path)


def _sent_output_cap(provider: ModelProvider, request: ModelRequest) -> int | None:
    controls = provider.request_controls(request)
    if controls is not None:
        value: Any = controls.max_output_tokens
    else:
        # The adapter doesn't report what it sends, but says where it reads its cap.
        value = request.options
        for key in provider.output_token_option_path() or ():
            value = value.get(key) if isinstance(value, dict) else None
    return value if type(value) is int and value > 0 else None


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
    request: ModelRequest,
    provider: ModelProvider,
    limits: Iterable[BudgetLimit],
    *,
    counted: tuple[int, int] | None = None,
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
    _require_input_within(request, provider, max_input_tokens, counted)
    value: Any = request.options
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    if not (type(value) is int and 0 < value <= max_output_tokens):
        raise ForkCapRequestRefused(
            "This request does not cap its output tokens within the fork cap's "
            f"reservation ({max_output_tokens})."
        )
