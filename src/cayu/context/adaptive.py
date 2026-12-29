"""Checkpoint compaction that sizes itself to the model each request uses.

``AdaptiveCompactionContextPolicy`` reads the active model's context window and
output limit from a ``ModelCatalog`` on every request, then runs a size-based
``CheckpointCompactionContextPolicy`` with numbers derived from them:

    trigger = window - reply reserve - summary reserve - margin

Compaction starts when the estimated input of the next request reaches the
trigger, and aims to keep at most half the trigger verbatim, so a compaction
frees at least as much as it keeps.

The local estimate can count fewer tokens than the provider will. Before each
decision the policy computes an upper bound on the provider's count (every token
covers at least one byte of the request's JSON); when that bound reaches the
trigger it asks the provider for the exact count, and without one it decides on
the bound.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from cayu._validation import compact_json_utf8_size, require_clean_nonblank
from cayu.agents import AgentSpec
from cayu.budgets.pricing import ModelCatalog, default_model_catalog, dump_model_catalog
from cayu.context.base import (
    CheckpointCompactionContextPolicy,
    ContextBuildError,
    ContextBuildResult,
    ContextCompactor,
    ContextRequest,
    ModelCompactor,
    ObservedDeltaContextEstimator,
    RuntimeManagedContextPolicy,
    TranscriptDigestCompactor,
    _attach_context_build_termination_diagnostics,
    _context_overhead_sha256,
    _counted_prefix,
    _estimate_model_facing_context_pressure,
    _provider_counted_estimate,
    _ProviderCountOutcome,
    _validate_max_attachment_results,
    _validate_nonnegative_int,
    _validate_optional_positive_int,
)
from cayu.events import EventType
from cayu.messages import Message
from cayu.providers.base import ModelProvider
from cayu.runtime._request_controls import output_token_cap

logger = logging.getLogger(__name__)


class UnknownModelCapacityError(ValueError):
    """The model's context window or output limit is unknown and no fallback is set."""


class ContextWindowFallbackWarning(UserWarning):
    """A request was budgeted with the policy's fallback window or output limit."""


class ContextWindowSource(StrEnum):
    """Where a budget's context window came from."""

    MODEL_CATALOG = "model_catalog"
    FALLBACK = "fallback"


class ReplyReserveSource(StrEnum):
    """Where a budget's reply reserve came from."""

    REQUEST_LIMIT = "request_limit"
    MODEL_LIMIT = "model_limit"
    FALLBACK = "fallback"


class ContextPressureSource(StrEnum):
    """What a compaction decision was based on."""

    UPPER_BOUND_BELOW_TRIGGER = "upper_bound_below_trigger"
    """Even the upper bound is below the trigger, so no count was needed."""
    PROVIDER_COUNT = "provider_count"
    UPPER_BOUND = "upper_bound"
    """The provider has no count endpoint, so the decision used the upper bound."""
    COUNT_FAILED = "count_failed"
    """The count failed, so the decision used the upper bound."""


@dataclass(frozen=True)
class ContextPressureCheck:
    """The input-token reading one request's compaction decision used."""

    source: ContextPressureSource
    estimated_input_tokens: int
    upper_bound_input_tokens: int
    counted_input_tokens: int | None
    measured_input_tokens: int
    """The count when there is one, otherwise the upper bound or (below it) the estimate."""
    selection_input_tokens: int
    """The reading the compacted request will be judged by: the count when the provider
    counts, otherwise the byte bound without an anchor, because a compaction changes
    the prefix a previous provider count covered."""


@dataclass(frozen=True)
class ContextWindowBudget:
    """How one request's context window is divided.

    ``trigger_tokens`` is in estimated input tokens: compaction starts when the
    next request's estimated input reaches it. ``effective_window`` is the
    model's window lowered by any configured cap.
    """

    provider_name: str
    catalog_provider_name: str
    model: str
    context_window: int
    effective_window: int
    window_source: ContextWindowSource
    reply_reserve_tokens: int
    reply_reserve_source: ReplyReserveSource
    summary_reserve_tokens: int
    margin_tokens: int
    trigger_tokens: int
    retained_context_tokens: int

    @property
    def uses_fallback(self) -> bool:
        return (
            self.window_source is ContextWindowSource.FALLBACK
            or self.reply_reserve_source is ReplyReserveSource.FALLBACK
        )


@dataclass
class _ServedLimits:
    catalog: ModelCatalog | None = None


class AdaptiveCompactionContextPolicy(RuntimeManagedContextPolicy):
    """Compact a long session when its next request nears the active model's window.

    The policy looks up the provider and model every request uses
    (``request.agent``) in ``model_catalog``, so a session that switches to a smaller model compacts
    before its first request to it. It reserves room for:

    - the reply: the output cap the request carries (``ContextRequest.max_output_tokens``),
      bounded by the model's ``max_output_tokens``; without a cap, the model's limit;
    - the summary: the most the compactor can write. For ``ModelCompactor`` that is
      the output cap its own request carries, or its model's output limit; for
      ``TranscriptDigestCompactor`` it is ``max_summary_chars``, since the estimate
      counts at most one token per character. Other compactors need
      ``reserved_summary_tokens``;
    - ``estimation_margin_tokens``, an optional way to compact earlier.

    Because the local estimate can under-count, a decision near the trigger is
    made on the provider's exact count, or on a byte upper bound when the
    provider cannot count (see ``check_pressure``).

    ``max_context_tokens`` and ``max_context_ratio`` can only lower the window the
    trigger is computed from. ``retained_context_tokens`` can only lower how much
    recent context is kept verbatim (by default half the trigger). Unknown models
    raise ``UnknownModelCapacityError`` unless ``fallback_context_window`` (and, for
    a model with no known output limit, ``fallback_max_output_tokens``) is set; a
    request budgeted with a fallback emits ``ContextWindowFallbackWarning``.

    The catalog key for a provider is ``catalog_provider_names[registered name]``
    when given, else the provider's ``billing_provider_name`` (as pricing uses
    it), else its registered name.

    Without ``model_catalog``, when the compactor's provider serves its models' limits
    (``ModelProvider.serves_model_limits``, as the Gateway does), the first request for a
    model the bundled catalog doesn't list awaits ``provider.served_model_catalog()``,
    and the served entries replace the bundled ones for their provider. Nothing is read
    when the policy is built, so ``resolve_agent_budget`` before that request treats
    such a model as unlisted. A failed read, or a model the service doesn't list, is
    an unknown model as above, and a later request reads again until a read succeeds.
    Served limits are not part of ``configuration_material``: a service that changes
    them changes the budget of later requests, not the identity of stored sessions.

    ``uncompacted_if_unsized=True`` builds a request whose model can't be sized (an
    unknown model with no fallback, or a window too small for the reply, the summary
    and recent context) without compacting, as if the policy were off but keeping an
    earlier compaction's summary, and logs one warning per model instead of raising.
    An explicit compaction (``force_compaction``) still raises. A sized model is
    compacted exactly as without it, so it is not part of ``configuration_material``.

    A session's execution profile holds a ``model_catalog`` the application passes
    whole. Of the bundled catalog it holds only what this policy reads for the models
    the session can use (``bundled_model_limits``), so a Cayu release that adds or
    corrects other models doesn't stop stored sessions from resuming.
    """

    def __init__(
        self,
        *,
        compactor: ContextCompactor,
        model_catalog: ModelCatalog | None = None,
        catalog_provider_names: Mapping[str, str] | None = None,
        reserved_summary_tokens: int | None = None,
        estimation_margin_tokens: int = 0,
        max_context_tokens: int | None = None,
        max_context_ratio: float | None = None,
        retained_context_tokens: int | None = None,
        fallback_context_window: int | None = None,
        fallback_max_output_tokens: int | None = None,
        max_attachment_results: int = 1,
        uncompacted_if_unsized: bool = False,
    ) -> None:
        if not isinstance(compactor, ContextCompactor):
            raise TypeError("compactor must be a ContextCompactor.")
        if type(uncompacted_if_unsized) is not bool:
            raise TypeError("uncompacted_if_unsized must be a bool.")
        self.uncompacted_if_unsized = uncompacted_if_unsized
        # The (catalog provider, model) pairs already warned about running uncompacted.
        self._warned_unsized: set[tuple[str, str]] = set()
        # The provider whose served limits this policy reads on first need, if any.
        self._served_limits_provider: ModelProvider | None = None
        self._uses_bundled_catalog = model_catalog is None
        if model_catalog is None:
            model_catalog = default_model_catalog()
            provider = getattr(compactor, "provider", None)
            if isinstance(provider, ModelProvider) and provider.serves_model_limits:
                self._served_limits_provider = provider
        elif type(model_catalog) is not ModelCatalog:
            raise TypeError("model_catalog must be a ModelCatalog.")
        self.compactor = compactor
        self.model_catalog = ModelCatalog.model_validate(model_catalog.model_dump(mode="python"))
        # The served limits, once read; copies for other session models share it.
        self._served = _ServedLimits()
        # A copy whose compactor follows a session to another model (_with_compactor).
        self._follows_session_model = False
        # What such a copy reserves when nothing says how long that model's summary can be.
        self._unlisted_summary_reserve_tokens: int | None = None
        self.model_catalog_sha256 = hashlib.sha256(
            dump_model_catalog(self.model_catalog).encode("utf-8")
        ).hexdigest()
        self.catalog_provider_names = {
            require_clean_nonblank(name, "catalog_provider_names"): require_clean_nonblank(
                key, "catalog_provider_names"
            )
            for name, key in dict(catalog_provider_names or {}).items()
        }
        self.reserved_summary_tokens = _validate_optional_positive_int(
            reserved_summary_tokens, "reserved_summary_tokens"
        )
        self.estimation_margin_tokens = _validate_nonnegative_int(
            estimation_margin_tokens, "estimation_margin_tokens"
        )
        self.max_context_tokens = _validate_optional_positive_int(
            max_context_tokens, "max_context_tokens"
        )
        if max_context_ratio is not None:
            if type(max_context_ratio) not in (int, float) or not 0 < max_context_ratio <= 1:
                raise ValueError("max_context_ratio must be greater than 0 and at most 1.")
            max_context_ratio = float(max_context_ratio)
        self.max_context_ratio = max_context_ratio
        self.retained_context_tokens = _validate_optional_positive_int(
            retained_context_tokens, "retained_context_tokens"
        )
        self.fallback_context_window = _validate_optional_positive_int(
            fallback_context_window, "fallback_context_window"
        )
        self.fallback_max_output_tokens = _validate_optional_positive_int(
            fallback_max_output_tokens, "fallback_max_output_tokens"
        )
        self.max_attachment_results = _validate_max_attachment_results(max_attachment_results)
        # None only while the compactor's output limit waits for served limits; that
        # reserve is then set on first need and, like them, stays out of the identity.
        self.summary_reserve_tokens: int | None = self._summary_reserve(
            defer=self._served_limits_provider is not None
        )
        self._configured_summary_reserve_tokens = self.summary_reserve_tokens

    @property
    def _budget_catalog(self) -> ModelCatalog:
        """What budgets resolve against: model_catalog, with the served limits in place of
        their provider's entries once they are read. Only model_catalog is identity."""

        return self.model_catalog if self._served.catalog is None else self._served.catalog

    def _with_compactor(self, compactor: ContextCompactor) -> AdaptiveCompactionContextPolicy:
        """This policy for a session whose model ``compactor`` summarizes with.

        Only the summary reserve depends on the compactor's model. One that isn't known
        here is resolved, or refused, where a request is budgeted.
        """

        policy = copy.copy(self)
        policy.compactor = compactor
        policy._follows_session_model = True
        policy._unlisted_summary_reserve_tokens = self.fallback_max_output_tokens
        # Served limits stay out of the identity, for this model as for the agent's own.
        policy._configured_summary_reserve_tokens = policy._summary_reserve(
            defer=True, catalog=self.model_catalog
        )
        policy.summary_reserve_tokens = policy._summary_reserve(defer=True)
        return policy

    def _budgeted_without_served_limits(
        self, agent: AgentSpec, provider: ModelProvider
    ) -> CheckpointCompactionContextPolicy | None:
        """What an application gets from ``checkpoint_policy`` when it registers ``agent``,
        whatever this process has read since; None for a model that can't be sized then."""

        policy = copy.copy(self)
        policy._served = _ServedLimits()
        policy.summary_reserve_tokens = self._configured_summary_reserve_tokens
        try:
            return policy.checkpoint_policy(policy.resolve_agent_budget(agent, provider))
        except ValueError:
            return None

    def _summary_reserve(self, *, defer: bool, catalog: ModelCatalog | None = None) -> int | None:
        compactor = self.compactor
        bound = self._compactor_summary_bound(compactor, catalog or self._budget_catalog)
        if self.reserved_summary_tokens is not None:
            if bound is not None and self._follows_session_model:
                # The application chose the reserve for another model's summaries.
                return max(bound, self.reserved_summary_tokens)
            if bound is not None and self.reserved_summary_tokens < bound:
                raise ValueError(
                    f"reserved_summary_tokens={self.reserved_summary_tokens} is less than the "
                    f"compactor's own summary bound ({bound}), so the reserve would not hold."
                )
            return self.reserved_summary_tokens
        if bound is not None:
            return bound
        if type(compactor) is ModelCompactor:
            if defer:
                return None
            if self._unlisted_summary_reserve_tokens is not None:
                return self._unlisted_summary_reserve_tokens
            catalog_name = self.catalog_provider_name(
                compactor.provider.name, compactor.provider.billing_provider_name
            )
            raise UnknownModelCapacityError(
                f"The model catalog has no output limit for {catalog_name}/"
                f"{compactor.model}, and the ModelCompactor's options set no output cap. "
                "Add its ModelInfo to model_catalog, cap the compactor's output, or pass "
                "reserved_summary_tokens."
            )
        raise ValueError(
            f"Cayu cannot tell how long a {type(compactor).__name__} summary can be; "
            "pass reserved_summary_tokens with the most tokens one summary can take."
        )

    async def _read_served_limits(self, *, catalog_name: str, model: str) -> None:
        """Read the served limits, once one read succeeds, when a budget needs them."""

        provider = self._served_limits_provider
        if provider is None or self._served.catalog is not None:
            return
        if (
            self.summary_reserve_tokens is not None
            and self.model_catalog.resolve(provider_name=catalog_name, model=model) is not None
        ):
            return
        served = await provider.served_model_catalog()
        if served is None or self._served.catalog is not None:
            return
        names = {info.provider_name for info in served.models}
        self._served.catalog = ModelCatalog(
            catalog_version=f"{self.model_catalog.catalog_version}+{served.catalog_version}",
            generated_at=self.model_catalog.generated_at,
            models=(
                *(info for info in self.model_catalog.models if info.provider_name not in names),
                *served.models,
            ),
        )
        if self.summary_reserve_tokens is None or self._follows_session_model:
            self.summary_reserve_tokens = self._summary_reserve(defer=True)

    def _compactor_summary_bound(
        self, compactor: ContextCompactor, catalog: ModelCatalog
    ) -> int | None:
        provider = getattr(compactor, "provider", None)
        catalog_name = (
            ""
            if provider is None
            else self.catalog_provider_name(provider.name, provider.billing_provider_name)
        )
        return _summary_bound(compactor, catalog, catalog_name)

    def catalog_provider_name(self, provider_name: str, billing_provider_name: str | None) -> str:
        """The model-catalog provider key for a registered provider."""

        return self.catalog_provider_names.get(
            provider_name, billing_provider_name or provider_name
        )

    def resolve_budget(self, request: ContextRequest) -> ContextWindowBudget:
        """Divide this request's context window; raises when it cannot be sized.

        It uses the served limits only once they have been read; ``aresolve_budget``
        reads them first when they are needed.
        """

        if type(request) is not ContextRequest:
            raise TypeError("request must be a ContextRequest.")
        return self._budget(
            provider_name=request.agent.provider_name or request.session.provider_name,
            billing_provider_name=request.billing_provider_name,
            model=request.agent.model,
            cap=request.max_output_tokens,
        )

    async def aresolve_budget(self, request: ContextRequest) -> ContextWindowBudget:
        """``resolve_budget``, after reading the served limits if the budget needs them."""

        if type(request) is not ContextRequest:
            raise TypeError("request must be a ContextRequest.")
        provider_name = request.agent.provider_name or request.session.provider_name
        await self._read_served_limits(
            catalog_name=self.catalog_provider_name(provider_name, request.billing_provider_name),
            model=request.agent.model,
        )
        return self.resolve_budget(request)

    async def _budget_unless_uncompacted(
        self, request: ContextRequest
    ) -> ContextWindowBudget | None:
        """``aresolve_budget``, or None for a model ``uncompacted_if_unsized`` lets through.

        None means the request is built without compacting; the first one for each
        model logs why. Without the option, or for an explicit compaction, it raises.
        """

        try:
            return await self.aresolve_budget(request)
        except ValueError as error:
            # UnknownModelCapacityError, or a window too small for this policy.
            if not self.uncompacted_if_unsized or request.force_compaction:
                raise
            provider_name = request.agent.provider_name or request.session.provider_name
            key = (
                self.catalog_provider_name(provider_name, request.billing_provider_name),
                request.agent.model,
            )
            if key not in self._warned_unsized:
                self._warned_unsized.add(key)
                logger.warning("%s/%s runs without compaction: %s", provider_name, key[1], error)
            return None

    async def _uncompacted_messages(
        self, request: ContextRequest, *, checkpoint: dict[str, Any] | None
    ) -> list[Message]:
        # Projection compacts nothing and reads no size, so the sizes below only select
        # size-based mode, the one this policy's checkpoints are written in: the
        # smallest pair the policy accepts (recent context under the trigger).
        projection = CheckpointCompactionContextPolicy(
            compactor=self.compactor,
            compact_after_estimated_context_tokens=2,
            max_recent_context_tokens=1,
            enforce_recent_context_target=False,
            max_attachment_results=self.max_attachment_results,
        )
        return await projection.projected_messages(request, checkpoint=checkpoint)

    def resolve_agent_budget(
        self, agent: AgentSpec, provider: ModelProvider
    ) -> ContextWindowBudget:
        """Divide the window of ``agent``'s requests through ``provider``; raises when it cannot.

        It uses the output cap and catalog key the runtime gives those requests, so
        a caller can check when registering the agent that this policy fits its model.
        """

        # Imported here: cayu.runtime._context_request imports cayu.context.
        from cayu.runtime._context_request import agent_request_options

        return self._budget(
            provider_name=agent.provider_name or provider.name,
            billing_provider_name=provider.billing_provider_name,
            model=agent.model,
            cap=output_token_cap(provider, model=agent.model, options=agent_request_options(agent)),
        )

    def _budget(
        self,
        *,
        provider_name: str,
        billing_provider_name: str | None,
        model: str,
        cap: int | None,
    ) -> ContextWindowBudget:
        catalog_name = self.catalog_provider_name(provider_name, billing_provider_name)
        info = self._budget_catalog.resolve(provider_name=catalog_name, model=model)
        window = None if info is None else info.context_window
        model_output_limit = None if info is None else info.max_output_tokens
        if window is not None:
            window_source = ContextWindowSource.MODEL_CATALOG
        elif self.fallback_context_window is not None:
            window = self.fallback_context_window
            window_source = ContextWindowSource.FALLBACK
        else:
            raise UnknownModelCapacityError(
                f"The model catalog has no context window for provider {catalog_name!r} "
                f"(registered as {provider_name!r}), model {model!r}. Add "
                f"ModelInfo(provider_name={catalog_name!r}, model={model!r}, "
                "context_window=..., max_output_tokens=..., provenance=...) to the "
                "policy's model_catalog; or, if the catalog lists this model under another "
                f"provider key, pass catalog_provider_names={{{provider_name!r}: <that key>}}; "
                "or set fallback_context_window."
            )
        if cap is not None:
            reply = cap if model_output_limit is None else min(cap, model_output_limit)
            reply_source = ReplyReserveSource.REQUEST_LIMIT
        elif model_output_limit is not None:
            reply = model_output_limit
            reply_source = ReplyReserveSource.MODEL_LIMIT
        elif self.fallback_max_output_tokens is not None:
            reply = self.fallback_max_output_tokens
            reply_source = ReplyReserveSource.FALLBACK
        else:
            raise UnknownModelCapacityError(
                f"Neither the request nor the model catalog limits {provider_name}/{model}'s "
                "output. Set an output cap in the agent's provider options, add "
                "max_output_tokens to its ModelInfo, or set fallback_max_output_tokens."
            )
        effective = window
        if self.max_context_tokens is not None:
            effective = min(effective, self.max_context_tokens)
        if self.max_context_ratio is not None:
            effective = min(effective, math.floor(window * self.max_context_ratio))
        summary = self.summary_reserve_tokens
        if summary is None:
            # The compactor's output limit was to come from served limits not read yet.
            summary = self._summary_reserve(defer=False)
            if summary is None:
                raise AssertionError("An undeferred summary reserve is never None.")
        trigger = effective - reply - summary - self.estimation_margin_tokens
        # Keep at most half the trigger verbatim: each compaction then frees at
        # least as much as it keeps, so the next one needs that much new context.
        retained = trigger // 2
        if self.retained_context_tokens is not None:
            retained = min(retained, self.retained_context_tokens)
        # Invariants: the kept context (which includes the summary) holds more
        # than the summary, it plus the reply fits the window, and a compaction
        # frees at least as much as it keeps.
        if retained <= summary:
            raise ValueError(
                f"{provider_name}/{model}'s window of {effective} tokens is too small for "
                f"this policy: after reserving {reply} for the reply, {summary} for the "
                f"summary and {self.estimation_margin_tokens} for estimation, the trigger "
                f"is {trigger} tokens, which leaves no room to keep recent context."
            )
        if retained + reply > effective or retained > trigger - retained:
            raise AssertionError("Adaptive compaction budget invariants do not hold.")
        return ContextWindowBudget(
            provider_name=provider_name,
            catalog_provider_name=catalog_name,
            model=model,
            context_window=window,
            effective_window=effective,
            window_source=window_source,
            reply_reserve_tokens=reply,
            reply_reserve_source=reply_source,
            summary_reserve_tokens=summary,
            margin_tokens=self.estimation_margin_tokens,
            trigger_tokens=trigger,
            retained_context_tokens=retained,
        )

    def checkpoint_policy(
        self,
        budget: ContextWindowBudget,
        check: ContextPressureCheck | None = None,
        *,
        force: bool = False,
    ) -> CheckpointCompactionContextPolicy:
        """The size-based checkpoint compaction one budgeted request runs.

        The checkpoint policy decides on the local estimate. With a ``check``,
        its trigger is rescaled by the measured-to-estimated ratio, so it compacts
        exactly when the measured reading reaches the trigger. When it compacts
        (or ``force``), the kept-context target and the summary reserve are
        rescaled together by the ratio the compacted request will be judged by,
        so the kept context is about half the trigger by that reading and still
        holds more than the summary.
        """

        if type(budget) is not ContextWindowBudget:
            raise TypeError("budget must be a ContextWindowBudget.")
        trigger = budget.trigger_tokens
        retained = budget.retained_context_tokens
        summary = budget.summary_reserve_tokens
        if (
            check is not None
            and check.estimated_input_tokens > 0
            and check.measured_input_tokens > 0
        ):
            measured = check.measured_input_tokens
            estimated = check.estimated_input_tokens
            if measured >= trigger or force:
                # Compact. Decide in local-estimate units at the measured ratio,
                # and select what to keep at the ratio the compacted request will
                # be judged by. The kept context and the summary reserve scale
                # together, so the budget's "kept holds more than the summary"
                # holds in these units too.
                if measured >= trigger:
                    trigger = trigger * estimated // measured
                selection = max(check.selection_input_tokens, measured)
                retained = max(1, retained * estimated // selection)
                summary = summary * estimated // selection
                retained = max(retained, summary + 1)
                if retained >= trigger:
                    retained, summary = max(1, trigger - 1), min(summary, max(0, trigger - 2))
            elif measured < estimated:
                # A proven bound under the estimate: only loosen the trigger.
                trigger = trigger * estimated // measured
                retained = retained * estimated // measured
        # The checkpoint policy compares input plus the reply reserve, so its
        # trigger is the input trigger plus that reserve.
        policy = CheckpointCompactionContextPolicy(
            compactor=self.compactor,
            compact_after_estimated_context_tokens=trigger + budget.reply_reserve_tokens,
            max_recent_context_tokens=retained,
            reserved_output_tokens=budget.reply_reserve_tokens,
            reserved_summary_tokens=summary,
            enforce_recent_context_target=False,
            max_attachment_results=self.max_attachment_results,
        )
        # Lets an application's overflow policy, budgeted here for the agent's own model,
        # be budgeted again for a session on another one.
        policy._budgeted_by = self
        return policy

    async def check_pressure(
        self,
        request: ContextRequest,
        *,
        checkpoint: dict[str, Any] | None,
        budget: ContextWindowBudget | None = None,
    ) -> ContextPressureCheck:
        """Read this request's input tokens for the compaction decision.

        The provider is asked for a count only when the upper bound reaches the
        trigger. A count that fails, or a provider without one, leaves the
        upper bound as the reading, so the decision errs toward compacting.
        """

        if budget is None:
            budget = await self.aresolve_budget(request)
        projection = await self.checkpoint_policy(budget).projected_messages(
            request, checkpoint=checkpoint
        )
        return await self._check_messages(request, budget, projection)

    async def _check_messages(
        self,
        request: ContextRequest,
        budget: ContextWindowBudget,
        messages: list[Message],
    ) -> ContextPressureCheck:
        estimate = _estimate_model_facing_context_pressure(request=request, messages=messages)
        estimated = estimate.estimated_context_input_tokens
        upper = _input_token_upper_bound(request, messages)
        if upper < budget.trigger_tokens:
            return ContextPressureCheck(
                source=ContextPressureSource.UPPER_BOUND_BELOW_TRIGGER,
                estimated_input_tokens=estimated,
                upper_bound_input_tokens=upper,
                counted_input_tokens=None,
                measured_input_tokens=min(estimated, upper),
                selection_input_tokens=(
                    _input_token_upper_bound(request, messages, anchor=False)
                    if request.force_compaction
                    else min(estimated, upper)
                ),
            )
        counted, outcome = await _provider_counted_estimate(
            request=request,
            messages=messages,
            estimate=estimate,
            reserved_output_tokens=budget.reply_reserve_tokens,
        )
        count = counted.provider_count_input_tokens
        if outcome is _ProviderCountOutcome.COUNTED and count is not None:
            source = ContextPressureSource.PROVIDER_COUNT
        elif outcome is _ProviderCountOutcome.FAILED:
            source = ContextPressureSource.COUNT_FAILED
            logger.warning(
                "Input-token count for %s/%s failed; deciding compaction on the upper "
                "bound of %d tokens.",
                budget.provider_name,
                budget.model,
                upper,
            )
        else:
            source = ContextPressureSource.UPPER_BOUND
        return ContextPressureCheck(
            source=source,
            estimated_input_tokens=estimated,
            upper_bound_input_tokens=upper,
            counted_input_tokens=count,
            measured_input_tokens=upper if count is None else count,
            selection_input_tokens=(
                _input_token_upper_bound(request, messages, anchor=False)
                if count is None
                else count
            ),
        )

    async def build_with_checkpoint(
        self,
        request: ContextRequest,
        *,
        checkpoint: dict[str, Any] | None,
    ) -> ContextBuildResult:
        budget = await self._budget_unless_uncompacted(request)
        if budget is None:
            return ContextBuildResult(
                messages=await self._uncompacted_messages(request, checkpoint=checkpoint)
            )
        if budget.uses_fallback:
            warnings.warn(
                f"{budget.provider_name}/{budget.model} was budgeted with the fallback "
                f"window of {budget.context_window} tokens and reply reserve of "
                f"{budget.reply_reserve_tokens} tokens.",
                ContextWindowFallbackWarning,
                stacklevel=2,
            )
        check = await self.check_pressure(request, checkpoint=checkpoint, budget=budget)
        result = await self.checkpoint_policy(
            budget, check, force=request.force_compaction
        ).build_with_checkpoint(request, checkpoint=checkpoint)
        # An explicit compaction sends no model request; the next request is
        # checked before it is sent.
        if not request.force_compaction and any(
            item.event_type is EventType.CONTEXT_COMPACTION_COMPLETED
            for item in result.compaction_telemetry
        ):
            try:
                await self._require_fit(request, budget, result)
            except ContextBuildError:
                raise
            except BaseException as error:
                # The compaction finished; whatever stopped the fit check
                # (cancellation, a counter's authority failure) must not lose it.
                _attach_context_build_termination_diagnostics(
                    error,
                    compaction_telemetry=result.compaction_telemetry,
                    checkpoint=result.checkpoint,
                    checkpoint_event_payload=result.checkpoint_event_payload,
                    prepend=True,
                )
                raise
        return result

    async def _require_fit(
        self, request: ContextRequest, budget: ContextWindowBudget, result: ContextBuildResult
    ) -> None:
        """Refuse a compacted request that cannot be shown to fit the model's window."""

        limit = budget.context_window - budget.reply_reserve_tokens
        fit = await self._check_messages(
            request,
            # Measure against the hard limit, not the trigger.
            replace(budget, trigger_tokens=limit + 1),
            result.messages,
        )
        if fit.measured_input_tokens <= limit:
            return
        cause = ValueError(
            f"The compacted request to {budget.provider_name}/{budget.model} may need "
            f"{fit.measured_input_tokens} input tokens ({fit.source.value}), more than the "
            f"{limit} its window leaves beside the reply."
        )
        raise ContextBuildError(
            str(cause),
            compaction_telemetry=result.compaction_telemetry,
            checkpoint=result.checkpoint,
            checkpoint_event_payload=result.checkpoint_event_payload,
            cause=cause,
        )

    def bundled_model_limits(
        self, *, provider_name: str, billing_provider_name: str | None, model: str
    ) -> dict[str, int | None] | None:
        """What budgets read from the bundled catalog for one model, None where it is silent.

        Returns None with an application's own catalog, which ``configuration_material``
        already covers whole.
        """

        if not self._uses_bundled_catalog:
            return None
        info = self.model_catalog.resolve(
            provider_name=self.catalog_provider_name(provider_name, billing_provider_name),
            model=model,
        )
        return {
            "context_window": None if info is None else info.context_window,
            "max_output_tokens": None if info is None else info.max_output_tokens,
        }

    def configuration_material(self) -> dict[str, Any]:
        """Content-free configuration that identifies this policy's behaviour.

        It names the bundled catalog without its contents; ``bundled_model_limits``
        gives the part of them that identifies the policy for one model.
        """

        return {
            "kind": "adaptive_checkpoint_compaction",
            "version": 1,
            "model_catalog": (
                {"kind": "bundled"}
                if self._uses_bundled_catalog
                else {
                    "catalog_version": self.model_catalog.catalog_version,
                    "sha256": self.model_catalog_sha256,
                }
            ),
            "catalog_provider_names": dict(sorted(self.catalog_provider_names.items())),
            "summary_reserve_tokens": self._configured_summary_reserve_tokens,
            "estimation_margin_tokens": self.estimation_margin_tokens,
            "max_context_tokens": self.max_context_tokens,
            "max_context_ratio": self.max_context_ratio,
            "retained_context_tokens": self.retained_context_tokens,
            "fallback_context_window": self.fallback_context_window,
            "fallback_max_output_tokens": self.fallback_max_output_tokens,
            "max_attachment_results": self.max_attachment_results,
        }


def _input_token_upper_bound(
    request: ContextRequest, messages: list[Message], *, anchor: bool = True
) -> int:
    """The most input tokens a provider can count for ``messages`` in this request.

    Every token covers at least one byte, and the JSON framing of a message adds
    more bytes than a provider adds tokens for roles and separators, so a
    request's UTF-8 JSON size bounds its count. Attachments use the adapter's
    conservative per-attachment estimate. When the last provider count was for
    the same provider and model and covered an exact prefix of these messages,
    that count replaces the prefix's bytes.
    """

    projected = (
        messages
        if request.place_runtime_context is None
        else request.place_runtime_context(messages)
    )
    overhead = request.pressure_overhead
    estimator = ObservedDeltaContextEstimator()
    usage = request.context_usage
    provider_name = request.agent.provider_name or request.session.provider_name
    counted = (
        _counted_prefix(usage, projected, provider_name=provider_name, model=request.agent.model)
        if anchor
        else None
    )
    overhead_bytes = (
        compact_json_utf8_size(overhead.tools)
        + (compact_json_utf8_size(overhead.hosted_tools) if overhead.hosted_tools else 0)
        + compact_json_utf8_size(overhead.request_options)
        + len((overhead.structured_output_instruction or "").encode("utf-8"))
    )
    if counted is not None:
        counted_tokens, counted_messages = counted
        tail = projected[counted_messages:]
        current_overhead_sha256 = _context_overhead_sha256(overhead)
        overhead_unchanged = (
            usage.last_context_overhead_sha256 is not None
            and current_overhead_sha256 is not None
            and usage.last_context_overhead_sha256 == current_overhead_sha256
        )
        return (
            counted_tokens
            + _messages_upper_bound(estimator, tail, request)
            + (0 if overhead_unchanged else overhead_bytes)
        )
    return _messages_upper_bound(estimator, projected, request) + overhead_bytes


def _messages_upper_bound(
    estimator: ObservedDeltaContextEstimator, messages: list[Message], request: ContextRequest
) -> int:
    overhead = request.pressure_overhead
    return compact_json_utf8_size([message.model_dump(mode="json") for message in messages]) + sum(
        estimator.estimate_message_attachment_tokens(
            message,
            image_min_tokens=overhead.image_min_tokens,
            document_min_tokens=overhead.document_min_tokens,
            document_bytes_per_token=overhead.document_bytes_per_token,
        )
        for message in messages
    )


def _summary_bound(
    compactor: ContextCompactor, catalog: ModelCatalog, catalog_provider_name: str
) -> int | None:
    """The most estimated tokens one summary from a built-in compactor can take."""

    if type(compactor) is TranscriptDigestCompactor:
        # The local estimate counts at most one token per character.
        return compactor.max_summary_chars
    if type(compactor) is ModelCompactor:
        cap = output_token_cap(compactor.provider, model=compactor.model, options=compactor.options)
        if cap is not None:
            return cap
        info = catalog.resolve(provider_name=catalog_provider_name, model=compactor.model)
        if info is not None and info.max_output_tokens is not None:
            return info.max_output_tokens
    return None
