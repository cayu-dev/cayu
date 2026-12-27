from __future__ import annotations

import math
import random
import re
from typing import Any

from cayu.providers._retry_codes import OTHER_RECOVERY_ERROR_CODES
from cayu.providers._retry_decision import RetryDecision as RetryDecision
from cayu.providers._retry_decision import RetryDisposition as RetryDisposition
from cayu.providers._retry_decision import RetryReason as RetryReason
from cayu.providers._retry_decision import RetrySuppression as RetrySuppression
from cayu.providers.retry_policy import (
    DEFAULT_RETRYABLE_STATUS_CODES as DEFAULT_RETRYABLE_STATUS_CODES,
)
from cayu.providers.retry_policy import RATE_LIMIT_STATUS_CODES as RATE_LIMIT_STATUS_CODES
from cayu.providers.retry_policy import RetryErrorCode as RetryErrorCode
from cayu.providers.retry_policy import RetryPolicy as RetryPolicy
from cayu.providers.retry_policy import copy_retry_policy as copy_retry_policy

_STATUS_CODE_PATTERNS = (
    re.compile(r"\bHTTP\s+(?:status\s+)?(?:code\s+)?([1-5][0-9][0-9])\b", re.IGNORECASE),
    re.compile(r"\bHTTP/[0-9.]+\s+([1-5][0-9][0-9])\b", re.IGNORECASE),
    re.compile(r"\bstatus(?:[_\s-]?code)?\s*[:=]?\s*([1-5][0-9][0-9])\b", re.IGNORECASE),
)
_TIMEOUT_PATTERNS = (
    "timeout",
    "timed out",
    "read timed out",
    "connect timed out",
    "stream idle timeout",
)
_CONNECTION_PATTERNS = (
    "connection reset",
    "connection aborted",
    "connection refused",
    "connection error",
    "network",
    "temporarily unavailable",
    "temporary failure",
)
_RATE_LIMIT_PATTERNS = (
    "rate limit",
    "too many requests",
)
_PERMANENT_ERROR_PATTERNS = (
    "insufficient_quota",
    "exceeded your current quota",
    "run out of credits",
    "out of credits",
    "monthly spend",
    "billing",
)


def retry_decision(
    *,
    policy: RetryPolicy,
    attempt: int,
    error: str,
    status_code: int | None = None,
    retryable: bool | None = None,
    retry_after_s: float | None = None,
    unknown_provider_error: bool = False,
    retryable_output: bool = False,
    suppression: RetrySuppression | None = None,
    elapsed_s: float | None = None,
    error_code: str | None = None,
) -> RetryDecision:
    """Classify one failed model attempt into a retry decision.

    `status_code`, `retryable`, and `retry_after_s` are the typed fields a
    provider exposes on `ModelProviderError`. When supplied they take precedence
    over reparsing `error` text: `status_code` seeds classification directly,
    `retryable=False` forces a terminal decision, and `retry_after_s` overrides
    the computed backoff so a provider `Retry-After` directive is honored. They
    default to `None` so string-only callers keep the legacy regex behavior.
    `unknown_provider_error=True` identifies a provider failure that retained no
    safe retry classification after typed parsing. Such failures use the stricter
    `max_unknown_attempts` ceiling and never consume the caller's full general
    retry budget by default. `suppression` carries existing runtime authority
    independently of the provider verdict and always prevents another attempt.
    `disposition` explains terminal decisions even when `reason` is absent.
    `retryable_output` marks a caller-validated output failure, independently of
    transport retry settings. It requires an explicit retryable verdict and no
    HTTP status; suppression and the general attempt ceiling still apply.
    `elapsed_s` is the time since the model step's first attempt started. With
    it, a rate-limit or overload failure is paced by the policy's
    `max_retry_elapsed_s`; without it the budget does not apply.
    `error_code` is the provider's own code, matched against the policy's
    `retry_on_error_codes`. Pass it only for a request the provider refused instead of
    answering. A match overrides `retryable=False` and is reported as
    `matched_error_code`; suppression and every limit still apply.
    """

    policy = copy_retry_policy(policy)
    if type(attempt) is not int:
        raise TypeError("attempt must be an integer.")
    if attempt < 1:
        raise ValueError("attempt must be greater than or equal to 1.")
    if type(error) is not str:
        raise TypeError("error must be a string.")
    if type(unknown_provider_error) is not bool:
        raise TypeError("unknown_provider_error must be a boolean.")
    if type(retryable_output) is not bool:
        raise TypeError("retryable_output must be a boolean.")
    if retry_after_s is not None:
        if type(retry_after_s) not in {int, float}:
            raise ValueError("retry_after_s must be a finite non-negative number.")
        try:
            retry_after_s = float(retry_after_s)
        except OverflowError:
            raise ValueError("retry_after_s must be a finite non-negative number.") from None
        if not math.isfinite(retry_after_s) or retry_after_s < 0:
            raise ValueError("retry_after_s must be a finite non-negative number.")
    if elapsed_s is not None and (
        type(elapsed_s) not in {int, float} or not math.isfinite(elapsed_s) or elapsed_s < 0
    ):
        raise ValueError("elapsed_s must be a finite non-negative number.")

    if suppression is not None and type(suppression) is not RetrySuppression:
        raise TypeError("suppression must be a RetrySuppression or None.")
    reason, classified_status = classify_retryable_error(
        policy=policy,
        error=error,
        status_code=status_code,
        retryable=retryable,
        error_code=error_code,
    )
    if (
        retryable_output
        and retryable is True
        and classified_status is None
        and not _is_permanent_provider_error(
            status_code=classified_status, normalized_error=error.lower()
        )
    ):
        reason = RetryReason.OUTPUT
    if (
        reason is None
        and unknown_provider_error
        and status_code is None
        and retryable is None
        # A kind that the policy switches off is known, and stays terminal.
        and not _recognized_message_retry_reasons(error.lower())
    ):
        reason = RetryReason.UNKNOWN_PROVIDER
    if suppression is not None:
        reason = None
    if reason is RetryReason.UNKNOWN_PROVIDER:
        effective_max_attempts = min(policy.max_attempts, policy.max_unknown_attempts)
    elif reason is None:
        # A terminal classification cannot consume any later caller-authorized
        # attempt. Preserve the general ceiling separately while reporting the
        # actual ceiling that applied to this failure.
        effective_max_attempts = attempt
    else:
        effective_max_attempts = policy.max_attempts
    can_retry = reason is not None and attempt < effective_max_attempts
    budget_remaining_s = (
        _rate_limit_budget_remaining(policy, reason, classified_status, elapsed_s, error)
        if can_retry
        else None
    )
    if budget_remaining_s is not None and budget_remaining_s <= 0:
        # The time budget ran out before the attempts did. Report it as the
        # configured retries running out, which also lets failover proceed.
        can_retry = False
        effective_max_attempts = attempt
    if suppression is not None:
        disposition = RetryDisposition.SUPPRESSED
    elif can_retry:
        disposition = RetryDisposition.RETRY_SCHEDULED
    elif reason is RetryReason.UNKNOWN_PROVIDER and effective_max_attempts < policy.max_attempts:
        disposition = RetryDisposition.UNKNOWN_PROVIDER_ATTEMPT_CAP
    elif reason is not None:
        disposition = RetryDisposition.CONFIGURED_ATTEMPT_EXHAUSTION
    elif retryable is False:
        disposition = RetryDisposition.EXPLICIT_NONRETRYABLE
    elif _is_permanent_provider_error(
        status_code=classified_status, normalized_error=error.lower()
    ):
        disposition = RetryDisposition.PERMANENT_PROVIDER_ERROR
    elif (
        classified_status is not None
        or retryable is True
        or _recognized_message_retry_reasons(error.lower())
    ):
        disposition = RetryDisposition.POLICY_DISALLOWED
    else:
        disposition = RetryDisposition.CLASSIFICATION_UNAVAILABLE
    return RetryDecision(
        retry=can_retry,
        disposition=disposition,
        suppression=suppression,
        provider_retryable=retryable,
        reason=reason,
        status_code=classified_status,
        delay_seconds=(
            _retry_delay(
                policy,
                attempt,
                retry_after_s=retry_after_s,
                budget_remaining_s=budget_remaining_s,
                retries_left=effective_max_attempts - attempt,
            )
            if can_retry
            else 0.0
        ),
        attempt=attempt,
        next_attempt=attempt + 1 if can_retry else None,
        max_attempts=policy.max_attempts,
        effective_max_attempts=effective_max_attempts,
        matched_error_code=(
            error_code
            if reason is not None
            and _policy_names_error_code(policy, error_code, status_code, error)
            else None
        ),
    )


def classify_retryable_error(
    *,
    policy: RetryPolicy,
    error: str,
    status_code: int | None = None,
    retryable: bool | None = None,
    error_code: str | None = None,
) -> tuple[RetryReason | None, int | None]:
    """Classify a failure into a retry reason and effective HTTP status code.

    A typed `status_code` (e.g. from `ModelProviderError.status_code`) is
    preferred over the regex scan of `error`. A typed `retryable` flag is the
    provider's own tri-state verdict: `False` short-circuits to a terminal
    decision, `True` is honored as a transient failure when neither the status
    code nor the message text already matched a configured pattern, unless the
    text names a kind the policy switches off.

    An `error_code` the policy names in `retry_on_error_codes` is retried when
    nothing else made the failure retryable, `retryable=False` included. It does
    not override a permanent quota or billing error, a policy refusal or a context
    overflow.
    """

    reason, effective_status = _classify_without_error_code(
        policy=policy, error=error, status_code=status_code, retryable=retryable
    )
    if error_code is not None and type(error_code) is not str:
        raise TypeError("error_code must be a string or None.")
    if reason is None and _policy_names_error_code(policy, error_code, status_code, error):
        reason = RetryReason.ERROR_CODE
    return reason, effective_status


def _policy_names_error_code(
    policy: RetryPolicy, error_code: str | None, status_code: int | None, error: str
) -> bool:
    return (
        error_code is not None
        and error_code not in OTHER_RECOVERY_ERROR_CODES
        and any(
            named.code == error_code and named.status_code in (None, status_code)
            for named in policy.retry_on_error_codes
        )
        and not _is_permanent_provider_error(
            status_code=status_code if status_code is not None else _http_status_code(error),
            normalized_error=f"{error}\n{error_code}".lower(),
        )
    )


def _classify_without_error_code(
    *,
    policy: RetryPolicy,
    error: str,
    status_code: int | None,
    retryable: bool | None,
) -> tuple[RetryReason | None, int | None]:
    policy = copy_retry_policy(policy)
    if type(error) is not str:
        raise TypeError("error must be a string.")
    if status_code is not None and (
        type(status_code) is not int or status_code < 100 or status_code > 599
    ):
        raise ValueError("status_code must be a valid HTTP status code.")
    if retryable is not None and type(retryable) is not bool:
        raise TypeError("retryable must be a boolean.")
    normalized = error.lower()

    effective_status = status_code if status_code is not None else _http_status_code(error)

    # The provider already classified this failure as terminal; don't burn a
    # retry on an error it told us can never succeed as-is.
    if retryable is False:
        return None, effective_status

    if _is_permanent_provider_error(status_code=effective_status, normalized_error=normalized):
        return None, effective_status

    if effective_status is not None and effective_status in policy.retry_on_status_codes:
        return RetryReason.HTTP_STATUS, effective_status

    recognized_reasons = _recognized_message_retry_reasons(normalized)
    if policy.retry_on_rate_limit and RetryReason.RATE_LIMIT in recognized_reasons:
        return RetryReason.RATE_LIMIT, effective_status

    if policy.retry_on_timeout and RetryReason.TIMEOUT in recognized_reasons:
        return RetryReason.TIMEOUT, effective_status

    if policy.retry_on_connection_error and RetryReason.CONNECTION in recognized_reasons:
        return RetryReason.CONNECTION, effective_status

    # The provider explicitly flagged the failure retryable, but neither its
    # status code nor the message text names a kind. Honor the typed signal as a
    # transient (connection-class) failure rather than drop a retry the provider
    # asked for. A failure whose kind is known and switched off stays terminal.
    if retryable is True and policy.retry_on_connection_error and not recognized_reasons:
        return RetryReason.CONNECTION, effective_status

    return None, effective_status


def _recognized_message_retry_reasons(normalized_error: str) -> tuple[RetryReason, ...]:
    """Recognize message categories independently of policy eligibility.

    Keep every match: disabling one category must not mask another enabled
    category.
    """
    return tuple(
        reason
        for reason, patterns in (
            (RetryReason.RATE_LIMIT, _RATE_LIMIT_PATTERNS),
            (RetryReason.TIMEOUT, _TIMEOUT_PATTERNS),
            (RetryReason.CONNECTION, _CONNECTION_PATTERNS),
        )
        if any(pattern in normalized_error for pattern in patterns)
    )


def retry_event_payload(
    *,
    decision: RetryDecision,
    provider_name: str,
    model: str,
    step: int,
    error: str,
) -> dict[str, Any]:
    if type(decision) is not RetryDecision:
        raise TypeError("decision must be a RetryDecision.")
    return {
        **retry_diagnostic_payload(decision),
        "provider": provider_name,
        "model": model,
        "step": step,
        "attempt": decision.attempt,
        "next_attempt": decision.next_attempt,
        "max_attempts": decision.max_attempts,
        "effective_max_attempts": decision.effective_max_attempts,
        "delay_seconds": decision.delay_seconds,
        "reason": None if decision.reason is None else decision.reason.value,
        "status_code": decision.status_code,
        "error": error,
    }


def retry_diagnostic_payload(decision: RetryDecision) -> dict[str, Any]:
    """Content-free decision evidence shared by error, retry, and discard events."""
    matched = decision.matched_error_code
    return {
        **({} if matched is None else {"matched_error_code": matched}),
        "retry": decision.retry,
        "retry_disposition": decision.disposition.value,
        "retry_suppression": None if decision.suppression is None else decision.suppression.value,
        "provider_retryable": decision.provider_retryable,
    }


def _http_status_code(error: str) -> int | None:
    for pattern in _STATUS_CODE_PATTERNS:
        match = pattern.search(error)
        if match is not None:
            return int(match.group(1))
    return None


def _is_permanent_provider_error(*, status_code: int | None, normalized_error: str) -> bool:
    if not any(pattern in normalized_error for pattern in _PERMANENT_ERROR_PATTERNS):
        return False
    if status_code is None:
        return True
    return 400 <= status_code < 500


def _rate_limit_budget_remaining(
    policy: RetryPolicy,
    reason: RetryReason | None,
    status_code: int | None,
    elapsed_s: float | None,
    error: str,
) -> float | None:
    """Seconds left in the rate-limit time budget, or None when it does not apply."""

    if policy.max_retry_elapsed_s is None or elapsed_s is None:
        return None
    if reason is RetryReason.ERROR_CODE and (
        RetryReason.RATE_LIMIT in _recognized_message_retry_reasons(error.lower())
    ):
        # Only the named code allowed the retry; the message still says what it waits for.
        reason = RetryReason.RATE_LIMIT
    if reason is not RetryReason.RATE_LIMIT and status_code not in RATE_LIMIT_STATUS_CODES:
        return None
    return policy.max_retry_elapsed_s - float(elapsed_s)


def _retry_delay(
    policy: RetryPolicy,
    attempt: int,
    *,
    retry_after_s: float | None = None,
    budget_remaining_s: float | None = None,
    retries_left: int = 1,
) -> float:
    if retry_after_s is not None:
        # A provider `Retry-After` directive is authoritative: waiting less just
        # earns another rejection. Still bound it by `max_delay_s` so a hostile
        # or buggy header can't stall the run indefinitely.
        delay = float(min(retry_after_s, policy.max_delay_s))
    else:
        base_delay = policy.initial_delay_s * (policy.backoff_multiplier ** (attempt - 1))
        delay = min(base_delay, policy.max_delay_s)
        # An explicit zero initial delay remains a no-wait policy even when the
        # default jitter is enabled. This keeps deterministic tests and callers
        # able to disable backoff without restating both fields.
        if delay > 0 and policy.jitter_s > 0:
            delay += random.uniform(0, policy.jitter_s)
        delay = float(min(delay, policy.max_delay_s))
    if budget_remaining_s is not None and attempt > 1 and policy.initial_delay_s > 0:
        # The first retry keeps ordinary backoff, so a brief rate limit costs
        # no more than before. Later retries spread the time that is left over
        # the attempts that are left, growing by the backoff multiplier, so a
        # sustained limit is waited out instead of exhausting the attempts at
        # once. An explicit zero initial delay stays a no-wait policy.
        retries = max(1, retries_left)
        multiplier = policy.backoff_multiplier
        share = (
            1.0 / retries if multiplier == 1.0 else (multiplier - 1.0) / (multiplier**retries - 1.0)
        )
        delay = min(max(delay, budget_remaining_s * share), policy.max_delay_s)
    if budget_remaining_s is not None:
        delay = min(delay, budget_remaining_s)
    return float(delay)
