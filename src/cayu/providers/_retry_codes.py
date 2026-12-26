"""When a retry policy's named error code may override a provider's "do not retry".

`RetryPolicy.retry_on_error_codes` acts only on positive evidence that the provider
refused the request before running it: `ModelProviderError._request_refused`, set by the
code that read the answer. An adapter that does not supply it, or a copy that
loses it, leaves the provider's verdict in force.
"""

from __future__ import annotations

from cayu.providers._policy_refusals import POLICY_REFUSAL_CODES, is_policy_refusal
from cayu.providers.base import ModelContextOverflowError, ModelProviderError

# A context overflow is recovered by shrinking the request, and a policy refusal by
# another model; sending the same request again helps neither.
OTHER_RECOVERY_ERROR_CODES = POLICY_REFUSAL_CODES | frozenset({"context_length_exceeded"})


def policy_retryable_error_code(failure: object) -> str | None:
    """The provider's code when a retry policy may act on it, else None."""
    if (
        not isinstance(failure, ModelProviderError)
        or failure._request_refused is not True
        or isinstance(failure, ModelContextOverflowError)
        or failure.limit_refusal
        or failure.error_type == "insufficient_quota"
        or is_policy_refusal(failure)
    ):
        return None
    return failure.error_code
