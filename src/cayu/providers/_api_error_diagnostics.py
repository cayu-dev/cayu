"""Bounded labels of how a provider answered.

Only ``is_http_refusal`` decides anything: whether a request cost nothing.
"""

from collections.abc import Mapping

from cayu.providers._rejection_diagnostics import rejection_fields, unavailable

API_CLASSIFICATION_REASONS = frozenset(
    {
        "explicit_status_conflict",
        "identity_conflict",
        "status_identity_conflict",
        "recognized_identity",
        "explicit_status",
        "unsupported_identity",
        "absent_identity",
    }
)
API_CLASSIFICATION_ORIGINS = frozenset({"http", "stream"})
API_REQUEST_MODES = frozenset({"streaming", "non_streaming"})
# HTTP statuses with which a server refuses a streamed request before opening
# its stream: malformed (400), unauthenticated or forbidden (401, 403), unknown
# route or model (404), unpaid, over quota or rate limited (402, 429). Left
# out: 409, which a gateway can return for a generation that ran and is billed
# or whose outcome it does not know; 413 and 422, which a buffering proxy can
# return after forwarding; timeouts (408), upstream failures (424),
# client-closed (499) and every 5xx, since work may have started before them.
PRE_OUTPUT_REFUSAL_STATUS_CODES = frozenset({400, 401, 402, 403, 404, 429})


def is_http_refusal(payload: Mapping[str, object]) -> bool:
    """Whether an error's payload says the HTTP response itself refused the request.

    The same status can arrive inside a stream after work was done (an OpenAI
    ``response.failed`` is mapped to 429 or 400 by its code), and adapters that
    do not report the origin cannot tell the two apart, so both stay unknown.
    The request must also have been a streamed one: a gateway can answer a
    non-streaming request's error status after the model ran.
    """

    status_code = payload.get("status_code")
    return (
        payload.get("provider_api_classification_origin") == "http"
        and type(status_code) is int
        and status_code in PRE_OUTPUT_REFUSAL_STATUS_CODES
    )


def transport_fields(
    origin: object, mode: object, *, credential_values: tuple[str, ...] = ()
) -> dict[str, str]:
    """Revalidate both transport labels at every exception and event boundary."""
    return {
        key: value
        for key, value, vocabulary in (
            ("provider_api_classification_origin", origin, API_CLASSIFICATION_ORIGINS),
            ("provider_api_request_mode", mode, API_REQUEST_MODES),
        )
        if type(value) is str
        and value in vocabulary
        and not any(secret and secret in value for secret in credential_values)
    }


def api_error_diagnostic_fields(
    exc: Exception, *, credential_values: tuple[str, ...] = ()
) -> dict[str, str]:
    fields = rejection_fields(
        getattr(exc, "rejection_diagnostic", None), credential_values=credential_values
    )
    status = getattr(exc, "status_code", None)
    if not fields and type(status) is int and status >= 400:
        fields = unavailable("body_unavailable")
    # Responses already classifies its errors and uses that classification
    # for compaction. Preserve even its explicit None on status-only errors.
    origin = getattr(exc, "classification_origin", getattr(exc, "_api_transport_origin", None))
    fields.update(
        transport_fields(
            origin, getattr(exc, "_api_request_mode", None), credential_values=credential_values
        )
    )
    reason = getattr(exc, "classification_reason", None)
    if (
        type(reason) is str
        and reason in API_CLASSIFICATION_REASONS
        and not any(secret and secret in reason for secret in credential_values)
    ):
        fields["provider_api_classification_reason"] = reason
    return fields
