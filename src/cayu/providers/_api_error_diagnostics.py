"""Bounded diagnostic labels; these never grant retry or settlement authority."""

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
