"""Explicit public exports; implementations load on first access."""

EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_SLOT": ("cayu.connectors.email.client", "DEFAULT_SLOT"),
    "EmailAttachment": ("cayu.connectors.email.client", "EmailAttachment"),
    "EmailClient": ("cayu.connectors.email.client", "EmailClient"),
    "EmailContent": ("cayu.connectors.email.client", "EmailContent"),
    "EmailError": ("cayu.connectors.email.client", "EmailError"),
    "approval_policy": ("cayu.connectors.email.toolkit", "approval_policy"),
    "resume_on_reply": ("cayu.connectors.email.replies", "resume_on_reply"),
    "review_fields": ("cayu.connectors.email.toolkit", "review_fields"),
    "tools": ("cayu.connectors.email.toolkit", "tools"),
}

PUBLIC_NAMES = sorted(EXPORTS)
