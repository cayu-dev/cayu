"""Explicit public exports; implementations load on first access."""

EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_SLOT": ("cayu.connectors.email.client", "DEFAULT_SLOT"),
    "EmailAttachment": ("cayu.connectors.email.client", "EmailAttachment"),
    "EmailClient": ("cayu.connectors.email.client", "EmailClient"),
    "EmailContent": ("cayu.connectors.email.client", "EmailContent"),
    "EmailError": ("cayu.connectors.email.client", "EmailError"),
}

PUBLIC_NAMES = sorted(EXPORTS)
