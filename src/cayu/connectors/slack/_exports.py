"""Explicit public exports; implementations load on first access."""

EXPORTS: dict[str, tuple[str, str]] = {
    "API_URL": ("cayu.connectors.slack.client", "API_URL"),
    "DEFAULT_PAGE_SIZE": ("cayu.connectors.slack.toolkit", "DEFAULT_PAGE_SIZE"),
    "DEFAULT_SLOT": ("cayu.connectors.slack.toolkit", "DEFAULT_SLOT"),
    "MAX_MESSAGE_CHARACTERS": ("cayu.connectors.slack.toolkit", "MAX_MESSAGE_CHARACTERS"),
    "MAX_PAGE_SIZE": ("cayu.connectors.slack.toolkit", "MAX_PAGE_SIZE"),
    "SlackClient": ("cayu.connectors.slack.client", "SlackClient"),
    "SlackError": ("cayu.connectors.slack.toolkit", "SlackError"),
    "approval_policy": ("cayu.connectors.slack.toolkit", "approval_policy"),
    "connections_from_environment": (
        "cayu.connectors.slack.credentials",
        "connections_from_environment",
    ),
    "review_fields": ("cayu.connectors.slack.toolkit", "review_fields"),
    "token_connections": ("cayu.connectors.slack.credentials", "token_connections"),
    "tools": ("cayu.connectors.slack.toolkit", "tools"),
}

PUBLIC_NAMES = sorted(EXPORTS)
