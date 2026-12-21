"""Explicit public exports; implementations load on first access."""

EXPORTS: dict[str, tuple[str, str]] = {
    "API_URL": ("cayu.connectors.slack.client", "API_URL"),
    "DEFAULT_PAGE_SIZE": ("cayu.connectors.slack.toolkit", "DEFAULT_PAGE_SIZE"),
    "DEFAULT_SLOT": ("cayu.connectors.slack.toolkit", "DEFAULT_SLOT"),
    "MAX_MESSAGE_CHARACTERS": ("cayu.connectors.slack.toolkit", "MAX_MESSAGE_CHARACTERS"),
    "MAX_PAGE_SIZE": ("cayu.connectors.slack.toolkit", "MAX_PAGE_SIZE"),
    "MAX_SINGLE_MESSAGE_CHARACTERS": (
        "cayu.connectors.slack.posts",
        "MAX_SINGLE_MESSAGE_CHARACTERS",
    ),
    "PostOutcome": ("cayu.connectors.slack.posts", "PostOutcome"),
    "PostedOnce": ("cayu.connectors.slack.posts", "PostedOnce"),
    "PostedThread": ("cayu.connectors.slack.posts", "PostedThread"),
    "SlackClient": ("cayu.connectors.slack.client", "SlackClient"),
    "SlackDeadlineReached": ("cayu.connectors.slack.posts", "SlackDeadlineReached"),
    "SlackError": ("cayu.connectors.slack.toolkit", "SlackError"),
    "SlackLookupIncomplete": ("cayu.connectors.slack._reconciler", "SlackLookupIncomplete"),
    "SlackPost": ("cayu.connectors.slack.posts", "SlackPost"),
    "SlackPostUnknown": ("cayu.connectors.slack.posts", "SlackPostUnknown"),
    "approval_policy": ("cayu.connectors.slack.toolkit", "approval_policy"),
    "connections_from_environment": (
        "cayu.connectors.slack.credentials",
        "connections_from_environment",
    ),
    "find_post": ("cayu.connectors.slack.posts", "find_post"),
    "post_once": ("cayu.connectors.slack.posts", "post_once"),
    "post_thread_once": ("cayu.connectors.slack.posts", "post_thread_once"),
    "resolve_channel": ("cayu.connectors.slack.posts", "resolve_channel"),
    "review_fields": ("cayu.connectors.slack.toolkit", "review_fields"),
    "token_connections": ("cayu.connectors.slack.credentials", "token_connections"),
    "tools": ("cayu.connectors.slack.toolkit", "tools"),
}

PUBLIC_NAMES = sorted(EXPORTS)
