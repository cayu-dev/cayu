"""Slack from code and as tools, through an application's ``slack`` connection slot.

``SlackClient(client=None, slot="slack")`` lets an Agent's own code call Slack's Web API:
``post_message`` (with ``mrkdwn``, ``unfurl_links``, ``blocks`` and ``metadata`` passed through),
``delete_message`` and ``call(method, query=..., body=...)`` for any other method, each raising ``SlackError`` when
Slack or the slot refuses. ``post_once`` and ``post_thread_once`` post a message, or one with its
thread, once for a key and bring it up to date, and ``find_post`` looks one up. On Cayu Cloud the broker attaches the bot token; off it,
``connections_from_environment()`` reads ``SLACK_BOT_TOKEN`` (``token_connections``), and
``cayu.connectors.slack.testing.FakeSlack`` answers a test's calls from data.
``tools(client=None, slot="slack")`` answers ``slack_list_channels``, ``slack_read_channel``,
``slack_read_thread`` and ``slack_lookup_user``; with ``include_writes=True`` also
``slack_post_message``, ``slack_update_message`` and ``slack_delete_message``.
``approval_policy(inner)`` asks for approval before a post, an edit or a delete;
``review_fields()`` shows the approver the channel and the text. See
``docs/connector-toolkits.md``.
"""

from typing import Any as _Any

from cayu._api import resolve_export as _resolve_export
from cayu._api import wildcard_names as _wildcard_names
from cayu.connectors.slack._exports import EXPORTS as _EXPORTS
from cayu.connectors.slack._exports import PUBLIC_NAMES as _PUBLIC_NAMES

__all__ = _wildcard_names(_PUBLIC_NAMES, _EXPORTS)


def __getattr__(name: str) -> _Any:
    return _resolve_export(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
