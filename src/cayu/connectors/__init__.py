"""Ready tools for an application's connections, one toolkit per connector.

``cayu.connectors.slack`` and ``cayu.connectors.snowflake`` each publish ``tools(client=...,
slot=..., include_writes=False)``, the toolkit's read tools on one slot, and its write tools
too when asked; ``approval_policy(inner)``, a tool policy that asks
for approval on the toolkit's write tools and leaves every other decision to ``inner``; and
``review_fields()``, the arguments an approver sees, for ``ToolArgumentReview``. Every call goes
through a ``cayu.connections`` client: Cayu Cloud's broker by default, or ``LocalConnections``
for a laptop or a test. ``cayu.connectors.sap`` only reads: it publishes ``tools(client=...,
slot=...)`` alone, with nothing to approve. ``cayu.connectors.github`` is first a client for
code, ``GitHubClient``, which calls GitHub's REST and GraphQL APIs through a slot, and has the
same ``tools``, ``approval_policy`` and ``review_fields`` on top of it.
``cayu.connectors.email`` is a client, ``EmailClient``, and tools for the Agent's own email
address (``docs/agent-email.md``). See
``docs/connector-toolkits.md``.
"""
