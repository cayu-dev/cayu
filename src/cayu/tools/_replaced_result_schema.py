"""Dependency-light schema constant for a tool result that a hook replaced."""

from __future__ import annotations

#: On a terminal whose result an ``after_tool_call`` hook replaced: the digest of the result it
#: replaced, which is the one an external call's effect record holds. Private evidence, since the
#: hook may have removed something; public reads drop it.
REPLACED_RESULT_DIGEST_FIELD = "hook_replaced_result_digest"
