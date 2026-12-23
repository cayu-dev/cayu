"""Who the CLI says makes a decision it sends Cayu Cloud."""

from __future__ import annotations

import argparse
import io

import pytest

from cayu.cli._cloud_actor import ACTOR_HEADER, acting_agent, actor_headers


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize(
    ("given", "environ", "said"),
    [
        (None, {"CLAUDE_CODE_SESSION_ID": "s-1"}, "agent:claude-code:s-1"),
        (None, {"CODEX_THREAD_ID": "t-1"}, "agent:codex:t-1"),
        (None, {"ANTIGRAVITY_CONVERSATION_ID": "c-1"}, "agent:antigravity:c-1"),
        # A session id a header can't hold is left out, and the agent still named.
        (None, {"CODEX_THREAD_ID": "two words"}, "agent:codex"),
        # What the caller says goes before what the CLI finds.
        (None, {"CAYU_ACTING_AGENT": "helper", "CODEX_THREAD_ID": "t-1"}, "agent:helper"),
        ("helper:9", {"CAYU_ACTING_AGENT": "other"}, "agent:helper:9"),
        (None, {}, "person"),
    ],
)
def test_an_agent_is_named_before_the_person_at_the_terminal(
    given: str | None, environ: dict[str, str], said: str
) -> None:
    assert actor_headers(given, environ=environ, stream=_Terminal()) == {ACTOR_HEADER: said}


def test_nobody_is_named_off_a_terminal() -> None:
    assert actor_headers(None, environ={}, stream=io.StringIO()) == {}


def test_an_agent_run_by_another_is_named_only_when_it_says_so() -> None:
    both = {"CLAUDE_CODE_SESSION_ID": "one", "CODEX_THREAD_ID": "two"}
    assert actor_headers(None, environ=both, stream=_Terminal()) == {}
    named = {**both, "CAYU_ACTING_AGENT": "codex:two"}
    assert actor_headers(None, environ=named, stream=_Terminal()) == {
        ACTOR_HEADER: "agent:codex:two"
    }


@pytest.mark.parametrize("value", ["", "Two Words", "helper:", "helper:a b", ":s"])
def test_a_name_that_cant_be_sent_is_refused(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        acting_agent(value)
    if value:
        with pytest.raises(ValueError, match="CAYU_ACTING_AGENT"):
            actor_headers(None, environ={"CAYU_ACTING_AGENT": value}, stream=_Terminal())
