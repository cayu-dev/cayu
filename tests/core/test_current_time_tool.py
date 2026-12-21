"""The clock tool reads the application's clock and the Agent's timezone."""

from __future__ import annotations

import asyncio
import sys
import zoneinfo
from datetime import UTC, datetime, timedelta

import pytest

from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    ResumeRequest,
    RunRequest,
    Tool,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.evals import ScriptedModelProvider
from cayu.events import EventType
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.tools import CurrentTimeTool, ToolContext, current_time_tool

# Friday evening in New York is already Saturday in UTC.
NOW = datetime(2027, 1, 16, 1, 30, tzinfo=UTC)


class _ReadsNow(Tool):
    spec = ToolSpec(name="reads_now", effect=ToolEffect.NONE, max_terminal_payload_bytes=64 * 1024)

    async def run(self, ctx, args):
        return ToolResult(content=ctx.now().isoformat())


def _run(app: CayuApp, tool: Tool) -> dict:
    """Run one scripted call through the runtime and return its published result."""

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(id="call", name=tool.name, arguments={}),
                ModelStreamEvent.completed(),
            ],
            [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()],
        ]
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="agent", model="scripted-model"), tools=[tool])

    async def scenario() -> list:
        request = RunRequest(agent_name="agent", messages=[Message.text("user", "go")])
        return [event async for event in app.run(request)]

    events = asyncio.run(scenario())
    (completed,) = [event for event in events if event.type is EventType.TOOL_CALL_COMPLETED]
    return completed.payload["result"]


def test_answers_from_the_applications_clock_in_both_zones() -> None:
    app = CayuApp(clock=lambda: NOW, enable_logging=False)
    result = _run(app, current_time_tool(app, timezone="America/New_York"))
    assert result["structured"] == {
        "utc": "2027-01-16T01:30:00+00:00",
        "timezone": "America/New_York",
        "local": "2027-01-15T20:30:00-05:00",
    }
    assert "Friday" in result["content"] and "Saturday" in result["content"]


def test_an_application_tool_reads_the_same_clock() -> None:
    app = CayuApp(clock=lambda: NOW, enable_logging=False)
    assert _run(app, _ReadsNow())["content"] == NOW.isoformat()


def test_outside_the_runtime_now_is_the_wall_clock() -> None:
    before = datetime.now(UTC)
    now = ToolContext(session_id="direct").now()
    assert before <= now <= datetime.now(UTC)
    assert now.utcoffset() == timedelta(0)


class _Settings:
    def __init__(self, value) -> None:
        self.value = value

    def managed_setting_value(self, key: str):
        assert key == "app.timezone"
        return self.value


def _direct(tool: CurrentTimeTool) -> ToolResult:
    ctx = ToolContext(session_id="direct")
    ctx._bind_runtime_clock(lambda: NOW)
    return asyncio.run(tool.run(ctx, {}))


def test_a_changed_setting_applies_to_the_next_call() -> None:
    settings = _Settings("Asia/Tokyo")
    tool = CurrentTimeTool(settings=settings, setting="app.timezone")
    assert _direct(tool).structured["local"] == "2027-01-16T10:30:00+09:00"
    settings.value = "Europe/Paris"
    assert _direct(tool).structured["local"] == "2027-01-16T02:30:00+01:00"


@pytest.mark.parametrize("value", ["Mars/Olympus", "../etc/passwd", ""])
def test_an_unusable_setting_still_gives_utc(value) -> None:
    result = _direct(CurrentTimeTool(settings=_Settings(value), setting="app.timezone"))
    assert not result.is_error
    assert result.structured["utc"] == "2027-01-16T01:30:00+00:00"
    assert ("not an available" in result.content) is bool(value)


def test_defaults_to_utc_and_refuses_a_bad_declaration() -> None:
    assert _direct(CurrentTimeTool()).structured["timezone"] == "UTC"
    with pytest.raises(ValueError, match="IANA"):
        CurrentTimeTool(timezone="Mars/Olympus")
    with pytest.raises(ValueError, match="not both"):
        CurrentTimeTool(timezone="UTC", settings=_Settings("UTC"), setting="app.timezone")
    with pytest.raises(ValueError, match="go together"):
        CurrentTimeTool(settings=_Settings("UTC"))


def test_the_setting_is_declared_with_the_agents_zone() -> None:
    app = CayuApp(enable_logging=False)
    current_time_tool(app, timezone="America/New_York")
    (setting,) = [item for item in app.managed_settings() if item.key == "app.timezone"]
    assert (setting.default, setting.applies) == ("America/New_York", "live")
    assert app.managed_setting_value("app.timezone") == "America/New_York"


def test_the_zone_value_does_not_change_the_execution_profile() -> None:
    tool = CurrentTimeTool(settings=_Settings("UTC"), setting="app.timezone")
    assert tool._execution_profile_material() == {"setting": "app.timezone"}
    assert CurrentTimeTool(timezone="Asia/Tokyo")._execution_profile_material() == {
        "timezone": "Asia/Tokyo"
    }


def test_a_session_resumes_after_a_restart_and_a_changed_zone() -> None:
    store = InMemorySessionStore()

    def application(timezone: str) -> CayuApp:
        """A fresh application over the same store, as after a restart."""

        app = CayuApp(session_store=store, clock=lambda: NOW, enable_logging=False)
        answer = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        app.register_provider(ScriptedModelProvider([answer]), default=True)
        app.register_agent(
            AgentSpec(name="agent", model="scripted-model"),
            tools=[current_time_tool(app, timezone=timezone)],
        )
        return app

    async def scenario() -> list:
        first = application("UTC")
        request = RunRequest(
            agent_name="agent", session_id="restarted", messages=[Message.text("user", "go")]
        )
        assert [event async for event in first.run(request)][-1].type is (
            EventType.SESSION_COMPLETED
        )
        resumed = application("Asia/Tokyo").resume(
            ResumeRequest(session_id="restarted", messages=[Message.text("user", "again")])
        )
        return [event async for event in resumed]

    assert asyncio.run(scenario())[-1].type is EventType.SESSION_COMPLETED


@pytest.fixture
def no_timezone_database(monkeypatch):
    """A host with neither system zone files nor the ``tzdata`` package."""

    monkeypatch.setitem(sys.modules, "tzdata", None)
    zoneinfo.reset_tzpath(to=())
    zoneinfo.ZoneInfo.clear_cache()
    yield
    zoneinfo.reset_tzpath()
    zoneinfo.ZoneInfo.clear_cache()


def test_utc_needs_no_timezone_database(no_timezone_database) -> None:
    with pytest.raises(zoneinfo.ZoneInfoNotFoundError):
        zoneinfo.ZoneInfo("UTC")
    app = CayuApp(clock=lambda: NOW, enable_logging=False)
    assert _direct(current_time_tool(app)).structured == {
        "utc": "2027-01-16T01:30:00+00:00",
        "timezone": "UTC",
        "local": "2027-01-16T01:30:00+00:00",
    }


def test_another_zone_without_a_database_says_what_is_missing(no_timezone_database) -> None:
    with pytest.raises(ValueError, match="tzdata"):
        CurrentTimeTool(timezone="Asia/Tokyo")
    # Set later, in the managed setting: the model still gets UTC.
    result = _direct(CurrentTimeTool(settings=_Settings("Asia/Tokyo"), setting="app.timezone"))
    assert not result.is_error
    assert result.structured["utc"] == "2027-01-16T01:30:00+00:00"
