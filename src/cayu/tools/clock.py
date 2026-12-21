"""A tool that tells the model the current time.

The time is read when the model asks. A date in the prompt would change every
request, which defeats prompt caching, and would go stale in a session that
pauses for days.
"""

from __future__ import annotations

from datetime import UTC, tzinfo
from typing import TYPE_CHECKING, Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from cayu._validation import require_clean_nonblank
from cayu.tools._terminal_bounds import MIN_TOOL_TERMINAL_PAYLOAD_BYTES
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.display import ToolDisplay

if TYPE_CHECKING:
    from cayu.applications import CayuApp

CURRENT_TIME_TOOL_NAME = "current_time"
_UNAVAILABLE_ZONE = (
    "timezone must name an available IANA time zone. A host without a timezone database, "
    "such as a minimal container, has only UTC until the tzdata package is installed."
)


class ManagedSettingValues(Protocol):
    """Reads a declared managed setting's value now, as ``CayuApp`` does."""

    def managed_setting_value(self, key: str) -> Any: ...


class CurrentTimeTool(Tool):
    """Answer the current time in UTC and in the Agent's own timezone.

    It reads the application's clock (``ToolContext.now()``), so an application
    built with ``CayuApp(clock=...)`` gets the same answer on every run.

    ``timezone`` is the IANA zone the Agent's people expect. The host's zone is
    never used. With ``settings`` and ``setting`` the zone is that managed
    setting's value, read on each call, and ``timezone`` is left out;
    ``current_time_tool(app)`` declares such a setting and builds the tool.
    """

    spec = ToolSpec(
        display=ToolDisplay(verb="Checked", noun="time"),
        name=CURRENT_TIME_TOOL_NAME,
        description=(
            "Tell the current date and time, in UTC and in this agent's timezone. Call it "
            "before reasoning about today, deadlines, schedules or how old something is, "
            "before giving another tool an absolute time (such as sleep_until's until), and "
            "again after a wait: an earlier answer goes stale."
        ),
        effect=ToolEffect.NONE,
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        # Two timestamps and a zone name; the smallest bound the runtime enforces.
        max_terminal_payload_bytes=MIN_TOOL_TERMINAL_PAYLOAD_BYTES,
    )

    def __init__(
        self,
        spec: ToolSpec | None = None,
        *,
        timezone: str | None = None,
        settings: ManagedSettingValues | None = None,
        setting: str | None = None,
    ) -> None:
        if (settings is None) != (setting is None):
            raise ValueError("settings and setting go together.")
        if settings is not None and timezone is not None:
            raise ValueError("Give a timezone or the setting that holds it, not both.")
        if settings is not None and not callable(getattr(settings, "managed_setting_value", None)):
            raise TypeError("settings must have managed_setting_value(key), as CayuApp does.")
        if timezone is not None and _zone(timezone) is None:
            raise ValueError(_UNAVAILABLE_ZONE)
        super().__init__(type(self).spec if spec is None else spec)
        self._timezone = "UTC" if timezone is None else timezone
        self._settings = settings
        self._setting = None if setting is None else require_clean_nonblank(setting, "setting")

    def _execution_profile_material(self) -> dict[str, object]:
        # A managed zone is data, not configuration: it changes without a new profile.
        if self._setting is not None:
            return {"setting": self._setting}
        return {"timezone": self._timezone}

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        del args
        now = ctx.now()
        name = self._timezone
        if self._settings is not None and self._setting is not None:
            name = self._settings.managed_setting_value(self._setting) or "UTC"
        utc = now.isoformat(timespec="seconds")
        zone = _zone(name)
        if zone is None:
            # UTC is still right, so a mistyped setting doesn't cost the model the time.
            return ToolResult(
                content=(
                    f"{now:%A}, {utc} (UTC). The configured timezone {name!r} is not an "
                    "available IANA time zone, so only UTC is given."
                ),
                structured={"utc": utc, "timezone": None, "local": None},
            )
        local_now = now.astimezone(zone)
        local = local_now.isoformat(timespec="seconds")
        content = f"{now:%A}, {utc} (UTC)"
        if name != "UTC":
            content = f"{local_now:%A}, {local} ({name})\n{content}"
        return ToolResult(
            content=content, structured={"utc": utc, "timezone": name, "local": local}
        )


def current_time_tool(app: CayuApp, *, timezone: str = "UTC") -> CurrentTimeTool:
    """Declare the ``app.timezone`` managed setting and return the tool that reads it.

    ``timezone`` is the setting's default. An application declares the setting
    once, so agents that share an application share the returned tool.
    """

    from cayu.managed_settings import timezone_setting

    if _zone(timezone) is None:
        raise ValueError(_UNAVAILABLE_ZONE)
    app.declare_settings([timezone_setting(default=timezone)])
    return CurrentTimeTool(settings=app, setting="app.timezone")


def _zone(name: object) -> tzinfo | None:
    if type(name) is not str:
        return None
    if name == "UTC":
        # Needs no timezone database, so the default works on every host.
        return UTC
    try:
        return ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError, OSError):
        return None


__all__ = ["CURRENT_TIME_TOOL_NAME", "CurrentTimeTool", "current_time_tool"]
