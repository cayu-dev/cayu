"""Typed provider-hosted execution authority."""

from __future__ import annotations

import re
from typing import Literal, TypeVar, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

_DOMAIN_RE = re.compile(
    r"^(?=.{1,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*"
    r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$"
)
_DOMAIN_PATH_RE = re.compile(r"[!-~]*")
_TYPE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


class HostedToolCapabilityError(ValueError):
    """A provider target cannot honor admitted provider-hosted authority."""


class HostedTool(BaseModel):
    """One tool a provider runs itself, registered as an agent's authority to use it.

    Each provider's tool is a frozen subclass with its own ``type`` and settings,
    both part of the agent's manifest and execution profile. A provider adapter
    accepts exactly the types it can send (``ModelProvider.preflight_hosted_tools``);
    every other adapter refuses the agent before a session is created.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    type: str

    @field_validator("type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        if _TYPE_RE.fullmatch(value) is None:
            raise ValueError("A hosted tool's type must be a lowercase name.")
        return value

    @property
    def billed_search_ceiling(self) -> int | None:
        """The most searches one model call can bill, or ``None`` when nothing bounds them.

        A cost budget holds this many before the call. Return a number only when the
        provider enforces it.
        """

        return None


_HostedToolT = TypeVar("_HostedToolT", bound=HostedTool)


def copy_hosted_tool(value: _HostedToolT) -> _HostedToolT:
    """Revalidate caller-owned hosted authority at a trust boundary."""

    if not isinstance(value, HostedTool) or type(value) is HostedTool:
        raise TypeError("Hosted tools must be instances of a provider's HostedTool type.")
    return type(value).model_validate(value.model_dump(mode="python"), by_name=True)


def copy_hosted_tools(value: object) -> tuple[HostedTool, ...]:
    """Copy an agent's hosted tools, of which a request can carry one."""

    if not isinstance(value, (list, tuple)):
        raise ValueError("hosted_tools must be a sequence of hosted tool instances.")
    copied = tuple(copy_hosted_tool(cast("HostedTool", item)) for item in value)
    if len(copied) > 1:
        raise ValueError("An agent or request can carry only one hosted tool.")
    return copied


class OpenAIWebSearch(HostedTool):
    """Registration-time authority for OpenAI's hosted Responses web search.

    ``max_uses`` is sent as the response's ``max_tool_calls``, which OpenAI applies to
    its built-in tools: past it, further calls are ignored. Without it the model decides.
    """

    type: Literal["openai_web_search"] = "openai_web_search"
    search_context_size: Literal["low", "medium", "high"] = "medium"
    external_web_access: StrictBool = True
    allowed_domains: tuple[str, ...] = Field(default=(), max_length=100)
    blocked_domains: tuple[str, ...] = Field(default=(), max_length=100)
    return_token_budget: Literal["default", "unlimited"] = "default"
    include_sources: StrictBool = True
    # Left out when unset, so an agent without a cap keeps its manifest and profile.
    max_uses: StrictInt | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)

    @property
    def billed_search_ceiling(self) -> int | None:
        return self.max_uses

    @field_validator("allowed_domains", "blocked_domains", mode="before")
    @classmethod
    def validate_domains(cls, value: object, info) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{info.field_name} must be a sequence of domain names.")
        domains = tuple(value)
        normalized: list[str] = []
        for domain in domains:
            if type(domain) is not str:
                raise ValueError(f"{info.field_name} entries must be strings.")
            candidate = domain.strip().lower().removesuffix(".")
            if not _DOMAIN_RE.fullmatch(candidate):
                raise ValueError(
                    f"{info.field_name} entries must be bare ASCII domain names without a scheme."
                )
            if candidate in normalized:
                raise ValueError(f"{info.field_name} must not contain duplicate domains.")
            normalized.append(candidate)
        return tuple(normalized)

    @model_validator(mode="after")
    def validate_filters(self) -> OpenAIWebSearch:
        overlap = set(self.allowed_domains).intersection(self.blocked_domains)
        if overlap:
            raise ValueError(
                "OpenAI web search domains cannot be both allowed and blocked: "
                + ", ".join(sorted(overlap))
            )
        return self


class AnthropicWebSearchLocation(BaseModel):
    """Where Anthropic should search from; at least one field is set."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    city: str | None = None
    region: str | None = None
    country: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    timezone: str | None = None

    @field_validator("city", "region", "timezone")
    @classmethod
    def validate_text(cls, value: str | None, info) -> str | None:
        if value is not None and (not value or value != value.strip()):
            raise ValueError(f"{info.field_name} must be nonblank text without outer spaces.")
        return value

    @model_validator(mode="after")
    def validate_presence(self) -> AnthropicWebSearchLocation:
        if not any((self.city, self.region, self.country, self.timezone)):
            raise ValueError("A search location needs a city, region, country or timezone.")
        return self


class AnthropicWebSearch(HostedTool):
    """Registration-time authority for the web search Anthropic runs itself.

    ``max_uses`` caps the searches of one turn, failed ones included; without it the
    model decides. Domains are bare names with an optional path, and cover their
    subdomains. Anthropic takes an allowed or a blocked list, not both.
    """

    type: Literal["anthropic_web_search"] = "anthropic_web_search"
    max_uses: StrictInt | None = Field(default=None, ge=1)
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()
    user_location: AnthropicWebSearchLocation | None = None

    @property
    def billed_search_ceiling(self) -> int | None:
        return self.max_uses

    @field_validator("allowed_domains", "blocked_domains", mode="before")
    @classmethod
    def validate_domains(cls, value: object, info) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{info.field_name} must be a sequence of domain names.")
        normalized: list[str] = []
        for entry in value:
            if type(entry) is not str:
                raise ValueError(f"{info.field_name} entries must be strings.")
            host, slash, path = entry.strip().partition("/")
            host = host.lower()
            if _DOMAIN_RE.fullmatch(host) is None or _DOMAIN_PATH_RE.fullmatch(path) is None:
                raise ValueError(
                    f"{info.field_name} entries must be bare ASCII domain names, with an "
                    "optional path and without a scheme."
                )
            candidate = f"{host}{slash}{path}"
            if candidate in normalized:
                raise ValueError(f"{info.field_name} must not contain duplicate domains.")
            normalized.append(candidate)
        return tuple(normalized)

    @model_validator(mode="after")
    def validate_filters(self) -> AnthropicWebSearch:
        if self.allowed_domains and self.blocked_domains:
            raise ValueError(
                "Anthropic web search takes allowed_domains or blocked_domains, not both."
            )
        return self
