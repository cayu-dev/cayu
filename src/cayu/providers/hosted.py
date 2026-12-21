"""Typed provider-hosted execution authority."""

from __future__ import annotations

import re
from typing import Literal, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

_DOMAIN_RE = re.compile(
    r"^(?=.{1,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*"
    r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$"
)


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
    """Registration-time authority for OpenAI's hosted Responses web search."""

    type: Literal["openai_web_search"] = "openai_web_search"
    search_context_size: Literal["low", "medium", "high"] = "medium"
    external_web_access: StrictBool = True
    allowed_domains: tuple[str, ...] = Field(default=(), max_length=100)
    blocked_domains: tuple[str, ...] = Field(default=(), max_length=100)
    return_token_budget: Literal["default", "unlimited"] = "default"
    include_sources: StrictBool = True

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
