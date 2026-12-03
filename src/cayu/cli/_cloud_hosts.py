"""`cayu cloud hosts`: the hosts to allow to use a Cayu Cloud from behind a proxy or a sandbox
allowlist.

It works before sign-in, so the allowlist can be set up first. It lists, for the Cloud the
command would act on (the usual `--context`, `CAYU_CLOUD_CONTEXT` and `CAYU_CLOUD_API_URL`
selection; production without one):

- the Cloud's own address, which every `cayu cloud` command calls;
- the sign-in host, which `cayu cloud login` signs in at and a login renews at: the
  ``workos_api_hostname`` that ``GET /v1/portal-config`` names, read the same way `login` reads
  it, without a login;
- the Agent domain, under which Cloud serves each Agent at a host of its own. Cloud names an
  Agent's address only in the sign-in it opens for a signed-in person on that Agent, so with
  `--application AGENT` the command opens one there and ends it at once, and lists the domain of
  that Agent's host. Without it the domain isn't listed, and the command says why.

A lookup that fails doesn't stop the others: the command lists what it learned, says what it
couldn't and why (a connection failure names the host it couldn't reach), and exits 1. When
every host listed sits under one parent domain, it says that one wildcard entry for that domain
covers them.
"""

from __future__ import annotations

import argparse
import ipaddress
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from cayu.cli._cloud_auth import CloudAuthError, WorkOSDeviceAuthClient
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._output import terminal_safe

#: What each listed host is for.
_PURPOSES = {
    "api": "Cayu Cloud's API and portal, for every `cayu cloud` command",
    "sign_in": "sign-in, for `cayu cloud login` and renewing a login",
    "agents": "each Agent's own address, for `cayu cloud agent call`",
}
#: Why the Agent domain isn't listed when no Agent was named to look it up.
AGENTS_NOT_ASKED = (
    "Cayu Cloud names an Agent's address only to a signed-in person. Once signed in, "
    "`cayu cloud hosts --application AGENT` looks up the Agent domain from that Agent's address."
)
#: Why no sign-in host is listed for a Cloud that doesn't sign in through WorkOS.
NO_SIGN_IN_HOST = (
    "This Cayu Cloud doesn't offer `cayu cloud login`, so there is no separate sign-in host."
)


def add_hosts_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `hosts` to `cayu cloud`."""

    hosts = commands.add_parser(
        "hosts",
        help="List the hosts to allow behind a proxy or a sandbox allowlist.",
        description=(
            "List the hosts to allow to use this Cayu Cloud from behind a proxy or a sandbox "
            "allowlist: its own address, the sign-in host it names at /v1/portal-config, and, "
            "with --application, the Agent domain. Works before `cayu cloud login`, except "
            "--application, which needs a person's sign-in. Exits 1 when a lookup failed, after "
            "listing what it learned."
        ),
    )
    hosts.add_argument(
        "--application",
        help=(
            f"{APPLICATION_HELP} Opens and at once ends a sign-in for you on that Agent to learn "
            "its address, and lists the Agent domain."
        ),
    )
    add_output_argument(hosts, render_hosts)


def hosts_command(
    *,
    api_url: str,
    timeout_seconds: float,
    agent_address: Callable[[], str] | None,
    lookup_failures: tuple[type[Exception], ...],
) -> dict[str, Any]:
    """List the hosts for the Cloud at ``api_url``. ``agent_address`` looks up the address of the
    Agent `--application` named (None when none was); it may raise ``lookup_failures``, which
    are reported rather than raised."""

    hosts: list[dict[str, Any]] = [
        {"host": _url_host(api_url), "for": "api", "purpose": _PURPOSES["api"]}
    ]
    not_listed: list[dict[str, str]] = []
    failed = False

    try:
        sign_in_host = WorkOSDeviceAuthClient(
            api_url=api_url, timeout_seconds=timeout_seconds
        ).sign_in_host()
    except (CloudAuthError, ValueError) as exc:
        failed = True
        not_listed.append(_failure("sign_in", exc))
    else:
        if sign_in_host is None:
            not_listed.append({"for": "sign_in", "reason": NO_SIGN_IN_HOST})
        else:
            hosts.append({"host": sign_in_host, "for": "sign_in", "purpose": _PURPOSES["sign_in"]})

    if agent_address is None:
        not_listed.append({"for": "agents", "reason": AGENTS_NOT_ASKED})
    else:
        try:
            agent_host = _url_host(agent_address())
        except lookup_failures as exc:
            failed = True
            not_listed.append(_failure("agents", exc))
        else:
            domain = agent_host.partition(".")[2]
            hosts.append(
                {
                    "host": f"*.{domain}" if "." in domain else agent_host,
                    "for": "agents",
                    "purpose": _PURPOSES["agents"],
                    "example": agent_host,
                }
            )

    result: dict[str, Any] = {
        "operation": "hosts",
        "result": {
            "api_url": api_url,
            "hosts": hosts,
            "not_listed": not_listed,
            "wildcard": _shared_wildcard([host["host"] for host in hosts]),
        },
    }
    if failed:
        result["_exit_status"] = 1
    return result


def _failure(kind: str, exc: Exception) -> dict[str, str]:
    category = getattr(exc, "category", None)
    failure = {"for": kind, "reason": str(exc)}
    if isinstance(category, str):
        failure["category"] = category
    return failure


def _url_host(url: str) -> str:
    """``url``'s host, with its port when it isn't the scheme's default."""

    return urlsplit(url).netloc.rpartition("@")[2]


def _shared_wildcard(hosts: list[str]) -> dict[str, Any] | None:
    """The one wildcard entry that covers every host in ``hosts`` (a ``*.DOMAIN`` entry
    counts as covered when DOMAIN is), when they share a parent domain of two labels or more;
    None for a single host, an IP address, a host with a port, or no shared parent.
    ``any_depth`` says some host is more than one label below it."""

    if len(hosts) < 2:
        return None
    parents: list[list[str]] = []
    for host in hosts:
        wildcard = host.startswith("*.")
        name = host[2:] if wildcard else host
        if ":" in name or _is_ip_address(name):
            return None
        labels = name.lower().split(".")
        parents.append(labels if wildcard else labels[1:])
    shared: list[str] = []
    for labels in zip(*(reversed(parent) for parent in parents), strict=False):
        if len(set(labels)) != 1:
            break
        shared.insert(0, labels[0])
    if len(shared) < 2:
        return None
    return {
        "entry": "*." + ".".join(shared),
        "any_depth": any(len(parent) > len(shared) for parent in parents),
    }


def _is_ip_address(name: str) -> bool:
    try:
        ipaddress.ip_address(name.strip("[]"))
    except ValueError:
        return False
    return True


def render_hosts(output: Mapping[str, Any]) -> str:
    """One host per line with what it is for, then the shared wildcard and what isn't listed."""

    result = output["result"]
    hosts = result["hosts"]
    width = max(len(host["host"]) for host in hosts)
    lines = [
        f"{terminal_safe(host['host']).ljust(width)}  {terminal_safe(host['purpose'])}"
        + ("" if "example" not in host else f" ({terminal_safe(host['example'])} is one)")
        for host in hosts
    ]
    wildcard = result["wildcard"]
    if wildcard is not None:
        lines.append("")
        lines.append(
            f"One wildcard entry, {terminal_safe(wildcard['entry'])}, covers every host above"
            + (
                " where the allowlist's wildcard matches subdomains at any depth."
                if wildcard["any_depth"]
                else "."
            )
        )
    for missing in result["not_listed"]:
        lines.append("")
        lines.append(
            f"Not listed: the {_NAMES[missing['for']]}. {terminal_safe(missing['reason'])}"
        )
    return "\n".join(lines)


_NAMES = {"sign_in": "sign-in host", "agents": "Agent domain"}
