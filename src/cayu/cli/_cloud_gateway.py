"""`cayu cloud gateway`: the Organization's Gateway keys, model policy, limits and usage.

The Gateway is Cayu Cloud's model gateway; Agents and people call models through it with
Gateway keys. These commands use the install's Gateway management API, which a Cayu Cloud
serves when its operator turns it on (with WorkOS or OIDC sign-in):

- `keys` creates, lists, shows, audits, rotates, narrows and revokes keys
  (`/v1/gateway/keys`). A key's token is shown once, when it is created or rotated: printed in
  the result, or written to `--key-file`, a new file only its owner can read.
- `delegations` shows, grants and revokes the allowance an admin gives a member for personal
  keys (`/v1/gateway/delegations/{member_id}`, `_cloud_gateway_delegations`).
- `providers` lists, adds, removes and turns on or off Cayu and the Organization's own model
  accounts (`/v1/gateway/providers`, `_cloud_gateway_providers`).
- `models` reads the catalog (`/v1/gateway/catalog`), the models an Organization, Agent or key
  may use, and the Runtime's model status for an Agent; `models list|use|reset` reads and
  chooses the models an Agent names in its code (`_cloud_gateway_agent_models`); `models set`
  changes the Organization's or an Agent's model policy (`/v1/gateway/policies/{read,edit}`). An
  Organization's policy may follow the catalog (`follows_catalog`) instead of listing models:
  it then admits whatever the catalog serves, so `models show` reads the catalog to say what
  that is. An Agent's policy may follow it too: it then names no models of its own and the
  Agent may use whatever its Organization's policies allow, as they change. An Agent's new
  policy follows them unless `models set` gives it its own list; a key's new one copies the
  models allowed above it, since a key's can't follow. The Organization's policy follows
  only once the Cloud's operator turns that on; a Cayu Cloud too old for following refuses
  the edit.
- `limits` reads and sets spending caps at Organization, Agent and key scope, and alert
  budgets (`/v1/gateway/alerts/configurations`).
- `usage` reads an Agent's settled requests and spend (`/v1/gateway/agents/{id}/usage`),
  one request (`/v1/gateway/requests/{id}`), and the Organization's month
  (`_cloud_gateway_month`).
  `usage agent-month` reads Cloud's sum of one UTC month of an Agent's requests per day and
  per model (`/v1/gateway/agents/{id}/usage/summary`).

Organization admins manage everything. Personal keys (a developer's own, within an admin's
allowance) exist only where the install's operator turns them on (`/v1/me`'s
`gateway_personal_keys_available`). `/v1/me`'s `gateway_public_base_url` says where a key calls
models from outside the install (`public_gateway`). Every change takes a fresh read first, so it
starts from the current revision.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_api_keys import ApiKeyFileError
from cayu.cli._cloud_auth import CloudAuthError
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._cloud_compass_probes import _positive_whole_number
from cayu.cli._cloud_gateway_agent_models import AGENT_MODEL_ACTIONS, add_agent_models_parsers
from cayu.cli._cloud_gateway_amounts import (
    capped_amount,
    lifetime_cap,
    nano_to_dollars,
    nano_to_usd,
)
from cayu.cli._cloud_gateway_delegations import (
    ACTIVE_KEYS,
    KEY_SCOPES,
    LIMITS_FLAG,
    MAXIMUM,
    MAXIMUM_USD,
    PERSONAL_FLAG,
    CloudIdentity,
    DelegationError,
    add_delegations_parser,
    bare_forbidden,
    cloud_refused,
    delegations_command,
    without_null_limits,
)
from cayu.cli._cloud_gateway_month import add_month_parser, month_argument, month_usage
from cayu.cli._cloud_gateway_providers import WRITES as PROVIDER_WRITES
from cayu.cli._cloud_gateway_providers import add_providers_parser, providers_command
from cayu.cli._cloud_gateway_timezone import (
    TimezoneRefused,
    add_timezone_parser,
    summary,
    transition,
)
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_settings import _table
from cayu.cli._output import terminal_safe

_KEYS = "/v1/gateway/keys"
_CATALOG = "/v1/gateway/catalog"
_ALLOWANCE = "/v1/gateway/delegations/mine"
_POLICY_READ = "/v1/gateway/policies/read"
_POLICY_EDIT = "/v1/gateway/policies/edit"
_POLICY_SCHEDULE = "/v1/gateway/policies/schedule"
_ALERTS_READ = "/v1/gateway/alerts/configurations/read"
_ALERTS_EDIT = "/v1/gateway/alerts/configurations"
_REQUESTS = "/v1/gateway/requests"
_AGENTS = "/v1/gateway/agents"

#: The periods an admin caps or budgets; a key's `lifetime` cap is set once (`limits set
#: --lifetime-cap`) and never changed or removed by an edit.
PERIODS = ("daily", "weekly", "monthly")
# A provider as `fallback` and `pin` name it; Cloud judges which ones it serves.
_PROVIDER = re.compile(r"[a-z0-9][a-z0-9-]*")
# How the Gateway starts a reason of its own in a refusal's message.
_REFUSED = "Refused: "
_LIFETIME = "lifetime"
# A key's lifetime cap, set as Cloud issues the key (and named in its answer, by some releases).
_LIFETIME_LIMIT = "lifetime_limit_nano_usd"
# The caller's active personal keys, as Cloud counts them beside their allowance.
_ACTIVE_COUNT = "active_keys"
_DEFAULT_THRESHOLDS_BASIS_POINTS = (5000, 8000, 10000)
# Any whole number of days or hours; a key's expiry past the latest time Python's datetime
# holds is refused here, and Cloud judges the rest.
_DURATION = re.compile(r"([1-9][0-9]*)([dh])")
_PERIOD_AMOUNT = re.compile(r"([a-z]+)=(.+)")

# The `/v1/me` answer's flag for each part of Gateway management.
_KEYS_FLAG = "gateway_keys_available"
_POLICY_FLAG = "gateway_policy_available"
_USAGE_FLAG = "gateway_usage_available"
_CATALOG_FLAG = "gateway_catalog_available"
# Where a Gateway key calls models from outside the install: absent from an older Cloud's
# answer, null where the install has no public address, else an HTTPS origin.
_PUBLIC_URL = "gateway_public_base_url"
# An HTTPS origin: a lowercase host of dot-separated labels, without port, path or credentials.
_PUBLIC_ORIGIN = re.compile(
    r"https://[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*"
)
# The longest host Cloud takes, as DNS allows.
_MAX_PUBLIC_HOST = 253
_PARTS = {
    _KEYS_FLAG: "keys",
    _POLICY_FLAG: "model policy and limits",
    _USAGE_FLAG: "usage",
    _CATALOG_FLAG: "model catalog",
    PERSONAL_FLAG: "personal keys or their delegations",
}

MANAGEMENT_OFF = (
    "This Cayu Cloud doesn't serve Gateway management. Its operator turns it on where the "
    "Gateway runs and people sign in through WorkOS or OIDC (the chart's "
    "gateway.management.enabled)."
)
MANAGEMENT_UNKNOWN = (
    "This Cayu Cloud has no Gateway management API; it may be older than Gateway management."
)
MANAGEMENT_UNCHECKED = (
    "Cayu Cloud doesn't serve this Gateway route, and whether it serves Gateway management "
    "couldn't be checked (reading `/v1/me` failed). Run the command again."
)
ADMIN_REQUIRED = (
    "Only an Organization admin manages the Gateway's keys, models, limits and usage. An "
    "Organization API key can't manage the Gateway; sign in with `cayu cloud login`."
)
PERSONAL_KEYS_UNAVAILABLE = (
    "Personal Gateway keys aren't available on this install yet. An Organization admin can "
    "create a key for an Agent or a service key instead (`cayu cloud gateway keys create`)."
)
# A key addressed by id is refused alike when it doesn't exist and when it isn't yours.
KEY_NOT_ALLOWED = (
    "Key {key_id} wasn't found, or you aren't allowed to manage it: an Organization admin "
    "manages the Organization's keys, and anyone else only their own personal keys. Check the "
    "id with `cayu cloud gateway keys list`."
)
# The Gateway names the check that refused a `forbidden` in its `request_id`.
_FORBIDDEN = {
    "key-delegation": (
        "Your allowance doesn't cover this personal key: its models, Agent, scopes and expiry "
        "must fit what an admin allowed you (`cayu cloud gateway keys allowance`)."
    ),
    "platform-key": (
        "Cayu Cloud keeps this key for an Agent, an evaluation or Console: it can be revoked, "
        "but not made, rotated or restricted here."
    ),
}
# An install from before the Agent's month summary has no route for it.
AGENT_MONTH_UNAVAILABLE = (
    "This Cayu Cloud doesn't have an Agent's monthly usage summary yet. `cayu cloud gateway "
    "usage agent --application APP --since YYYY-MM-01T00:00:00Z` lists the Agent's requests "
    "instead."
)
NO_MODELS_NEXT = "Choose them with `cayu cloud gateway models set --model MODEL`."
# What to do next after a Gateway refusal whose own message stays as it is.
_NEXT_STEPS = {
    "model_not_allowed": "See the models allowed with `cayu cloud gateway models show`.",
    "personal_key_limit": (
        "Nothing was created; `cayu cloud gateway keys allowance` shows your allowance's limits "
        "and the personal keys you hold active."
    ),
    "lifetime_limit_required": (
        "Give the key --lifetime-cap USD, which Cloud sets as it issues the key; nothing was "
        "created."
    ),
    "cayu_models_not_in_plan": (
        "Nothing was changed; add one with `cayu cloud gateway providers add KIND` and pin "
        "the Agent to it."
    ),
}


def public_gateway(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Where a Gateway key calls models from outside the install, and whether personal keys
    and their limits are offered, as Cloud's `/v1/me` ``identity`` says (never guessed)."""

    origin = identity.get(_PUBLIC_URL)
    if _PUBLIC_URL not in identity:
        state = "unavailable"
    elif origin is None:
        state = "disabled"
    elif (
        isinstance(origin, str)
        and _PUBLIC_ORIGIN.fullmatch(origin) is not None
        and len(origin.removeprefix("https://")) <= _MAX_PUBLIC_HOST
    ):
        state = "configured"
    else:
        state = "invalid"
    offered = identity.get(PERSONAL_FLAG)
    if identity.get("authentication") == "api_key":
        personal = "needs_sign_in"
    elif type(offered) is bool:
        personal = "available" if offered else "unavailable"
    else:
        personal = "unknown"
    configured = state == "configured"
    # Whether Cloud enforces personal-key limits (an admin maximum per key and active-key
    # limit, a lifetime cap on every personal key); an older Cloud doesn't say, and doesn't.
    limits = identity.get(LIMITS_FLAG) is True
    return {
        "public_base_url_state": state,
        # Claude Code appends /v1/messages to its base; Codex and OpenAI clients append
        # /responses or /chat/completions to theirs.
        "public_base_url": origin if configured else None,
        "openai_base_url": f"{origin}/v1" if configured else None,
        "personal_keys": personal,
        "personal_key_limits": limits,
    }


def _error(category: str, message: str) -> Exception:
    """A `gateway` command's own refusal, reported like every `cayu cloud` command's."""

    from cayu.cli.cloud import CloudCommandError

    return CloudCommandError(category, message)


def add_gateway_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    gateway = commands.add_parser(
        "gateway",
        help="Manage the Gateway's keys, model policy, limits and usage.",
        description=(
            "Manage the Organization's Gateway: the keys Agents and people call models with, "
            "the models they may use, spending limits and alert budgets, and usage. Needs a "
            "signed-in Organization admin (`cayu cloud login`); a developer manages only their "
            "own personal keys."
        ),
    )
    areas = gateway.add_subparsers(dest="gateway_command", required=True)
    _add_keys_parser(areas)
    add_delegations_parser(areas)
    _add_models_parser(areas)
    add_providers_parser(areas)
    _add_limits_parser(areas)
    add_timezone_parser(areas)
    _add_usage_parser(areas)


def _add_keys_parser(areas: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    keys = areas.add_parser(
        "keys",
        help="Create, list, rotate, restrict or revoke Gateway keys.",
        description="Manage Gateway keys. A key's token is shown once, at create or rotate.",
    )
    actions = keys.add_subparsers(dest="gateway_keys_command", required=True)
    create = actions.add_parser(
        "create",
        help="Create a key; its token is shown once.",
        description=(
            "Create a Gateway key: a service key for the Organization or one Agent "
            "(--application), or with --personal your own key where the install offers personal "
            "keys. Its token is printed once in the result, or written to --key-file."
        ),
    )
    create.add_argument("--name", required=True, help="What holds the key, such as ci-evals.")
    _add_models_argument(create, required=True, help="A model the key may call; repeat for more.")
    create.add_argument(
        "--expires",
        type=expiry,
        required=True,
        help="When the key stops working: a duration such as 30d or 12h, or a time with its "
        "offset, such as 2027-01-31T00:00:00Z.",
    )
    create.add_argument("--application", help=f"Bind the key to this Agent. {APPLICATION_HELP}")
    create.add_argument(
        "--personal",
        action="store_true",
        help="Make it your own personal key, within your allowance, where the install offers "
        "personal keys (`cayu cloud whoami` says). Without it, a service key (admins).",
    )
    _add_scope_argument(create)
    create.add_argument(
        "--lifetime-cap",
        type=lifetime_cap,
        metavar="USD",
        help="A spending cap for the key's whole life, in USD, which Cloud sets as it issues "
        "the key, so the key never works without it. Required for --personal, at most your "
        "allowance's maximum per key. Cloud refuses a cap it can't enforce; a key issued with "
        "another cap or a later expiry is revoked and its token withheld.",
    )
    create.add_argument(
        "--cap",
        action="append",
        type=period_amount,
        default=[],
        metavar="PERIOD=USD",
        help="A periodic spending cap on a service key, such as monthly=25; repeat per period. "
        "Needs --key-file. Cloud sets these once the key exists: the token is withheld until "
        "they are set, and the key revoked if they aren't. Not for --personal keys (use "
        "--lifetime-cap).",
    )
    _add_key_file_argument(create)

    listed = actions.add_parser(
        "list",
        help="List keys, never their tokens.",
        description="List the Organization's keys (admins), one Agent's, or your own (--mine).",
    )
    whose = listed.add_mutually_exclusive_group()
    whose.add_argument("--application", help=f"Only this Agent's keys. {APPLICATION_HELP}")
    whose.add_argument(
        "--mine",
        action="store_true",
        help="Only your own personal keys, where the install offers personal keys.",
    )
    _add_page_arguments(listed)
    _add_json_argument(listed)
    listed.set_defaults(_cloud_render=render_keys)

    show = actions.add_parser("show", help="Show one key.", description="Show one key's metadata.")
    show.add_argument("key_id", help="The key's id, from `gateway keys list`.")
    audit = actions.add_parser(
        "audit",
        help="List a key's changes.",
        description="List who created, restricted, rotated or revoked the key, and when.",
    )
    audit.add_argument("key_id", help="The key's id.")
    _add_page_arguments(audit)

    rotate = actions.add_parser(
        "rotate",
        help="Replace a key's token; the old one stops working.",
        description=(
            "Rotate a key: Cloud issues a new key with the same models, scopes, expiry and "
            "limits, and the old token stops working. The new token is shown once."
        ),
    )
    rotate.add_argument("key_id", help="The key's id.")
    _add_key_file_argument(rotate)

    restrict = actions.add_parser(
        "restrict",
        help="Narrow a key's models, scopes or expiry.",
        description=(
            "Narrow a key: fewer models, fewer scopes or an earlier expiry. Cloud refuses "
            "widening a key; create a new one instead. What isn't given is kept."
        ),
    )
    restrict.add_argument("key_id", help="The key's id.")
    _add_models_argument(restrict, required=False, help="A model the key keeps; repeat for more.")
    restrict.add_argument("--expires", type=expiry, help="An earlier expiry, as for create.")
    restrict.add_argument(
        "--scope", action="append", choices=KEY_SCOPES, help="A scope the key keeps."
    )

    revoke = actions.add_parser(
        "revoke",
        help="Stop a key working, at once.",
        description="Revoke a key; requests it already started run to settlement.",
    )
    revoke.add_argument("key_id", help="The key's id.")

    actions.add_parser(
        "allowance",
        help="Show what personal keys you may create.",
        description=(
            "Show your allowance for personal keys: the models, Agents, scopes and latest "
            "expiry an admin allowed you, or null when you have none. Refused where the "
            "install offers no personal keys."
        ),
    )


def _add_models_parser(areas: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    models = areas.add_parser(
        "models",
        help="Read the catalog, choose an Agent's model and set the models it may use.",
        description=(
            "Read the Gateway's model catalog, the models the Organization, an Agent or a key "
            "may use, and the Runtime's model status; choose the model an Agent's new sessions "
            "use; set the Organization's or an Agent's models and default model."
        ),
    )
    actions = models.add_subparsers(dest="gateway_models_command", required=True)
    add_agent_models_parsers(actions)
    actions.add_parser(
        "catalog",
        help="List the models the Gateway serves, with prices.",
        description="List the install's Gateway model catalog, with each model's prices.",
    )
    providers = actions.add_parser(
        "providers",
        help="Show the configured provider order for each model.",
        description=(
            "Show which providers can serve each model and in what order. "
            "Use --application to see an Agent's pins and --api to check a specific API."
        ),
    )
    _add_target_arguments(providers, key=False)
    providers.add_argument(
        "--api",
        choices=["chat_completions", "openai_responses", "anthropic_messages"],
        help="Only providers serving this API. Defaults to Chat for an Agent.",
    )
    _add_json_argument(providers)
    providers.set_defaults(_cloud_render=render_providers)
    fallback = actions.add_parser(
        "fallback",
        help="Allow or block paid Cayu backup for an own provider.",
        description=(
            "Allow or block paid Cayu backup for this Organization's provider. "
            "Run cayu cloud gateway models providers to check the resulting order."
        ),
    )
    fallback.add_argument(
        "provider", type=own_provider_id, help="An own provider, such as openai or bedrock-role."
    )
    fallback.add_argument("setting", choices=["on", "off"])
    _add_json_argument(fallback)
    pin = actions.add_parser(
        "pin",
        help="Pin one Agent model to one provider or restore automatic selection.",
        description=(
            "Restrict an Agent's model to one provider with no backup. "
            "Use --provider auto to restore the Organization's selection rules."
        ),
    )
    pin.add_argument("--application", required=True)
    pin.add_argument("--model", required=True)
    pin.add_argument(
        "--provider",
        type=provider_id,
        required=True,
        help="cayu, auto, or an own provider such as openai or bedrock-role.",
    )
    _add_json_argument(pin)
    show = actions.add_parser(
        "show",
        help="Show the models the Organization, an Agent or a key may use.",
        description=(
            "Show the model policy at Organization scope, or for an Agent or key beside the "
            "Organization's: the models each allows or whether it follows the catalog, the "
            "models that admits now, the default and whether it is locked."
        ),
    )
    _add_target_arguments(show, key=True)
    _add_json_argument(show)
    show.set_defaults(_cloud_render=render_models)

    change = actions.add_parser(
        "set",
        help="Set the Organization's or an Agent's models and default model.",
        description=(
            "Change the Organization's model policy, or an Agent's with --application. "
            "--model replaces the models it allows with a fixed list; --follow-catalog lets "
            "the Organization's follow the catalog instead, or an Agent's follow the "
            "Organization's models; --default and --lock choose its default. What isn't given "
            "is kept. An Agent's models must be among the Organization's."
        ),
    )
    _add_target_arguments(change, key=False)
    _add_models_argument(
        change, required=False, help="A model it allows; repeat. Replaces the list."
    )
    change.add_argument(
        "--follow-catalog",
        action="store_true",
        help=(
            "Allow whatever the catalog serves, now and later; for an Agent, whatever the "
            "Organization allows."
        ),
    )
    default = change.add_mutually_exclusive_group()
    default.add_argument("--default", dest="default_model", help="The default model.")
    default.add_argument("--no-default", action="store_true", help="Remove the default model.")
    lock = change.add_mutually_exclusive_group()
    lock.add_argument(
        "--lock",
        action="store_true",
        help="Lock every Agent to the Organization's default model (Organization only).",
    )
    lock.add_argument("--unlock", action="store_true", help="Remove the lock.")
    _add_policy_argument(change)

    status = actions.add_parser(
        "status",
        help="Show which model an Agent's Runtime has installed.",
        description=(
            "Show each of the Agent's Runtime replicas: the model it installed, whether its "
            "report is fresh, and why it refused a policy, if it did."
        ),
    )
    status.add_argument("--application", required=True, help=APPLICATION_HELP)
    _add_page_arguments(status)


def _add_limits_parser(areas: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    limits = areas.add_parser(
        "limits",
        help="Show and set spending caps and alert budgets.",
        description=(
            "Read and set the Gateway's spending caps (requests past a cap are refused) and "
            "alert budgets (admins are told as spend crosses thresholds), at Organization, "
            "Agent (--application) or key (--key) scope."
        ),
    )
    actions = limits.add_subparsers(dest="gateway_limits_command", required=True)
    show = actions.add_parser(
        "show",
        help="Show the caps and alert budgets that apply.",
        description=(
            "Show the caps of the scope and of the Organization beside it, and the scope's "
            "alert budgets."
        ),
    )
    _add_target_arguments(show, key=True)
    _add_json_argument(show)
    show.set_defaults(_cloud_render=render_limits)

    change = actions.add_parser(
        "set",
        help="Set or remove spending caps.",
        description=(
            "Set caps (--cap monthly=100) or remove them (--remove-cap weekly) at the scope. "
            "Other periods' caps are kept; zero forbids spend. An Agent without a policy gets "
            "one that follows the Organization's models. A key without a lifetime cap can "
            "be given its first with --lifetime-cap."
        ),
    )
    _add_target_arguments(change, key=True)
    _add_period_arguments(change, "cap", "A spending cap, such as monthly=100 (USD).")
    change.add_argument(
        "--lifetime-cap",
        type=capped_amount,
        metavar="USD",
        help="A key's first lifetime cap, in USD, counting what the key has spent so far. "
        "Only with --key, once: a lifetime cap can't be changed or removed afterwards.",
    )
    _add_policy_argument(change)

    alerts = actions.add_parser(
        "alerts",
        help="Set or remove alert budgets.",
        description=(
            "Set alert budgets (--budget monthly=500) or remove them (--remove-budget daily). "
            "Admins are alerted as spend crosses each threshold of a budget."
        ),
    )
    _add_target_arguments(alerts, key=True)
    _add_period_arguments(alerts, "budget", "An alert budget, such as monthly=500 (USD).")
    alerts.add_argument(
        "--thresholds",
        type=thresholds,
        help="Percentages of the budgets set here to alert at, such as 50,80,100 (the "
        "default for a new budget). Budgets not set here keep theirs.",
    )


def _add_usage_parser(areas: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    usage = areas.add_parser(
        "usage",
        help="Read an Agent's settled requests and spend, one request, or a month's usage.",
        description=(
            "Read Gateway usage: an Agent's settled requests and spend, one request, or the "
            "Organization's usage and cost for one month."
        ),
    )
    actions = usage.add_subparsers(dest="gateway_usage_command", required=True)
    agent = actions.add_parser(
        "agent",
        help="An Agent's settled requests, with spend by model.",
        description=(
            "List the Agent's settled requests with their cost, and totals by model, model "
            "level and model slot. One page by default; --all reads every page, "
            "and --since/--until keep the requests made in that time. "
            "Cloud keeps the pages to that window (an older Cloud lists every page, newest "
            "first, and the command keeps the window itself, stopping at a page older than "
            "--since). "
            "An evaluation's requests count apart, as evaluation spend."
        ),
    )
    agent.add_argument("--application", required=True, help=APPLICATION_HELP)
    _add_page_arguments(agent)
    agent.add_argument("--all", action="store_true", help="Read every page and total them.")
    agent.add_argument(
        "--since", type=instant, help="Only requests made at or after this time (implies --all)."
    )
    agent.add_argument(
        "--until", type=instant, help="Only requests made before this time (implies --all)."
    )
    _add_json_argument(agent)
    agent.set_defaults(_cloud_render=render_usage)

    agent_month = actions.add_parser(
        "agent-month",
        help="An Agent's requests and spend for one month, per day and per model.",
        description=(
            "Sum one UTC month of the Agent's settled requests and their cost, per day and per "
            "model. Cloud reads a bounded number of requests for one summary; past that the "
            "totals are partial and the command says so."
        ),
    )
    agent_month.add_argument("--application", required=True, help=APPLICATION_HELP)
    agent_month.add_argument(
        "month",
        nargs="?",
        type=month_argument,
        help="The UTC month as YYYY-MM, such as 2026-11 (default: the current UTC month).",
    )
    _add_json_argument(agent_month)
    agent_month.set_defaults(_cloud_render=render_agent_month)

    request = actions.add_parser(
        "request",
        help="Show one Gateway request and its settlement.",
        description="Show one Gateway request: its key, model, status and settled cost.",
    )
    request.add_argument("request_id", help="The request's id (X-Cayu-Request-Id).")
    request.add_argument(
        "--evidence", action="store_true", help="Show its retained evidence instead."
    )
    add_month_parser(actions)


def _add_models_argument(parser: argparse.ArgumentParser, *, required: bool, help: str) -> None:
    parser.add_argument(
        "--model", dest="models", action="append", required=required, metavar="MODEL", help=help
    )


def _add_scope_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scope",
        action="append",
        choices=KEY_SCOPES,
        help="What the key may do: inference (the default) and receipts; repeat for both.",
    )


def _add_key_file_argument(parser: argparse.ArgumentParser) -> None:
    # Named as `api-keys create --key-file`: the file holds the key's token, the key itself.
    parser.add_argument(
        "--key-file",
        type=Path,
        help="Write the key's token to this new file, only you can read, instead of printing it.",
    )


def _add_target_arguments(parser: argparse.ArgumentParser, *, key: bool) -> None:
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--application", help=f"An Agent's scope instead of the Organization's. {APPLICATION_HELP}"
    )
    if key:
        target.add_argument("--key", dest="key_id", help="A key's scope, by its id.")


def _add_policy_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--policy",
        dest="policy_id",
        help="The policy to change, when the scope has more than one (`show` lists them).",
    )


def _add_period_arguments(parser: argparse.ArgumentParser, name: str, help: str) -> None:
    parser.add_argument(
        f"--{name}", dest="amounts", action="append", type=period_amount, default=[], help=help
    )
    parser.add_argument(
        f"--remove-{name}",
        dest="removed",
        action="append",
        choices=PERIODS,
        default=[],
        help=f"Remove the {name} of this period; repeat for more.",
    )


def _add_page_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--limit",
        type=_positive_whole_number,
        help="At most this many items; Cayu Cloud decides when it is left out.",
    )
    parser.add_argument("--cursor", help="Go on after an earlier page, from its next_cursor.")


def _add_json_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of text."
    )


def provider_id(value: str) -> str:
    """A provider's id (``openai``, ``cayu``), which Cloud checks it serves."""

    if _PROVIDER.fullmatch(value) is None:
        raise argparse.ArgumentTypeError("must be a provider id such as openai or bedrock-role")
    return value


def own_provider_id(value: str) -> str:
    """An own provider's id, for `fallback`: Cayu and `auto` have no backup switch."""

    if provider_id(value) in ("cayu", "auto"):
        raise argparse.ArgumentTypeError(f"{value} has no backup switch; name an own provider.")
    return value


def expiry(value: str) -> str:
    """A key's expiry: a duration from now (``30d``, ``12h``) or an aware ISO 8601 time."""

    duration = _DURATION.fullmatch(value)
    if duration is not None:
        amount = int(duration.group(1))
        try:
            delta = timedelta(days=amount) if duration.group(2) == "d" else timedelta(hours=amount)
            return (datetime.now(UTC) + delta).isoformat()
        except OverflowError:
            raise argparse.ArgumentTypeError("is past the latest time this CLI can write") from None
    return instant(value).isoformat()


def instant(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is not None:
            return parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        pass
    raise argparse.ArgumentTypeError("must be a time with its offset, such as 2027-01-31T00:00:00Z")


def period_amount(value: str) -> tuple[str, int]:
    """``PERIOD=USD`` as the period and the amount in nano-USD."""

    match = _PERIOD_AMOUNT.fullmatch(value)
    if match is None or match.group(1) not in PERIODS:
        raise argparse.ArgumentTypeError(
            "must be PERIOD=USD with a period of daily, weekly or monthly, such as monthly=100"
        )
    return match.group(1), capped_amount(match.group(2))


def thresholds(value: str) -> tuple[int, ...]:
    """``50,80,100`` as basis points, each a percentage from 1 to 100, distinct and ordered."""

    parts = value.split(",")
    if not all(part.isdecimal() and 1 <= int(part) <= 100 for part in parts):
        raise argparse.ArgumentTypeError("must be percentages from 1 to 100, such as 50,80,100")
    return tuple(sorted({int(part) * 100 for part in parts}))


def gateway_command(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str | None
) -> dict[str, Any]:
    """Run one `gateway` action; ``application_id`` is the Agent its --application names."""

    area = arguments.gateway_command
    action = getattr(arguments, f"gateway_{area}_command")
    if (area, action) == ("usage", "month"):
        # Billing's report, not Gateway management: Cloud's own refusals say why.
        return {"operation": "gateway.usage.month", "result": month_usage(arguments, client)}
    run, flag = _ACTIONS[(area, action)]
    try:
        result = run(arguments, client, application_id)
    except DelegationError:
        # Already in the delegation's own words, with what it read.
        raise
    except CloudApiError as exc:
        raise _explained(
            exc,
            client,
            flag,
            key_id=getattr(arguments, "key_id", None),
            rotating=action == "rotate",
        ) from None
    return {"operation": f"gateway.{area}.{action}", "result": result}


def _explained(
    exc: CloudApiError,
    client: CloudApiClient,
    flag: str,
    *,
    key_id: str | None = None,
    rotating: bool = False,
    identity: CloudIdentity | None = None,
) -> Exception:
    """``exc`` in words: management turned off, a scope not enrolled yet, or who may act.
    ``identity``: the command's own read of `/v1/me`, where it has one."""

    if _route_missing(exc):
        try:
            answer = (identity or CloudIdentity(client)).answer()
        except CloudApiError:
            return _error("gateway_management_unknown", MANAGEMENT_UNCHECKED)
        served = answer.get(_KEYS_FLAG)
        if served is False:
            return _error("gateway_management_off", MANAGEMENT_OFF)
        if answer.get(flag) is False:
            return _error(
                "gateway_management_off",
                f"This Cayu Cloud serves Gateway keys, but not its {_PARTS[flag]}.",
            )
        if served is None:
            return _error("gateway_management_unavailable", MANAGEMENT_UNKNOWN)
        return exc
    invalid = _invalid_here(exc)
    if invalid is not None:
        return invalid
    detail = exc.body or {}
    if exc.code == "personal_keys_unavailable":
        return _with_message(exc, PERSONAL_KEYS_UNAVAILABLE)
    if exc.code == "key_publication_unknown":
        # Cloud may have published the key, so nothing about it is settled.
        message = _publication_unknown(detail, key_id)
        if rotating and key_id is not None:
            message += f" Key {key_id}'s old token may already have stopped working."
        return _with_message(exc, message)
    if bare_forbidden(exc):
        return _with_message(exc, _forbidden(exc, detail, key_id))
    if exc.code in _NEXT_STEPS:
        # Another refusal keeps the Gateway's own code and message, with what to do next.
        return _with_message(exc, f"{exc} {_NEXT_STEPS[exc.code]}")
    if exc.code == "no_models":
        return _with_message(exc, f"{exc} {NO_MODELS_NEXT}")
    if exc.code == "not_enrolled":
        return _with_message(exc, f"{exc} Nothing was changed.")
    if exc.code in {"idempotency_conflict", "key_conflict", "alert_conflict"}:
        # The command read the current revision just before; anything it could tell would
        # repeat was refused before asking, so this is a change made in between.
        return _with_message(
            exc,
            f"Cayu Cloud API returned HTTP {exc.status_code}: it changed since this command "
            "read it, and nothing was changed. Run the command again.",
        )
    return exc


def _forbidden(exc: CloudApiError, detail: Mapping[str, Any], key_id: str | None) -> str:
    """Why a 403: the guidance for the check the Gateway names, or neutral about a key. A
    `forbidden` carries no reason of Cloud's own; a personal key's limits refuse with
    `personal_key_limit`, which keeps its message (`_NEXT_STEPS`)."""

    named = detail.get("request_id") if exc.code == "forbidden" else None
    if isinstance(named, str) and named in _FORBIDDEN:
        return _FORBIDDEN[named]
    if exc.code == "forbidden" and key_id is not None:
        # The Gateway refuses a key that doesn't exist and one you may not manage alike.
        return KEY_NOT_ALLOWED.format(key_id=key_id)
    return ADMIN_REQUIRED


def _publication_unknown(detail: Mapping[str, Any], key_id: str | None) -> str:
    found = detail.get("key_id")
    named = found if isinstance(found, str) and found else key_id or "the key"
    return (
        f"Cloud couldn't confirm whether key {named} was published, and no token was delivered. "
        f"Check it with `cayu cloud gateway keys audit {named}` and revoke it with "
        f"`cayu cloud gateway keys revoke {named}` before making a replacement."
    )


def _route_missing(exc: CloudApiError) -> bool:
    return exc.status_code == 405 or (
        exc.status_code == 404 and exc.uncoded and exc.detail in {None, "Not Found"}
    )


def _with_message(exc: CloudApiError, message: str) -> CloudApiError:
    return CloudApiError(
        exc.category,
        message,
        status_code=exc.status_code,
        code=exc.code,
        body=exc.body,
        transport_error=exc.transport_error,
        request=exc.request,
        retry_after=exc.retry_after,
        structured=exc.structured,
        reported_code=exc.reported_code,
    )


# Keys


def _create_key(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    caps = _period_amounts(arguments.cap)
    lifetime = arguments.lifetime_cap
    if caps and arguments.personal:
        raise _error(
            "invalid_input",
            "--cap is set only after a key exists, so a personal key would work without it for "
            "a while; give a personal key --lifetime-cap USD, which Cloud sets as it issues it.",
        )
    if caps and arguments.key_file is None:
        raise _error(
            "invalid_input",
            "--cap needs --key-file: the key is created before its caps are set, so its "
            "token is written to a file first.",
        )
    if arguments.personal and lifetime is None:
        raise _error(
            "invalid_input",
            "A personal key needs --lifetime-cap USD, the most it may ever spend, at most the "
            "maximum per key your allowance names (`cayu cloud gateway keys allowance`). There "
            "is no default.",
        )
    identity = CloudIdentity(client)
    if arguments.personal:
        _require_personal_keys(identity)
        _require_within_allowance(client, identity, lifetime)
    payload: dict[str, object] = {
        "name": arguments.name,
        "owner_kind": "personal" if arguments.personal else "service",
        "agent_id": agent,
        "expires_at": arguments.expires,
        "allowed_models": _distinct(arguments.models),
        "scopes": _distinct(arguments.scope or ["inference"]),
    }
    if lifetime is not None:
        payload[_LIFETIME_LIMIT] = lifetime
    listing = "keys list --mine" if arguments.personal else "keys list"
    lost = (
        f"Cloud may have created the key {arguments.name!r}, but its token is lost: find it "
        f"with `cayu cloud gateway {listing}` and revoke it by its id."
    )

    def accept(key: dict[str, Any], issued: Mapping[str, Any]) -> dict[str, Any]:
        if lifetime is not None:
            _confirm_lifetime_cap(key, issued, lifetime, arguments.expires)
        if not caps:
            return {}
        return {"limits": _cap_new_key(client, identity, key, caps)}

    return _issue(client, "POST", _KEYS, payload, arguments.key_file, lost=lost, accept=accept)


def _confirm_lifetime_cap(
    key: Mapping[str, Any],
    issued: Mapping[str, Any],
    lifetime: int,
    expires: str,
) -> None:
    """Refuse a key Cloud issued with another lifetime cap than ``lifetime``, or expiring after
    ``expires`` (`_issue` revokes it and never delivers its token)."""

    # Cloud refuses a create whose cap it can't hold, so only an answer naming another cap counts.
    echoed = issued.get(_LIFETIME_LIMIT, lifetime)
    same_cap = type(echoed) is int and echoed == lifetime
    if same_cap and _no_later(key.get("expires_at"), expires):
        return
    said = (
        f"issued it to expire at {key.get('expires_at')}, after {expires}"
        if same_cap
        else f"answered a lifetime cap of {nano_to_dollars(echoed)}, not "
        f"{nano_to_dollars(lifetime)}"
    )
    raise _error(
        "gateway_key_cap_unconfirmed",
        f"Cloud {terminal_safe(said)}, so key {key['key_id']} isn't used and its token wasn't "
        "kept.",
    )


def _cap_new_key(
    client: CloudApiClient, identity: CloudIdentity, key: Mapping[str, Any], caps: Mapping[str, int]
) -> dict[str, Any]:
    """Set ``caps`` on a key just issued, whose token isn't delivered yet; a key whose caps
    aren't set is refused, and `_issue` revokes it, so no one ever holds it uncapped."""

    from cayu.cli.cloud import CloudCommandError

    key_id = key["key_id"]
    try:
        return _set_caps(
            client, _organization_id(client, identity), "key", key_id, caps, (), policy_id=None
        )
    except (CloudApiError, CloudAuthError, CloudCommandError) as failure:
        exc: Exception = failure
        if isinstance(failure, CloudApiError):
            exc = _explained(failure, client, _POLICY_FLAG, key_id=key_id, identity=identity)
        raise _error(
            "gateway_key_caps_not_set",
            f"Created key {key_id}, but its caps weren't set: {exc} Its token wasn't kept.",
        ) from None


def _withdrawn(client: CloudApiClient, key: Mapping[str, Any]) -> str:
    """Revoke a key whose token was never delivered, by its exact id; say how that went."""

    key_id = key["key_id"]
    try:
        revision = key.get("revision")
        if type(revision) is not int or revision < 1:
            # Cloud's answer gave no usable revision: revoking takes one, so read the key's own.
            revision = _key(client, key_id)["revision"]
        client.request(
            "POST",
            f"{_key_path(key_id)}/revoke",
            payload={"expected_revision": revision},
        )
    except (CloudApiError, CloudAuthError) as exc:
        # Unconfirmed, whatever the reason (an ended sign-in included): name the key to revoke.
        return (
            f"Revoking it failed too ({exc}); revoke it with `cayu cloud gateway keys revoke "
            f"{key_id}`, signing in again first if Cloud asked. No one holds its token."
        )
    return f"Key {key_id} was revoked."


def _list_keys(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    if arguments.mine:
        _require_personal_keys(CloudIdentity(client))
    query = _page_query(arguments, cursor="after")
    if agent is not None:
        query["agent"] = agent
    return client.request("GET", f"{_KEYS}/mine" if arguments.mine else _KEYS, query=query)


def _show_key(arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    return _key(client, arguments.key_id)


def _audit_key(arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    if arguments.cursor is not None and not arguments.cursor.isdecimal():
        raise _error("invalid_input", "A key audit's cursor is a whole number.")
    return client.request(
        "GET", f"{_key_path(arguments.key_id)}/audit", query=_page_query(arguments, "after")
    )


def _rotate_key(arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    key = _key(client, arguments.key_id)
    _require_active(key)
    lost = (
        f"Cloud may have rotated key {arguments.key_id}, so its old token may already have "
        "stopped working, but the new token is lost: check with `cayu cloud gateway keys "
        f"audit {arguments.key_id}` and rotate the new key again."
    )
    result = _issue(
        client,
        "POST",
        f"{_key_path(arguments.key_id)}/rotate",
        {"expected_revision": key["revision"]},
        arguments.key_file,
        lost=lost,
        new_key=False,
    )
    return {**result, "replaced_key_id": arguments.key_id}


def _restrict_key(arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    if arguments.models is None and arguments.expires is None and arguments.scope is None:
        raise _error("invalid_input", "Give --model, --scope or --expires to narrow the key.")
    key = _key(client, arguments.key_id)
    _require_active(key)
    models = key["allowed_models"] if arguments.models is None else _distinct(arguments.models)
    scopes = key["scopes"] if arguments.scope is None else _distinct(arguments.scope)
    expires = key["expires_at"] if arguments.expires is None else arguments.expires
    # Cloud refuses widening a key for good; say which part would widen it.
    widened = [model for model in models if model not in key["allowed_models"]]
    if widened:
        raise _widening(
            key, f"it may call only {', '.join(key['allowed_models'])}, not {', '.join(widened)}"
        )
    added = [scope for scope in scopes if scope not in key["scopes"]]
    if added:
        raise _widening(
            key, f"it has only the scopes {', '.join(key['scopes'])}, not {', '.join(added)}"
        )
    if arguments.expires is not None and _later(expires, key["expires_at"]):
        raise _widening(key, f"it expires at {key['expires_at']}; give an earlier --expires")
    return client.request(
        "PATCH",
        _key_path(arguments.key_id),
        payload={
            "expected_revision": key["revision"],
            "allowed_models": models,
            "scopes": scopes,
            "expires_at": expires,
        },
    )


def _revoke_key(arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    key = _key(client, arguments.key_id)
    if key.get("revoked") is True:
        # Already what the command asks for: say so rather than send a refused change.
        return {**key, "already_revoked": True}
    return client.request(
        "POST",
        f"{_key_path(arguments.key_id)}/revoke",
        payload={"expected_revision": key["revision"]},
    )


def _allowance(_arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    # Refused rather than hidden while the install offers no personal keys, so a script learns
    # why it has no allowance.
    _require_personal_keys(CloudIdentity(client))
    try:
        answer, delegation = _read_allowance(client)
    except CloudApiError as exc:
        if _route_missing(exc):
            # An install without delegations (OIDC) has no personal keys to allow.
            raise _error("personal_keys_unavailable", PERSONAL_KEYS_UNAVAILABLE) from None
        raise
    maximum = None if delegation is None else delegation.get(MAXIMUM)
    # The most one key may carry, as a plain USD amount: null with no allowance, or one
    # without a maximum; and how many personal keys the caller holds active now, where Cloud
    # counts them.
    return {
        **answer,
        "delegation": delegation,
        # As `--lifetime-cap` and a policy file take it back, such as 1000.00.
        MAXIMUM_USD: nano_to_usd(maximum),
        _ACTIVE_COUNT: _counted(answer),
    }


def _require_within_allowance(
    client: CloudApiClient, identity: CloudIdentity, lifetime: int
) -> None:
    """Refuse a lifetime cap above the maximum per key the caller's allowance names, before
    asking for the key. Cloud decides everything else, and whatever this read can't say."""

    if identity.flag_state(LIMITS_FLAG) != "on":
        # Limits apply only where Cloud says it enforces them; elsewhere Cloud decides.
        return
    try:
        answer, delegation = _read_allowance(client)
    except CloudApiError:
        return
    if delegation is None:
        return
    maximum = delegation.get(MAXIMUM)
    if type(maximum) is int and lifetime > maximum:
        raise _error(
            "gateway_key_cap_above_maximum",
            f"--lifetime-cap {nano_to_dollars(lifetime)} is more than the "
            f"{nano_to_dollars(maximum)} your allowance lets one personal key carry; nothing "
            "was created. Give a cap no more than that, or ask an admin to raise it.",
        )
    limit = delegation.get(ACTIVE_KEYS)
    active = _counted(answer)
    if type(limit) is int and active is not None and active >= limit:
        raise _error(
            "gateway_active_keys_at_limit",
            f"You hold {active} active personal keys, and your allowance lets you hold "
            f"{limit} at once; nothing was created. To get a new token for a key you hold, "
            "rotate it (`cayu cloud gateway keys rotate KEY_ID`), which keeps its place. "
            "Otherwise revoke one you no longer use (`keys list --mine`, then `keys revoke "
            "KEY_ID`); on a company (OIDC) sign-in, revoking your last key can disconnect that "
            "sign-in, so rotate there instead. Or ask an admin to raise the limit.",
        )


def _read_allowance(client: CloudApiClient) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The caller's allowance answer, and its delegation without null limits when there is one."""

    answer = client.request("GET", _ALLOWANCE)
    delegation = answer.get("delegation")
    return answer, without_null_limits(delegation) if isinstance(delegation, dict) else None


def _counted(answer: Mapping[str, Any]) -> int | None:
    """How many active personal keys Cloud says the caller holds, or None where it doesn't."""

    count = answer.get(_ACTIVE_COUNT)
    return count if type(count) is int and count >= 0 else None


def _delegations(arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    return delegations_command(arguments, client)


def _own_providers(arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    return providers_command(arguments, client)


def _require_personal_keys(identity: CloudIdentity) -> None:
    """Refuse before asking when Cloud says this install offers no personal keys."""

    if identity.flag_state(PERSONAL_FLAG) == "off":
        raise _error("personal_keys_unavailable", PERSONAL_KEYS_UNAVAILABLE)


def _require_active(key: Mapping[str, Any]) -> None:
    if key.get("revoked") is True:
        raise _error(
            "gateway_key_revoked",
            f"Key {key['key_id']} is revoked, and a revoked key can't be changed. Create a new "
            "key instead.",
        )


def _widening(key: Mapping[str, Any], why: str) -> Exception:
    return _error(
        "gateway_key_widening",
        f"Key {key['key_id']} can only be narrowed: {why}. Create a new key to widen it.",
    )


def _later(candidate: str, current: object) -> bool:
    try:
        return datetime.fromisoformat(candidate) > datetime.fromisoformat(str(current))
    except ValueError:
        return False


def _no_later(candidate: object, limit: str) -> bool:
    """Whether ``candidate`` is a time no later than ``limit``; False for anything else."""

    try:
        return datetime.fromisoformat(str(candidate)) <= datetime.fromisoformat(limit)
    except (TypeError, ValueError):
        return False


def _key(client: CloudApiClient, key_id: str) -> dict[str, Any]:
    key = client.request("GET", _key_path(key_id))
    if key.get("key_id") != key_id or type(key.get("revision")) is not int:
        raise CloudApiError("api_response_invalid", "Cayu Cloud answered another key.")
    return key


def _key_path(key_id: str) -> str:
    return f"{_KEYS}/{quote(key_id, safe='')}"


def _issue(
    client: CloudApiClient,
    method: str,
    path: str,
    payload: dict[str, object],
    key_file: Path | None,
    *,
    lost: str,
    accept: Callable[[dict[str, Any], Mapping[str, Any]], dict[str, Any]] | None = None,
    new_key: bool = True,
) -> dict[str, Any]:
    """Ask Cloud for a key and deliver its token once: in the result, or to ``key_file``.

    The file is reserved before Cloud is asked, so a path that exists or can't be written
    refuses before any key exists, and appears only once it holds the whole token. ``accept``
    checks the issued key before its token is delivered, answering what to add to the result;
    a new key whose checks fail, or whose token can't be delivered, is revoked by its id. A
    rotated key (not ``new_key``) is never revoked here: it says to rotate it again, and where
    only the link into place failed, which private file holds its new token.
    """

    pending = None if key_file is None else PendingPrivateFile.reserve(key_file.expanduser())
    try:
        issued = client.request(method, path, payload=payload)
    except CloudApiError as exc:
        _discard(pending)
        if _refused(exc):
            raise
        raise _with_message(exc, f"{exc} {lost}") from None
    except BaseException as failure:
        _discard(pending)
        if isinstance(failure, KeyboardInterrupt):
            print(lost, file=sys.stderr)
        raise
    key, token = issued.get("key"), issued.get("secret")
    if not isinstance(key, dict) or not isinstance(key.get("key_id"), str):
        _discard(pending)
        raise CloudApiError("api_response_invalid", f"Cayu Cloud's answer was invalid. {lost}")
    kept = False
    try:
        if not isinstance(token, str) or not token:
            raise CloudApiError("api_response_invalid", "Cayu Cloud's answer held no token.")
        added = {} if accept is None else accept(key, issued)
        if pending is not None:
            try:
                pending.publish(token)
            except OSError as exc:
                if not new_key and pending.partial.exists():
                    # The old token already stopped working: keep the new one where it is.
                    kept = True
                    raise _error(
                        "local_state_unavailable",
                        f"Cloud rotated key {key['key_id']}, but its new token couldn't be put "
                        f"at {pending.path} ({exc.strerror}): the new token is in "
                        f"{pending.partial}; move it into place or rotate again.",
                    ) from None
                raise _error(
                    "local_state_unavailable",
                    f"Cloud issued key {key['key_id']}, but its token couldn't be written to "
                    f"{pending.path} ({exc.strerror}) and wasn't kept.",
                ) from None
    except BaseException as failure:
        # Whatever kept the token from being delivered: a new key is revoked by its id, named
        # first so an interrupt during the revoke can't hide it; a rotated one is rotated again.
        # Neither the cleanup nor the notice can stop the revoke.
        if not kept:
            with contextlib.suppress(OSError):
                _discard(pending)
        key_id = key["key_id"]
        if new_key:
            with contextlib.suppress(OSError):
                print(
                    f"cayu cloud: key {key_id} was issued but its token wasn't kept; revoking it "
                    f"(if that fails: `cayu cloud gateway keys revoke {key_id}`).",
                    file=sys.stderr,
                )
            outcome = _withdrawn(client, key)
        else:
            outcome = (
                f"Rotate key {key_id} again to get a new token (`cayu cloud gateway keys rotate "
                f"{key_id}`)."
            )
        category = getattr(failure, "category", None)
        if isinstance(failure, Exception) and isinstance(category, str):
            raise _error(category, f"{failure} {outcome}") from None
        print(f"cayu cloud: {outcome}", file=sys.stderr)
        raise
    if pending is None:
        return {"key": key, "token": token, **added}
    return {"key": key, "key_file": str(pending.path), **added}


class PendingPrivateFile:
    """A new file only its owner can read, at ``path``, that appears whole or not at all.

    `reserve` refuses an existing ``path`` and opens a private file beside it, checking that the
    folder takes hard links, so a destination that can't be written refuses before a key is
    issued. `publish` writes the value there, flushes it to disk and links it at ``path``, which
    never replaces a file that appeared meanwhile. `discard` removes it.
    """

    def __init__(self, path: Path, partial: Path, descriptor: int) -> None:
        self.path, self.partial, self._descriptor = path, partial, descriptor

    @classmethod
    def reserve(cls, path: Path) -> PendingPrivateFile:
        if os.path.lexists(path):
            raise ApiKeyFileError(f"The key file {path} already exists; choose a new path.")
        try:
            descriptor, partial = tempfile.mkstemp(
                dir=path.parent, prefix=".cayu-key-", suffix=".partial"
            )
        except OSError as exc:
            raise ApiKeyFileError(
                f"Could not create the key file {path}: {exc.strerror}."
            ) from None
        reserved = cls(path, Path(partial), descriptor)
        # `publish` links the file into place; a filesystem that can't (some shared or
        # removable volumes) is refused now, before a key is issued or rotated, never after. The
        # probe links a closed file of its own: Windows can't remove a link to an open one.
        source = probe = None
        try:
            probe_descriptor, name = tempfile.mkstemp(
                dir=path.parent, prefix=".cayu-key-", suffix=".probe"
            )
            source = Path(name)
            os.close(probe_descriptor)
            os.link(source, f"{name}.link")
            probe = Path(f"{name}.link")
            probe.unlink()
            source.unlink()
        except BaseException as exc:
            for leftover in (probe, source):
                if leftover is not None:
                    with contextlib.suppress(OSError):
                        leftover.unlink(missing_ok=True)
            reserved.discard()
            if not isinstance(exc, OSError):
                raise
            raise ApiKeyFileError(
                f"Can't write the key file {path}: its folder doesn't allow the hard link that "
                f"puts the whole file in place at once ({exc.strerror}). Choose a path on "
                "another filesystem."
            ) from None
        return reserved

    def publish(self, value: str) -> None:
        """Write ``value`` and link it at ``path``. If only the link fails, the whole value stays
        in `partial` (the caller decides whether to `discard` it)."""

        try:
            data = (value + "\n").encode()
            while data:
                data = data[os.write(self._descriptor, data) :]
            os.fsync(self._descriptor)
            os.close(self._descriptor)
            self._descriptor = -1
        except BaseException:
            self.discard()
            raise
        os.link(self.partial, self.path)
        # The token is at ``path`` now: removing the partial name is best effort.
        with contextlib.suppress(OSError):
            self.partial.unlink(missing_ok=True)

    def discard(self) -> None:
        if self._descriptor >= 0:
            os.close(self._descriptor)
            self._descriptor = -1
        self.partial.unlink(missing_ok=True)


def _discard(pending: PendingPrivateFile | None) -> None:
    if pending is not None:
        pending.discard()


def _refused(exc: CloudApiError) -> bool:
    """Whether Cloud answered that it refused, so it made no key: a refusal (`cloud_refused`),
    or a scope not enrolled yet, which Cloud refuses before writing anything."""

    return cloud_refused(exc) or (
        exc.category == "api_request_rejected"
        and exc.status_code == 503
        and exc.code == "not_enrolled"
    )


# Model policy and limits


def _catalog(_arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    return client.request("GET", _CATALOG)


def _providers(arguments: argparse.Namespace, client: CloudApiClient, agent: str | None) -> Any:
    payload = {}
    if agent is not None:
        payload["agent_id"] = agent
    if arguments.api or agent is not None:
        payload["protocol"] = arguments.api or "chat_completions"
    result = client.request("POST", "/v1/gateway/policies/preview-providers", payload=payload)
    models = result.get("models")
    if not isinstance(models, dict) or not all(
        isinstance(names, list) and all(isinstance(name, str) for name in names)
        for names in models.values()
    ):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud answered an invalid provider order."
        )
    return result


def render_providers(outcome: Mapping[str, Any]) -> str:
    labels = {
        "anthropic": "Anthropic",
        "bedrock-role": "Bedrock",
        "cayu": "Cayu",
        "openai": "OpenAI",
        "openai-subscription": "ChatGPT",
    }
    lines = ["Configured provider order. Model permissions and connection checks still apply."]
    for model, names in sorted(outcome["result"]["models"].items()):
        order = ", then ".join(labels.get(n, n) for n in names) or "No provider enabled"
        if len(names) == 1 and names[0] != "cayu":
            order += " only"
        lines.append(f"{_cell(model)}  {_cell(order)}")
    return "\n".join(lines)


def _provider_setting(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> Any:
    read = "/v1/gateway/policies/providers"
    current = client.request("POST", read, payload={})
    revision = current.get("revision")
    if type(revision) is not int or revision < 0:
        raise CloudApiError("api_response_invalid", "Invalid Gateway provider revision.")
    # Send just this choice, never a rewritten copy of every Agent's pins.
    provider = arguments.provider
    payload: dict[str, Any] = {"expected_revision": revision}
    if arguments.gateway_models_command == "pin":
        if agent is None:
            raise _error("invalid_input", "Choose an Agent with --application.")
        operation = "set-pin"
        payload.update(
            agent_id=agent,
            model=arguments.model,
            provider=None if provider == "auto" else provider,
        )
    else:
        operation = "set-fallback"
        payload.update(provider=provider, fallback_to_cayu=arguments.setting == "on")
    try:
        saved = client.request("POST", f"/v1/gateway/policies/{operation}", payload=payload)
    except CloudApiError as exc:
        # A refusal with Cloud's own reason already says what to fix.
        if not _unsupported(exc) or payload["provider"] is None or _REFUSED in str(exc):
            raise
        # Cloud's own code and message stay; this says which part it refused.
        raise _with_message(
            exc,
            f"{exc} Cayu Cloud refused provider {provider}, and nothing was changed: it may not "
            "serve that provider, or provider edits or fallback may be off on this install.",
        ) from None
    confirmed = client.request("POST", read, payload={})
    # A revision alone cannot confirm a spending control. Cloud omits an
    # enabled fallback flag and the empty pin list from its wire format.
    if operation == "set-pin":
        pins = confirmed.get("pins", [])
        applied = (
            isinstance(pins, list)
            and all(isinstance(p, dict) for p in pins)
            and [
                p.get("provider")
                for p in pins
                if p.get("agent_id") == agent and p.get("model") == arguments.model
            ]
            == ([] if provider == "auto" else [provider])
        )
    else:
        rules = confirmed.get("rules")
        matching = (
            [r for r in rules if isinstance(r, dict) and r.get("provider") == provider]
            if isinstance(rules, list)
            else []
        )
        applied = (
            len(matching) == 1
            and matching[0].get("fallback_to_cayu", True) is payload["fallback_to_cayu"]
        )
    if not applied or confirmed != saved or saved.get("revision") != revision + 1:
        raise CloudApiError(
            "api_response_invalid",
            "Could not confirm the Gateway settings. Check the provider order before trying again.",
        )
    return confirmed


def _show_models(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    organization = _organization_id(client)
    scope, scope_id = _target(arguments, organization, agent)
    configuration = _read_policy(client, organization, scope, scope_id)
    rows = [row for row in configuration["rows"] if isinstance(row, dict)]
    policies = [policy for row in rows for policy in row.get("policies", [])]
    # A key calls only its own models, whatever its policies allow.
    ceilings = [_listed(policy) for policy in policies]
    if scope == "key":
        ceilings.append(_key(client, scope_id)["allowed_models"])
    allowed = _intersection(ceilings)
    own = next(
        (
            row.get("policies", [])
            for row in rows
            if (row["principal"]["scope"], row["principal"]["scope_id"]) == (scope, scope_id)
        ),
        [],
    )
    locked = next(
        (
            policy["rules"].get("default_model")
            for policy in policies
            if policy["rules"].get("model_lock") is True
        ),
        None,
    )
    return {
        "organization_id": organization,
        "scope": scope,
        "scope_id": scope_id,
        "allowed_models": allowed or [],
        "follows_catalog": any(_follows(policy) for policy in policies if _organization(policy)),
        # An Agent whose policies all follow the catalog names no models of its own; one
        # policy with a list still narrows it to that list.
        "follows_organization": (
            scope == "agent" and bool(own) and all(_follows(policy) for policy in own)
        ),
        "admitted_models": [
            model
            for model in _admitted(client, policies, allowed)
            if locked is None or model == locked
        ],
        "default_model": locked
        or _default_model(rows, scope, scope_id)
        or _default_model(rows, "organization", organization),
        "locked_to": locked,
        "enrolled": len(rows) == len(configuration["rows"]),
        "configuration": configuration,
    }


def _set_models(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    if (
        arguments.models is None
        and arguments.default_model is None
        and not arguments.no_default
        and not arguments.lock
        and not arguments.unlock
        and not arguments.follow_catalog
    ):
        raise _error(
            "invalid_input",
            "Give --model, --follow-catalog, --default, --no-default, --lock or --unlock.",
        )
    if arguments.follow_catalog and arguments.models is not None:
        raise _error("invalid_input", "Give --model or --follow-catalog, not both.")
    organization = _organization_id(client)
    scope, scope_id = _target(arguments, organization, agent)
    if scope != "organization" and (arguments.lock or arguments.unlock):
        raise _error(
            "invalid_input", "Only the Organization's policy locks Agents to its default model."
        )
    models = None if arguments.models is None else _distinct(arguments.models)
    if arguments.follow_catalog:
        models = []
    default_changes = arguments.default_model is not None or arguments.no_default

    def change(rules: dict[str, Any]) -> dict[str, Any]:
        if models is not None:
            # A list narrows the policy to it; no list follows the catalog (an Agent's, its
            # Organization's models).
            rules["allowed_models"] = models
            rules.pop("follows_catalog", None)
            if not models:
                rules["follows_catalog"] = True
        if default_changes:
            rules["default_model"] = arguments.default_model
        if arguments.lock:
            rules["model_lock"] = True
        if arguments.unlock:
            rules.pop("model_lock", None)
        if rules.get("model_lock") is True and rules.get("default_model") is None:
            raise _error("invalid_input", "Choose a default model (--default) to lock Agents to.")
        default = rules.get("default_model")
        # Following the catalog, Cloud decides which defaults the Organization's takes; an
        # Agent's is checked against its Organization's models in `_edit_policy`.
        if not _follows({"rules": rules}) and default not in (None, *rules["allowed_models"]):
            raise _error("invalid_input", f"The default model {default} isn't among its models.")
        return rules

    try:
        return _edit_policy(
            client,
            organization,
            scope,
            scope_id,
            change,
            policy_id=arguments.policy_id,
            siblings_default=arguments.default_model if default_changes else _UNCHANGED,
            new_models=models,
        )
    except CloudApiError as exc:
        if not arguments.follow_catalog or exc.code != "unsupported_request":
            raise
        # Cloud's own code and message stay; this says which part it refused.
        if scope == "organization":
            explanation = (
                "Cayu Cloud refused letting the Organization's models follow the catalog, "
                "and nothing was changed: its operator turns that on, and a Cayu Cloud older "
                "than that refuses it too."
            )
        else:
            explanation = (
                "Cayu Cloud refused letting this Agent's models follow its Organization's, "
                "and nothing was changed; a Cayu Cloud from before Agent policies could follow "
                "refuses it. Give the Agent its own list with --model instead."
            )
        raise _with_message(exc, f"{exc} {explanation}") from None


def _model_status(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    assert agent is not None
    return client.request(
        "GET", f"{_AGENTS}/{quote(agent, safe='')}/replicas", query=_page_query(arguments)
    )


def _show_limits(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    organization = _organization_id(client)
    scope, scope_id = _target(arguments, organization, agent)
    configuration = _read_policy(client, organization, scope, scope_id)
    caps = [
        {
            "scope": row["principal"]["scope"],
            "scope_id": row["principal"]["scope_id"],
            "policy_id": policy["binding"]["policy_id"],
            "period": cap["period"],
            "ceiling_nano_usd": cap["ceiling_nano_usd"],
        }
        for row in configuration["rows"]
        if isinstance(row, dict)
        for policy in row.get("policies", [])
        for cap in policy["rules"].get("hard_limits", [])
    ]
    alerts = _read_alerts(client, scope, scope_id)
    return {
        "organization_id": organization,
        "scope": scope,
        "scope_id": scope_id,
        "caps": caps,
        "alert_budgets": alerts["configuration"],
        "configuration": configuration,
    }


def _show_timezone(
    _arguments: argparse.Namespace, client: CloudApiClient, _: str | None
) -> dict[str, Any]:
    organization = _organization_id(client)
    configuration = _enrolled_schedule(client, organization)
    return summary(organization, configuration["schedule"]["expected"])


def _set_timezone(
    arguments: argparse.Namespace, client: CloudApiClient, _: str | None
) -> dict[str, Any]:
    organization = _organization_id(client)
    configuration = _enrolled_schedule(client, organization)
    expected = configuration["schedule"]["expected"]
    try:
        scheduled = transition(expected, arguments.timezone, datetime.now(UTC))
    except TimezoneRefused as refused:
        raise _error("gateway_timezone_refused", str(refused)) from None
    if scheduled is None:
        return summary(organization, expected, changed=False)
    payload: dict[str, object] = {
        "schema_version": 1,
        "operation_id": str(uuid.uuid4()),
        "before": {
            "schema_version": 1,
            "schedule": configuration["schedule"],
            "scopes": configuration["rows"],
        },
        "transition": scheduled,
    }
    after = _with_operation(
        client, _POLICY_SCHEDULE, payload, readback="`cayu cloud gateway timezone show`"
    )
    try:
        return summary(organization, after["change"]["after"]["schedule"]["expected"], changed=True)
    except (KeyError, TypeError):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud didn't confirm the scheduled timezone."
        ) from None


def _enrolled_schedule(client: CloudApiClient, organization: str) -> dict[str, Any]:
    configuration = _read_policy(client, organization, "organization", organization)
    if configuration.get("schedule") is None or configuration["rows"][0] is None:
        raise _not_enrolled(configuration, "organization")
    return configuration


def _set_limits(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    caps = _period_amounts(arguments.amounts)
    removed = _removed(arguments.removed, caps)
    lifetime = arguments.lifetime_cap
    if not caps and not removed and lifetime is None:
        raise _error(
            "invalid_input", "Give --cap PERIOD=USD, --remove-cap PERIOD or --lifetime-cap USD."
        )
    if lifetime is not None and arguments.key_id is None:
        raise _error("invalid_input", "--lifetime-cap is for a key's scope; give --key.")
    if lifetime is not None:
        caps[_LIFETIME] = lifetime
    organization = _organization_id(client)
    scope, scope_id = _target(arguments, organization, agent)
    return _set_caps(
        client, organization, scope, scope_id, caps, removed, policy_id=arguments.policy_id
    )


def _set_caps(
    client: CloudApiClient,
    organization: str,
    scope: str,
    scope_id: str,
    caps: Mapping[str, int],
    removed: Iterable[str],
    *,
    policy_id: str | None,
) -> dict[str, Any]:
    removed = set(removed)

    def change(rules: dict[str, Any]) -> dict[str, Any]:
        kept = [cap for cap in rules.get("hard_limits", []) if cap["period"] not in caps]
        rules["hard_limits"] = sorted(
            [cap for cap in kept if cap["period"] not in removed]
            + [
                {"schema_version": 1, "period": period, "ceiling_nano_usd": amount}
                for period, amount in caps.items()
            ],
            key=lambda cap: _PERIOD_ORDER.get(cap["period"], len(_PERIOD_ORDER)),
        )
        return rules

    return _edit_policy(client, organization, scope, scope_id, change, policy_id=policy_id)


def _set_alerts(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    budgets = _period_amounts(arguments.amounts)
    removed = _removed(arguments.removed, budgets)
    if not budgets and not removed:
        raise _error("invalid_input", "Give --budget PERIOD=USD or --remove-budget PERIOD.")
    if any(amount == 0 for amount in budgets.values()):
        raise _error("invalid_input", "An alert budget must be more than zero.")
    organization = _organization_id(client)
    scope, scope_id = _target(arguments, organization, agent)
    current = _read_alerts(client, scope, scope_id)
    before = current["configuration"]
    owner = current["scope_id"]
    existing = {item["period"]: item for item in (before or {}).get("rules", {}).get("budgets", [])}
    chosen = arguments.thresholds
    after_budgets = [
        item for period, item in existing.items() if period not in budgets and period not in removed
    ] + [
        {
            "schema_version": 1,
            "period": period,
            "amount_nano_usd": amount,
            "thresholds_basis_points": list(
                chosen
                or existing.get(period, {}).get("thresholds_basis_points")
                or _DEFAULT_THRESHOLDS_BASIS_POINTS
            ),
        }
        for period, amount in budgets.items()
    ]
    payload: dict[str, object] = {
        "operation_id": str(uuid.uuid4()),
        "before": before,
        "after": {
            "schema_version": 1,
            "organization_id": organization,
            "scope": scope,
            "scope_id": owner,
            "revision": (before or {}).get("revision", 0) + 1,
            "rules": {
                "schema_version": 1,
                "budgets": sorted(after_budgets, key=lambda item: _PERIOD_ORDER[item["period"]]),
            },
        },
    }
    if scope == "key":
        payload["key_id"] = scope_id
    return _with_operation(client, _ALERTS_EDIT, payload)


_PERIOD_ORDER = {period: index for index, period in enumerate((*PERIODS, _LIFETIME))}
_UNCHANGED = object()


def _edit_policy(
    client: CloudApiClient,
    organization: str,
    scope: str,
    scope_id: str,
    change: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    policy_id: str | None,
    siblings_default: object = _UNCHANGED,
    new_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read the scope's policy, change one of its policies' rules and send the edit.

    The edit names what it read as its `before`, so Cloud refuses it if anything changed in
    between. A scope without a policy gets a new one with ``new_models``; without them, an
    Agent's follows its Organization's models, so models the Organization gains later reach
    it, and a key's, which can't follow, copies the models every policy above it allows.
    """

    configuration = _read_policy(client, organization, scope, scope_id)
    rows = configuration["rows"]
    if configuration.get("schedule") is None or any(row is None for row in rows):
        raise _not_enrolled(configuration, scope)
    row = _row(rows, scope, scope_id)
    policies = row.get("policies", [])
    policy = _chosen_policy(policies, policy_id)
    operation = str(uuid.uuid4())
    # An Agent's new policy given no models follows its Organization's.
    follows_implicitly = policy is None and scope == "agent" and new_models is None
    if policy is None:
        if new_models is not None:
            models = list(new_models)
        elif scope == "agent":
            models = []
        else:
            models = _inherited_models(client, rows, scope)
            if not models:
                raise _error(
                    "invalid_input",
                    "The Organization allows no models yet. " + NO_MODELS_NEXT
                    if scope == "organization"
                    else "No models are allowed above this scope. " + NO_MODELS_NEXT,
                )
        rules: dict[str, Any] = {
            "schema_version": 1,
            "allowed_models": models,
            "default_model": None,
            "hard_limits": [],
        }
        # No models is following the catalog: an Agent's, its Organization's models.
        if not models:
            rules["follows_catalog"] = True
        new_id = f"cli-{operation}"
    else:
        rules = dict(policy["rules"])
        new_id = policy["binding"]["policy_id"]
    edited = change(rules)
    default = edited.get("default_model")
    # Cloud takes a following Agent policy whatever its default and refuses only its requests.
    if (
        scope == "agent"
        and _follows({"rules": edited})
        and siblings_default is not _UNCHANGED
        and default is not None
        and default not in _inherited_models(client, rows, scope)
    ):
        raise _error(
            "invalid_input", f"The default model {default} isn't among its Organization's models."
        )
    held = _lifetime_caps(policy["rules"]) if policy is not None else []
    if held and _lifetime_caps(edited) != held:
        raise _error(
            "invalid_input",
            f"Policy {new_id} has a lifetime cap, which is set once; "
            "it can't be changed or removed here.",
        )
    changes = [
        {
            "schema_version": 1,
            "scope": scope,
            "scope_id": scope_id,
            "policy_id": new_id,
            "before": policy,
            "rules": edited,
        }
    ]
    if siblings_default is not _UNCHANGED:
        # A scope has one default model, so its other policies follow it (as the portal does).
        changes += [
            {
                "schema_version": 1,
                "scope": scope,
                "scope_id": scope_id,
                "policy_id": sibling["binding"]["policy_id"],
                "before": sibling,
                "rules": {**sibling["rules"], "default_model": siblings_default},
            }
            for sibling in policies
            if sibling is not policy
        ]
    changes.sort(key=lambda item: item["policy_id"])
    payload: dict[str, object] = {
        "schema_version": 1,
        "operation_id": operation,
        "before": {"schema_version": 1, "schedule": configuration["schedule"], "scopes": rows},
        "changes": changes,
    }
    try:
        return _with_operation(client, _POLICY_EDIT, payload)
    except CloudApiError as exc:
        if not follows_implicitly or exc.code != "unsupported_request":
            raise
        raise _with_message(
            exc,
            f"{exc} This Cayu Cloud doesn't take an Agent policy that follows its "
            "Organization's models; give the Agent its models first with `cayu cloud gateway "
            f"models set --application {scope_id} --model MODEL`, then retry.",
        ) from None


def _lifetime_caps(rules: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [cap for cap in rules.get("hard_limits", []) if cap["period"] == _LIFETIME]


def _with_operation(
    client: CloudApiClient,
    path: str,
    payload: dict[str, object],
    *,
    readback: str = "`cayu cloud gateway limits show` or `models show`",
) -> Any:
    """Send one edit; when its outcome is unknown, say how to find out."""

    try:
        return client.request("POST", path, payload=payload)
    except CloudApiError as exc:
        if _refused(exc) and exc.code != "outcome_unknown":
            raise
        raise _with_message(
            exc,
            f"{exc} The change (operation {payload['operation_id']}) may have been applied: "
            f"read it back with {readback} before changing it again.",
        ) from None


def _read_policy(
    client: CloudApiClient, organization: str, scope: str, scope_id: str
) -> dict[str, Any]:
    keys = [["organization", organization]]
    if scope != "organization":
        keys.insert(0, [scope, scope_id])
    configuration = client.request("POST", _POLICY_READ, payload={"keys": keys})
    rows = configuration.get("rows")
    if (
        configuration.get("organization_id") != organization
        or not isinstance(rows, list)
        or len(rows) != len(keys)
        or any(
            row is not None and _principal(row) != key for row, key in zip(rows, keys, strict=True)
        )
    ):
        raise CloudApiError("api_response_invalid", "Cayu Cloud answered another policy.")
    return configuration


def _principal(row: Any) -> list[object] | None:
    principal = row.get("principal") if isinstance(row, dict) else None
    if not isinstance(principal, dict):
        return None
    return [principal.get("scope"), principal.get("scope_id")]


def _read_alerts(client: CloudApiClient, scope: str, scope_id: str) -> dict[str, Any]:
    """The scope's alert budgets, and the scope id they are kept under (a key's own owner)."""

    answer = client.request("POST", _ALERTS_READ, payload={"scope": scope, "scope_id": scope_id})
    owner = answer.get("scope_id", scope_id) if scope == "key" else scope_id
    configuration = answer.get("configuration")
    if not isinstance(owner, str) or (
        configuration is not None
        and (
            not isinstance(configuration, dict)
            or configuration.get("scope") != scope
            or configuration.get("scope_id") != owner
        )
    ):
        raise CloudApiError("api_response_invalid", "Cayu Cloud answered another alert budget.")
    return {"configuration": configuration, "scope_id": owner}


def _not_enrolled(configuration: Mapping[str, Any], scope: str) -> Exception:
    rows = configuration["rows"]
    organization = rows[-1]
    if configuration.get("schedule") is None or organization is None:
        what = "This Organization isn't"
    elif scope == "agent" and not any(
        policy["rules"].get("allowed_models") or _follows(policy)
        for policy in organization.get("policies", [])
    ):
        return _error("gateway_no_models", f"This Organization allows no models. {NO_MODELS_NEXT}")
    else:
        what = "This Agent isn't" if scope == "agent" else "This key isn't"
    return _error(
        "gateway_not_enrolled",
        f"{what} enrolled in the Gateway yet; nothing was changed. Retry in a few seconds.",
    )


def _row(rows: Sequence[Mapping[str, Any]], scope: str, scope_id: str) -> Mapping[str, Any]:
    return next(
        row
        for row in rows
        if row["principal"]["scope"] == scope and row["principal"]["scope_id"] == scope_id
    )


def _chosen_policy(
    policies: Sequence[dict[str, Any]], policy_id: str | None
) -> dict[str, Any] | None:
    if policy_id is not None:
        for policy in policies:
            if policy["binding"]["policy_id"] == policy_id:
                return policy
        raise _error(
            "invalid_input", f"The scope has no policy {policy_id}; `show` lists its policies."
        )
    if len(policies) > 1:
        names = ", ".join(policy["binding"]["policy_id"] for policy in policies)
        raise _error(
            "invalid_input", f"The scope has several policies ({names}); name one with --policy."
        )
    return policies[0] if policies else None


def _inherited_models(
    client: CloudApiClient, rows: Sequence[Mapping[str, Any]], scope: str
) -> list[str]:
    above = [
        policy
        for row in rows
        if row["principal"]["scope"] != scope
        for policy in row.get("policies", [])
    ]
    return _admitted(client, above, _intersection(_listed(policy) for policy in above))


def _follows(policy: Mapping[str, Any]) -> bool:
    """Whether a policy follows the catalog and names no models.

    An Organization's then admits whatever the catalog serves; an Agent's, whatever its
    Organization's policies admit.
    """

    return policy["rules"].get("follows_catalog") is True


def _organization(policy: Mapping[str, Any]) -> bool:
    return policy["binding"]["scope"] == "organization"


def _listed(policy: Mapping[str, Any]) -> list[str] | None:
    """The models a policy names, or None when it follows the catalog and names none."""

    return None if _follows(policy) else list(policy["rules"]["allowed_models"])


def _intersection(ceilings: Iterable[Sequence[str] | None]) -> list[str] | None:
    """The models every list names, in the first list's order; None when there is no list."""

    allowed: list[str] | None = None
    for models in ceilings:
        if models is not None:
            allowed = list(models) if allowed is None else [m for m in allowed if m in models]
    return allowed


def _admitted(
    client: CloudApiClient,
    policies: Sequence[Mapping[str, Any]],
    allowed: list[str] | None,
) -> list[str]:
    """The models ``policies`` admit now, given ``allowed``, what every list among them (and a
    key's own) names (`_intersection`): those, and while an Organization's follows the
    catalog, only what the catalog serves (all it serves when nothing else names models). An
    Agent's that follows it adds no list, so it leaves the Organization's in force."""

    if not any(_follows(policy) for policy in policies if _organization(policy)):
        return allowed or []
    catalog = _catalog_models(client)
    return catalog if allowed is None else [model for model in allowed if model in catalog]


def _catalog_models(client: CloudApiClient) -> list[str]:
    try:
        catalog = client.request("GET", _CATALOG)
    except CloudApiError as exc:
        raise _explained(exc, client, _CATALOG_FLAG) from None
    data = catalog.get("data")
    if not isinstance(data, list) or not all(
        isinstance(item, dict) and isinstance(item.get("id"), str) for item in data
    ):
        raise CloudApiError("api_response_invalid", "Cayu Cloud answered an invalid catalog.")
    return _distinct([item["id"] for item in data])


def _default_model(rows: Sequence[Mapping[str, Any]], scope: str, scope_id: str) -> str | None:
    for row in rows:
        if (row["principal"]["scope"], row["principal"]["scope_id"]) != (scope, scope_id):
            continue
        for policy in row.get("policies", []):
            if policy["rules"].get("default_model"):
                return policy["rules"]["default_model"]
    return None


def _target(arguments: argparse.Namespace, organization: str, agent: str | None) -> tuple[str, str]:
    if agent is not None:
        return "agent", agent
    key_id = getattr(arguments, "key_id", None)
    if key_id is not None:
        return "key", key_id
    return "organization", organization


def _organization_id(client: CloudApiClient, identity: CloudIdentity | None = None) -> str:
    organization = (identity or CloudIdentity(client)).answer().get("organization_id")
    if not isinstance(organization, str) or not organization:
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud didn't say which Organization this acts in."
        )
    return organization


# Usage


def _agent_usage(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    assert agent is not None
    path = f"{_AGENTS}/{quote(agent, safe='')}/usage"
    query = _page_query(arguments)
    since, until = arguments.since, arguments.until
    windowed = since is not None or until is not None
    if not (arguments.all or windowed):
        return client.request("GET", path, query=query)
    if since is not None and until is not None and not since < until:
        raise _error("invalid_input", "--since must be earlier than --until.")
    # Cloud keeps a page to the window and seeks to it by index. A Cloud older than that
    # refuses the parameters; it is read without them, and the filter below keeps the window.
    window = {
        name: at.isoformat() for name, at in (("since", since), ("until", until)) if at is not None
    }
    items: list[dict[str, Any]] = []
    totals: dict[str, dict[str, list[int]]] = {
        name: {} for name in ("by_model", "by_level", "by_slot", "by_evaluation")
    }
    page: dict[str, Any] = {}
    pages = 0
    remaining: str | None = None
    # A cursor seen before means the pages don't advance; a valid list is read to its end.
    seen: set[str] = set() if arguments.cursor is None else {arguments.cursor}
    while True:
        try:
            page = client.request("GET", path, query={**query, **window})
        except CloudApiError as exc:
            if not (window and pages == 0 and _unsupported(exc)):
                raise
            window = {}
            continue
        pages += 1
        listed = page.get("items", [])
        items += listed
        for name, summed in totals.items():
            for total in page.get(name, []):
                counted = summed.setdefault(total["key"], [0, 0])
                counted[0] += total["requests"]
                counted[1] += total["customer_cost_nano_usd"]
        remaining = page.get("next_cursor")
        if remaining is None or page.get("complete") is True:
            remaining = None
            break
        # Pages list requests newest first, so after a page whose requests all came before
        # `since` every later page is older still.
        if since is not None and listed and all(_before(item, since) for item in listed):
            remaining = None
            break
        if remaining in seen:
            raise CloudApiError("api_response_invalid", "Cloud's usage pages repeat a cursor.")
        seen.add(remaining)
        query = {**query, "cursor": remaining}
    evaluations_windowed = False
    if windowed:
        kept = [item for item in items if _within(item, since, until)]
        # Cloud windows an evaluation's requests with the Agent's when it keeps the window;
        # otherwise their totals cover every page read (`evaluations_windowed` says which).
        evaluations_windowed = bool(window) and len(kept) == len(items)
        items = kept
        totals = {
            "by_model": _summed(items, lambda item: item.get("model_id")),
            "by_level": _summed(items, lambda item: item.get("model_level")),
            "by_slot": _summed(items, lambda item: item.get("model_slot")),
            "by_evaluation": totals["by_evaluation"],
        }
    result: dict[str, Any] = {
        "organization_id": page.get("organization_id"),
        "agent_id": page.get("agent_id"),
        "items": items,
        "complete": remaining is None,
        "next_cursor": remaining,
        "pages": pages,
        "requests": len(items),
        "customer_cost_nano_usd": sum(item["customer_cost_nano_usd"] for item in items),
        **{
            name: [
                {"key": key, "requests": requests, "customer_cost_nano_usd": cost}
                for key, (requests, cost) in sorted(summed.items())
            ]
            for name, summed in totals.items()
        },
    }
    if windowed:
        result["since"] = None if arguments.since is None else arguments.since.isoformat()
        result["until"] = None if arguments.until is None else arguments.until.isoformat()
        result["evaluations_windowed"] = evaluations_windowed
    return result


def _unsupported(exc: CloudApiError) -> bool:
    """Cloud's refusal of a query it doesn't take, such as a window from an older Cloud."""

    return exc.status_code == 400 and exc.code == "unsupported_request"


def _before(item: Mapping[str, Any], since: datetime) -> bool:
    try:
        return datetime.fromisoformat(item["requested_at"]) < since
    except (KeyError, TypeError, ValueError):
        return False


def _within(item: Mapping[str, Any], since: datetime | None, until: datetime | None) -> bool:
    try:
        at = datetime.fromisoformat(item["requested_at"])
    except (KeyError, TypeError, ValueError):
        return False
    return (since is None or at >= since) and (until is None or at < until)


def _summed(
    items: Sequence[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], object]
) -> dict[str, list[int]]:
    summed: dict[str, list[int]] = {}
    for item in items:
        name = key(item)
        if isinstance(name, str):
            counted = summed.setdefault(name, [0, 0])
            counted[0] += 1
            counted[1] += item["customer_cost_nano_usd"]
    return summed


def _agent_month(
    arguments: argparse.Namespace, client: CloudApiClient, agent: str | None
) -> dict[str, Any]:
    assert agent is not None
    path = f"{_AGENTS}/{quote(agent, safe='')}/usage/summary"
    month = arguments.month or datetime.now(UTC).strftime("%Y-%m")
    try:
        return client.request("GET", path, query={"month": month})
    except CloudApiError as exc:
        if not _route_missing(exc):
            raise
        # Cloud refuses an Agent that isn't the Organization's with 403, never 404, so a
        # missing route is Gateway management turned off or an install older than the summary.
        explained = _explained(exc, client, _USAGE_FLAG)
        if explained is not exc:
            raise explained from None
        raise _error("gateway_usage_summary_unavailable", AGENT_MONTH_UNAVAILABLE) from None


def _request(arguments: argparse.Namespace, client: CloudApiClient, _: str | None) -> Any:
    path = f"{_REQUESTS}/{quote(arguments.request_id, safe='')}"
    return client.request("GET", f"{path}/evidence" if arguments.evidence else path)


# Shared


def _page_query(arguments: argparse.Namespace, cursor: str = "cursor") -> dict[str, str]:
    query: dict[str, str] = {}
    if arguments.limit is not None:
        query["limit"] = str(arguments.limit)
    if arguments.cursor is not None:
        query[cursor] = arguments.cursor
    return query


def _distinct(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _period_amounts(values: Iterable[tuple[str, int]]) -> dict[str, int]:
    amounts: dict[str, int] = {}
    for period, amount in values:
        if period in amounts:
            raise _error("invalid_input", f"The {period} amount is given twice.")
        amounts[period] = amount
    return amounts


def _removed(removed: Sequence[str], set_here: Mapping[str, int]) -> list[str]:
    both = sorted(set(removed) & set(set_here))
    if both:
        raise _error("invalid_input", f"{', '.join(both)} is both set and removed; choose one.")
    return _distinct(removed)


_Action = Callable[[argparse.Namespace, CloudApiClient, str | None], Any]
_ACTIONS: dict[tuple[str, str], tuple[_Action, str]] = {
    ("keys", "create"): (_create_key, _KEYS_FLAG),
    ("keys", "list"): (_list_keys, _KEYS_FLAG),
    ("keys", "show"): (_show_key, _KEYS_FLAG),
    ("keys", "audit"): (_audit_key, _KEYS_FLAG),
    ("keys", "rotate"): (_rotate_key, _KEYS_FLAG),
    ("keys", "restrict"): (_restrict_key, _KEYS_FLAG),
    ("keys", "revoke"): (_revoke_key, _KEYS_FLAG),
    ("keys", "allowance"): (_allowance, _KEYS_FLAG),
    **{
        ("delegations", action): (_delegations, PERSONAL_FLAG)
        for action in ("show", "grant", "revoke")
    },
    ("models", "catalog"): (_catalog, _CATALOG_FLAG),
    **{("models", action): (run, _POLICY_FLAG) for action, run in AGENT_MODEL_ACTIONS.items()},
    ("models", "providers"): (_providers, _POLICY_FLAG),
    ("models", "fallback"): (_provider_setting, _POLICY_FLAG),
    ("models", "pin"): (_provider_setting, _POLICY_FLAG),
    ("models", "show"): (_show_models, _POLICY_FLAG),
    ("models", "set"): (_set_models, _POLICY_FLAG),
    ("models", "status"): (_model_status, _USAGE_FLAG),
    **{
        ("providers", action): (_own_providers, _POLICY_FLAG)
        for action in ("list", *PROVIDER_WRITES)
    },
    ("limits", "show"): (_show_limits, _POLICY_FLAG),
    ("limits", "set"): (_set_limits, _POLICY_FLAG),
    ("limits", "alerts"): (_set_alerts, _POLICY_FLAG),
    ("timezone", "show"): (_show_timezone, _POLICY_FLAG),
    ("timezone", "set"): (_set_timezone, _POLICY_FLAG),
    ("usage", "agent"): (_agent_usage, _USAGE_FLAG),
    ("usage", "agent-month"): (_agent_month, _USAGE_FLAG),
    ("usage", "request"): (_request, _KEYS_FLAG),
}


# Text output


def render_keys(outcome: Mapping[str, Any]) -> str:
    result = outcome["result"]
    lines = _table(
        ("KEY", "NAME", "OWNER", "AGENT", "MODELS", "EXPIRES", "REVOKED"),
        [
            (
                _cell(item.get("key_id")),
                _cell(item.get("name")),
                _cell(item.get("owner_kind")),
                _cell(item.get("agent_id")),
                _cell(", ".join(item.get("allowed_models") or [])),
                _cell(item.get("expires_at")),
                "yes" if item.get("revoked") else "no",
            )
            for item in result.get("items") or []
        ],
    )
    return "\n".join([*lines, *_next_page(result)])


def render_models(outcome: Mapping[str, Any]) -> str:
    result = outcome["result"]
    lines = [
        f"Scope: {_cell(result['scope'])} {_cell(result['scope_id'])}",
        "Models it may use: " + _cell(", ".join(result["admitted_models"])),
        *(
            ["The Organization follows the catalog: it allows whatever the catalog serves."]
            if result["follows_catalog"]
            else []
        ),
        *(
            [
                "The Agent follows the catalog: it names no models of its own and may use "
                "whatever the Organization allows."
            ]
            if result.get("follows_organization")
            else []
        ),
        "Default model: "
        + _cell(result["default_model"])
        + (" (every Agent is locked to it)" if result["locked_to"] else ""),
    ]
    if not result["enrolled"]:
        lines.append("Not enrolled in the Gateway yet.")
    lines.append("")
    lines += _table(
        ("SCOPE", "POLICY", "MODELS", "DEFAULT"),
        [
            (
                _cell(row["principal"]["scope"]),
                _cell(policy["binding"]["policy_id"]),
                ("(the catalog)" if _organization(policy) else "(the Organization's)")
                if _follows(policy)
                else _cell(", ".join(policy["rules"]["allowed_models"])),
                _cell(policy["rules"].get("default_model")),
            )
            for row in result["configuration"]["rows"]
            if isinstance(row, dict)
            for policy in row.get("policies", [])
        ],
    )
    return "\n".join(lines)


def render_limits(outcome: Mapping[str, Any]) -> str:
    result = outcome["result"]
    lines = [f"Scope: {_cell(result['scope'])} {_cell(result['scope_id'])}", ""]
    lines += _table(
        ("SCOPE", "POLICY", "PERIOD", "CAP"),
        [
            (
                _cell(cap["scope"]),
                _cell(cap["policy_id"]),
                _cell(cap["period"]),
                nano_to_dollars(cap["ceiling_nano_usd"]),
            )
            for cap in result["caps"]
        ],
    )
    budgets = (result["alert_budgets"] or {}).get("rules", {}).get("budgets", [])
    lines.append("")
    if not budgets:
        lines.append("Alert budgets: none")
        return "\n".join(lines)
    lines += _table(
        ("PERIOD", "ALERT BUDGET", "ALERT AT"),
        [
            (
                _cell(item["period"]),
                nano_to_dollars(item["amount_nano_usd"]),
                ", ".join(f"{points / 100:g}%" for points in item["thresholds_basis_points"]),
            )
            for item in budgets
        ],
    )
    return "\n".join(lines)


def render_usage(outcome: Mapping[str, Any]) -> str:
    result = outcome["result"]
    items = result.get("items") or []
    lines = _table(
        ("REQUESTED", "REQUEST", "MODEL", "STATUS", "COST"),
        [
            (
                _cell(item.get("requested_at")),
                _cell(item.get("request_id")),
                _cell(item.get("model_id")),
                _cell(item.get("execution_status")),
                nano_to_dollars(item.get("customer_cost_nano_usd")),
            )
            for item in items
        ],
    )
    lines.append("")
    lines += _table(
        ("MODEL", "REQUESTS", "COST"),
        [
            (
                _cell(total["key"]),
                str(total["requests"]),
                nano_to_dollars(total["customer_cost_nano_usd"]),
            )
            for total in result.get("by_model") or []
        ],
    )
    cost = sum(item.get("customer_cost_nano_usd", 0) for item in items)
    cursor = result.get("next_cursor")
    # A page can be empty and still have more after it, so totals are final only at the end:
    # the last page, or for --since a page older than the window.
    label = "Total" if cursor is None else "Total so far"
    lines.append("")
    lines.append(f"{label}: {len(items)} settled requests, {nano_to_dollars(cost)}")
    evaluations = result.get("by_evaluation") or []
    if evaluations:
        spent = sum(total["customer_cost_nano_usd"] for total in evaluations)
        apart = (
            "Evaluations, apart, over every page read (not only the window)"
            if result.get("evaluations_windowed") is False
            else "Evaluations, apart"
        )
        lines.append(f"{apart}: {nano_to_dollars(spent)}")
    return "\n".join([*lines, *_next_page(result)])


def render_agent_month(outcome: Mapping[str, Any]) -> str:
    result = outcome["result"]
    lines = [
        f"Agent {_cell(result.get('agent_id'))}, {_cell(result.get('month'))} (UTC): "
        f"{_cell(result.get('requests'))} settled requests, "
        f"{nano_to_dollars(result.get('customer_cost_nano_usd'))}"
    ]
    if result.get("complete") is False:
        lines.append(
            "Partial: the Agent has more settled requests this month than one summary reads, "
            "so these totals leave some out. `usage agent` with --since and --until lists the "
            "month's requests."
        )
    for header, key, rows in (
        ("DAY", "day", result.get("by_day") or []),
        ("MODEL", "model_id", result.get("by_model") or []),
    ):
        lines.append("")
        lines += _table(
            (header, "REQUESTS", "COST"),
            [
                (
                    _cell(row.get(key)),
                    _cell(row.get("requests")),
                    nano_to_dollars(row.get("customer_cost_nano_usd")),
                )
                for row in rows
            ],
        )
    return "\n".join(lines)


def _next_page(result: Mapping[str, Any]) -> list[str]:
    cursor = result.get("next_cursor")
    return [] if cursor is None else ["", f"More: --cursor {_cell(cursor)}"]


def _cell(value: object) -> str:
    return "-" if value is None or value == "" else terminal_safe(str(value))
