"""`cayu cloud gateway delegations`: an admin's grant of personal Gateway keys to a member.

A delegation says which personal keys one member may create for themselves: the models, the
Agents (or none, `allow_unbound`), the scopes and the latest expiry. It carries no money; a
key's spend is capped by its own limits and the Agent and Organization limits above it. Cloud
keeps each member's delegation as numbered revisions (`/v1/gateway/delegations/{member_id}`):

- `show` reads the member's current delegation and revision, with their current membership.
- `grant` publishes a new revision from a policy file; the first one replaces revision 0.
- `revoke` publishes the current restrictions again, turned off, which also retires the
  member's personal keys of that membership.

A delegation is bound to one membership (`membership_generation`, the member's
`membership_id` in `cayu cloud team members`): a member removed and invited again, or moved
to a role that holds no personal keys, no longer matches it, and Cloud refuses keys under it.
Every write names the revision it replaces (`--expected-revision`) and says where it acts
before it acts; afterwards the delegation is read again and compared. When Cloud's answer is
lost, the command reads it back and reports success only when the read shows the revision and
restrictions it sent, never sending the write again on its own.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_auth import CloudAuthError
from cayu.cli._cloud_gateway_amounts import (
    MAX_NANO_USD,
    lifetime_cap,
    nano_to_dollars,
    nano_to_usd,
)
from cayu.cli._cloud_settings import _cell
from cayu.cli._output import terminal_safe

DELEGATIONS = "/v1/gateway/delegations"
_MEMBERS = "/v1/organization/members"
_MEMBERS_PAGE = "100"
#: The most one personal key under a delegation may carry as its lifetime limit, which the
#: admin sets. Where the install enforces personal-key limits (`LIMITS_FLAG`), a delegation
#: without it allows no new personal keys; elsewhere it is optional.
MAXIMUM = "max_key_lifetime_limit_nano_usd"
#: The same maximum in a policy file as a USD string ("25.50"), converted exactly.
MAXIMUM_USD = "max_key_lifetime_limit_usd"
#: The most personal keys the member may hold active (not revoked, not expired) at once, which
#: the admin sets beside the maximum per key: both or neither, as for the maximum.
ACTIVE_KEYS = "max_active_keys"
_MAX_ACTIVE_KEYS = 256
#: The restrictions a delegation holds besides its membership and enabled state.
POLICY_FIELDS = (
    "allowed_models",
    "allowed_agents",
    "allow_unbound",
    "scopes",
    "expires_at",
    MAXIMUM,
    ACTIVE_KEYS,
)
#: What a policy file may give: the restrictions, with the maximum in nano-USD or USD.
_FILE_FIELDS = (*POLICY_FIELDS, MAXIMUM_USD)
# The admin's limits, absent (or null) where the install doesn't keep them.
_LIMITS = (MAXIMUM, ACTIVE_KEYS)
#: What a key or delegation may allow: inference and receipt reads.
KEY_SCOPES = ("inference", "receipts")
# Cloud's Gateway identifier (`contracts.Identifier`), for models and Agents alike.
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
_MAX_MODELS = 256
_MAX_AGENTS = 256
# The largest revision Cloud takes as `expected_revision`: a JSON-safe integer less one.
_MAX_REVISION = 2**53 - 2

#: The `/v1/me` flags the delegation commands read: whether the install offers personal keys,
#: and whether it enforces their limits (absent from a Cayu Cloud older than them).
PERSONAL_FLAG = "gateway_personal_keys_available"
LIMITS_FLAG = "gateway_personal_key_limits"
NO_LIMITS_WARNING = (
    "{install}, and this delegation names none, so nothing an admin set limits the "
    "member's personal keys: each key's own cap, where it has one, and the Agent and "
    "Organization caps are what bound their spend."
)
LIMITS_UNREAD = (
    "Whether this install enforces personal-key limits couldn't be read; where it "
    "does, a delegation without them allows no new personal keys. Nothing was changed; run the "
    "command again."
)
LIMITS_REQUIRED = (
    "This install enforces personal-key limits, so a delegation without them allows no new "
    "personal keys: give both {maximum_usd} (or {maximum}) and {active} in the policy file. "
    "Nothing was changed."
)
# Why a grant naming limits is refused where the install doesn't say they are on.
LIMITS_NOT_KEPT = (
    "This install doesn't keep delegation limits (its operator hasn't turned them on, or this "
    "Cayu Cloud is older than them), so nothing was changed. Grant it without both limits."
)
ADMIN_ONLY = (
    "Only an Organization admin signed in with `cayu cloud login` reads and changes members' "
    "delegations; an Organization API key can't. A member reads their own with "
    "`cayu cloud gateway keys allowance`."
)
# Why Cloud refused enabling a delegation (one 403 for all), from what a fresh read shows.
REFUSED_NOT_ADMIN = "only an Organization admin grants one, and you aren't one here"
REFUSED_MEMBERSHIP = (
    "the member's membership changed since it was read (they left, or left and joined again)"
)
REFUSED_ROLE = "the member's role ({role}) holds no personal keys; only developers and admins do"
REFUSED_REVOKE = (
    "Cayu Cloud refused turning it off without naming why (you read as an admin here, and it "
    "names the membership the delegation holds)"
)
REFUSED_OTHER = (
    "its expiry must be in the future and each Agent must be the Organization's and active "
    "(the member's membership and role, and your admin role, read as current)"
)
_PERSONAL_KEY_ROLES = frozenset({"admin", "developer"})


class DelegationError(CloudApiError):
    """A delegation command's own refusal or uncertain outcome, with what it read in
    `details` (the member, the revisions and the differences), for scripts to act on."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        details: Mapping[str, object],
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(category, message, code=code, status_code=status_code)
        self.details = dict(details)


def bare_forbidden(exc: CloudApiError) -> bool:
    """Cloud's 403 naming no reason of its own (no code, or `forbidden`)."""

    return exc.status_code == 403 and (exc.uncoded or exc.code == "forbidden")


def add_delegations_parser(areas: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    delegations = areas.add_parser(
        "delegations",
        help="Show, grant or revoke a member's personal-key delegation (admins).",
        description=(
            "Manage which personal Gateway keys a member may create: the models, Agents, "
            "scopes and latest expiry an Organization admin allows them. A delegation carries "
            "no money; each key's own limits cap its spend."
        ),
    )
    actions = delegations.add_subparsers(dest="gateway_delegations_command", required=True)
    show = actions.add_parser(
        "show",
        help="Show a member's delegation, its revision and their membership.",
        description=(
            "Read a member's current delegation and revision (0 when they have none), with "
            "their current membership, and whether the delegation is in force."
        ),
    )
    _add_user_argument(show)
    show.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of text."
    )
    show.set_defaults(_cloud_render=render_delegation)

    grant = actions.add_parser(
        "grant",
        help="Publish a member's delegation from a policy file.",
        description=(
            "Publish the next revision of a member's delegation from a JSON policy file with "
            f'{", ".join(POLICY_FIELDS)} (or {MAXIMUM_USD}, a USD string such as "25.50"). '
            "--expected-revision is the revision it replaces, as "
            "`delegations show` printed it (0 for a member's first). The delegation is bound "
            "to the member's current membership and read back after it is published."
        ),
    )
    _add_user_argument(grant)
    grant.add_argument(
        "--file",
        dest="policy_file",
        type=Path,
        required=True,
        help="A JSON policy file: allowed_models, allowed_agents (Agent ids), allow_unbound, "
        "scopes, expires_at (a time with its offset), and the two limits, both or neither, "
        f"with no default: {MAXIMUM_USD} (a USD string) or {MAXIMUM}, and {ACTIVE_KEYS} (1 to "
        "256). An install whose operator turned the limits on requires them.",
    )
    _add_revision_argument(grant)
    grant.add_argument(
        "--membership-id",
        help="The membership `team members` listed; refused when the member's has changed.",
    )

    revoke = actions.add_parser(
        "revoke",
        help="Turn a member's delegation off; their personal keys stop working.",
        description=(
            "Publish the member's current delegation again, turned off, keeping its "
            "restrictions. Cloud retires the member's personal keys of that membership at once. "
            "--expected-revision is the revision `delegations show` printed."
        ),
    )
    _add_user_argument(revoke)
    _add_revision_argument(revoke)


def _add_user_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--user",
        required=True,
        help="The member: their user id or email, as `cayu cloud team members` lists them.",
    )


def _add_revision_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--expected-revision",
        type=_revision,
        required=True,
        help="The delegation revision this replaces, from `delegations show`.",
    )


def _revision(value: str) -> int:
    if not value.isdecimal() or int(value) > _MAX_REVISION:
        raise argparse.ArgumentTypeError("must be a whole number, such as 0 for a first grant")
    return int(value)


def delegations_command(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    action = arguments.gateway_delegations_command
    if action == "show":
        return _show(arguments, client)
    if action == "grant":
        return _grant(arguments, client)
    return _revoke(arguments, client)


# Reads


def _show(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    identity = CloudIdentity(client)
    member, _, grant = _member_and_delegation(client, arguments.user, identity)
    return _described(member, grant, identity, strict=True)


def _member_and_delegation(
    client: CloudApiClient, selector: str, identity: CloudIdentity
) -> tuple[dict[str, Any] | None, str, dict[str, Any] | None]:
    """The member ``selector`` names (by user id or email), their user id and delegation. It is
    also read as the user id of one who has left (an OIDC user id may hold "@"): their
    delegation when no member answers to it, `member_ambiguous` when a member answers to it by
    email and such a delegation exists too, or `member_not_found` when neither does."""

    member = _find_member(client, selector)
    if member is not None and member["user_id"] == selector:
        return member, selector, _read(client, selector)
    try:
        grant = _read(client, selector)
    except CloudApiError as exc:
        # A 404 here is no such delegation unless the install serves no delegations at all,
        # which Cloud's own answer about the install says (`_explained`).
        if exc.status_code != 404 or identity.flag_state(PERSONAL_FLAG) != "on":
            raise
        grant = None
    if member is not None:
        if grant is not None:
            raise DelegationError(
                "member_ambiguous",
                f"{terminal_safe(selector)} is the email of member "
                f"{terminal_safe(member['user_id'])} and the user id of a delegation held by "
                "someone no longer a member; name the current member by user id "
                "(`cayu cloud team members`).",
                details={"user_ids": sorted({member["user_id"], selector})},
            )
        return member, member["user_id"], _read(client, member["user_id"])
    if grant is None:
        raise _not_found(selector)
    return None, selector, grant


class CloudIdentity:
    """Cloud's `/v1/me` answer for one command: read at most once, and only when something asks.
    A failed read raises each time it is asked."""

    def __init__(self, client: CloudApiClient) -> None:
        self._client = client
        self._answer: dict[str, Any] | None = None
        self._error: CloudApiError | CloudAuthError | None = None

    def answer(self) -> dict[str, Any]:
        if self._answer is None and self._error is None:
            try:
                self._answer = self._client.request("GET", "/v1/me")
            except (CloudApiError, CloudAuthError) as exc:
                self._error = exc
        if self._error is not None:
            raise self._error
        assert self._answer is not None
        return self._answer

    def flag_state(self, name: str) -> str:
        """Flag ``name`` as `on`, `off`, `absent` (an older Cloud doesn't send it) or `unread`
        (reading Cloud failed). An ended sign-in raises, for the command's sign-in handling."""

        try:
            value = self.answer().get(name)
        except CloudApiError:
            return "unread"
        if not isinstance(value, bool):
            return "absent"
        return "on" if value else "off"


def _described(
    member: Mapping[str, Any] | None,
    grant: Mapping[str, Any] | None,
    identity: CloudIdentity,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """The member, delegation, revision and state, and for a delegation holding limits whether
    the install enforces them (`limits_enforced`: null when that couldn't be read). Only `show`
    is ``strict``: a result after a write, or an error's details, never fails for reading the
    install (`_state`)."""

    revision = 0 if grant is None else grant["revision"]
    described = {
        "member": _member_summary(member),
        "delegation": None if grant is None else dict(grant),
        "revision": revision,
        "state": _state(member, grant, identity, strict=strict),
    }
    if grant is not None and (MAXIMUM in grant or ACTIVE_KEYS in grant):
        # Stored limits bind only where the install enforces them, which its operator can change.
        try:
            flag = identity.flag_state(LIMITS_FLAG)
        except CloudAuthError:
            if strict:
                raise
            flag = "unread"
        described["limits_enforced"] = {"on": True, "unread": None}.get(flag, False)
    return described


def _state(
    member: Mapping[str, Any] | None,
    grant: Mapping[str, Any] | None,
    identity: CloudIdentity,
    *,
    strict: bool = False,
) -> str:
    """Whether the delegation lets the member create keys, as far as this read shows: `none`,
    `disabled`, `expired`, `stale` (another membership's), `member_absent`, `role_ineligible`
    (the member's role holds no personal keys), `no_maximum` (where the install enforces
    personal-key limits, it names none), `limits_unknown` (it names none, and whether the
    install enforces them couldn't be read) or `active`. Cloud decides at each key's issue and
    use; this is what to fix first. ``strict``: an ended sign-in while asking the install
    raises; otherwise (a result after a write) it reads as `limits_unknown`."""

    if grant is None:
        return "none"
    if grant.get("enabled") is not True:
        return "disabled"
    if _expired(grant.get("expires_at")):
        return "expired"
    if member is None or member.get("status") != "active":
        return "member_absent"
    if member.get("membership_id") != grant.get("membership_generation"):
        return "stale"
    if _eligible(member) is False:
        return "role_ineligible"
    # The install is asked only about an active delegation missing a limit.
    if MAXIMUM in grant and ACTIVE_KEYS in grant:
        return "active"
    try:
        state = identity.flag_state(LIMITS_FLAG)
    except CloudAuthError:
        if strict:
            raise
        state = "unread"
    return {"on": "no_maximum", "unread": "limits_unknown"}.get(state, "active")


def _expired(value: object) -> bool:
    try:
        return datetime.fromisoformat(str(value)) <= datetime.now(UTC)
    except (TypeError, ValueError):
        # Unreadable, or without an offset: never taken as in force.
        return True


def _read(client: CloudApiClient, member_id: str) -> dict[str, Any] | None:
    answer = _admin_read(client, _path(member_id))
    grant = answer.get("delegation")
    if grant is None:
        return None
    if (
        not isinstance(grant, dict)
        or grant.get("member_id") != member_id
        or type(grant.get("revision")) is not int
        or grant["revision"] < 1
    ):
        raise CloudApiError("api_response_invalid", "Cayu Cloud answered another delegation.")
    return without_null_limits(grant)


def without_null_limits(grant: Mapping[str, Any]) -> dict[str, Any]:
    """``grant`` with a limit Cloud answered as null left out: null names no limit, as absent
    does, so it is never shown, compared or sent back as one."""

    return {name: value for name, value in grant.items() if not (name in _LIMITS and value is None)}


def _admin_read(
    client: CloudApiClient, path: str, query: Mapping[str, str] | None = None
) -> dict[str, Any]:
    try:
        return client.request("GET", path, query=query)
    except CloudApiError as exc:
        if bare_forbidden(exc):
            raise DelegationError(
                "organization_admin_required",
                ADMIN_ONLY,
                code=exc.code,
                status_code=403,
                details={},
            ) from None
        raise


def _path(member_id: str) -> str:
    return f"{DELEGATIONS}/{quote(member_id, safe='')}"


def _member(client: CloudApiClient, selector: str) -> dict[str, Any]:
    member = _find_member(client, selector)
    if member is None:
        raise _not_found(selector)
    return member


def _find_member(client: CloudApiClient, selector: str) -> dict[str, Any] | None:
    """The one member whose user id or email (in any case) is ``selector``, read from every page
    of the Organization's members; None when no one is, refused when more than one is."""

    wanted = selector.casefold()
    found: dict[str, dict[str, Any]] = {}
    query: dict[str, str] = {"limit": _MEMBERS_PAGE}
    seen: set[str] = set()
    while True:
        page = _admin_read(client, _MEMBERS, query)
        items, cursor = page.get("items"), page.get("next_cursor")
        if not isinstance(items, list) or not (cursor is None or isinstance(cursor, str)):
            raise CloudApiError("api_response_invalid", "Cayu Cloud answered invalid members.")
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("user_id"), str):
                raise CloudApiError("api_response_invalid", "Cayu Cloud answered invalid members.")
            email = item.get("email")
            if item["user_id"] == selector or (
                isinstance(email, str) and email.casefold() == wanted
            ):
                found[item["user_id"]] = item
        if cursor is None:
            break
        if cursor in seen:
            raise CloudApiError("api_response_invalid", "Cloud's member pages repeat a cursor.")
        seen.add(cursor)
        query = {"limit": _MEMBERS_PAGE, "cursor": cursor}
    if len(found) > 1:
        raise DelegationError(
            "member_ambiguous",
            f"{len(found)} members answer to {terminal_safe(selector)}; name one by user id "
            "(`cayu cloud team members`).",
            details={"user_ids": sorted(found)},
        )
    return next(iter(found.values()), None)


def _not_found(selector: str) -> DelegationError:
    return DelegationError(
        "member_not_found",
        f"No member of the Organization answers to {terminal_safe(selector)}; "
        "`cayu cloud team members` lists them.",
        details={"user": selector},
    )


def _member_summary(member: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if member is None:
        return None
    return {
        name: member.get(name)
        for name in ("user_id", "email", "name", "role", "roles", "status", "membership_id")
    }


# Writes


def _grant(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    restrictions = read_policy_file(arguments.policy_file)
    member = _member(client, arguments.user)
    user_id = member["user_id"]
    membership = member.get("membership_id")
    if member.get("status") != "active" or not isinstance(membership, str) or not membership:
        raise DelegationError(
            "member_not_eligible",
            f"Member {terminal_safe(user_id)} has no active membership to bind a delegation "
            f"to (status {terminal_safe(str(member.get('status')))}); on an install with company "
            "logins, they connect theirs first. Nothing was changed.",
            details={"member": _member_summary(member)},
        )
    if arguments.membership_id is not None and arguments.membership_id != membership:
        raise DelegationError(
            "membership_changed",
            f"Member {terminal_safe(user_id)}'s membership is now {terminal_safe(membership)}, "
            f"not {terminal_safe(arguments.membership_id)}: they left and joined again since it "
            "was listed. Nothing was changed; decide again from `delegations show`.",
            details={"member": _member_summary(member)},
        )
    identity = CloudIdentity(client)
    state = identity.flag_state(LIMITS_FLAG)
    limited = MAXIMUM in restrictions
    refusal = None
    if limited and state in {"off", "absent"}:
        refusal = ("delegation_limits_not_kept", LIMITS_NOT_KEPT)
    elif not limited and state == "on":
        refusal = (
            "delegation_limits_required",
            LIMITS_REQUIRED.format(maximum_usd=MAXIMUM_USD, maximum=MAXIMUM, active=ACTIVE_KEYS),
        )
    elif not limited and state == "unread":
        refusal = ("delegation_limits_unknown", LIMITS_UNREAD)
    if refusal is not None:
        raise DelegationError(*refusal, details={"member": _member_summary(member)})
    current = _read(client, user_id)
    wanted = {"membership_generation": membership, "enabled": True, **restrictions}
    _require_expected(arguments.expected_revision, member, current, wanted, identity)
    result = _publish(
        client, member, user_id, arguments.expected_revision, wanted, identity, action="grant"
    )
    if MAXIMUM not in wanted:
        # Only once Cloud has taken it: a grant it refused set nothing to warn about.
        install = (
            "this install doesn't enforce personal-key limits"
            if state == "off"
            else "this Cayu Cloud doesn't report personal-key limits"
        )
        warning = NO_LIMITS_WARNING.format(install=install)
        print(f"cayu cloud: {warning}", file=sys.stderr)
        result["warnings"] = [warning]
    return result


def _revoke(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    # A member who has left can still have their delegation turned off, by user id.
    identity = CloudIdentity(client)
    member, user_id, current = _member_and_delegation(client, arguments.user, identity)
    if current is None:
        _require_expected(arguments.expected_revision, member, current, None, identity)
        return {**_described(member, None, identity), "changed": False}
    wanted = {**_restrictions(current), "enabled": False}
    _require_expected(arguments.expected_revision, member, current, wanted, identity)
    if current.get("enabled") is not True:
        # Already what the command asks for: say so rather than publish it again.
        return {**_described(member, current, identity), "changed": False}
    # Cloud keeps no limits on a delegation turned off; models, Agents, scopes and expiry stay.
    wanted = {name: value for name, value in wanted.items() if name not in _LIMITS}
    return _publish(
        client, member, user_id, arguments.expected_revision, wanted, identity, action="revoke"
    )


def _restrictions(grant: Mapping[str, Any]) -> dict[str, Any]:
    """The delegation's restrictions as it holds them."""

    names = ("membership_generation", "enabled", *POLICY_FIELDS)
    return {name: grant[name] for name in names if name in grant}


def _require_expected(
    expected: int,
    member: Mapping[str, Any] | None,
    current: Mapping[str, Any] | None,
    wanted: Mapping[str, Any] | None,
    identity: CloudIdentity,
) -> None:
    """Refuse before writing when the delegation isn't at the revision the decision was made
    on, saying what it is now and how it differs from what would be published."""

    revision = 0 if current is None else current["revision"]
    if revision == expected:
        return
    raise _conflict(member, current, wanted, identity, expected=expected, published=False)


def _conflict(
    member: Mapping[str, Any] | None,
    current: Mapping[str, Any] | None,
    wanted: Mapping[str, Any] | None,
    identity: CloudIdentity,
    *,
    expected: int,
    published: bool,
) -> DelegationError:
    revision = 0 if current is None else current["revision"]
    differences = _differences(current, wanted)
    changed = ", ".join(differences) or "nothing else"
    before = "Cayu Cloud refused the change: the" if published else "The"
    return DelegationError(
        "delegation_conflict",
        f"{before} delegation is at revision {revision}, not {expected}, so it changed since "
        f"that decision and nothing was changed. It differs from this change in: {changed}. "
        f"Read it with `delegations show`, then decide again with --expected-revision "
        f"{revision}.",
        code="delegation_conflict",
        status_code=409,
        details={
            **_described(member, current, identity),
            "expected_revision": expected,
            "differences": differences,
        },
    )


def _differences(current: Mapping[str, Any] | None, wanted: Mapping[str, Any] | None) -> list[str]:
    if wanted is None or current is None:
        return [] if wanted is current else ["delegation"]
    changed = [name for name, value in wanted.items() if not _same(name, current.get(name), value)]
    # A limit the delegation holds that the change leaves out is a difference too.
    return changed + [name for name in _LIMITS if name in current and name not in wanted]


def _same(name: str, current: object, wanted: object) -> bool:
    if name == "expires_at":
        try:
            return datetime.fromisoformat(str(current)) == datetime.fromisoformat(str(wanted))
        except ValueError:
            return False
    if isinstance(current, list) and isinstance(wanted, list):
        return sorted(map(str, current)) == sorted(map(str, wanted))
    return current == wanted


def _publish(
    client: CloudApiClient,
    member: Mapping[str, Any] | None,
    member_id: str,
    expected: int,
    wanted: Mapping[str, Any],
    identity: CloudIdentity,
    *,
    action: str,
) -> dict[str, Any]:
    _announce(action, member, member_id, expected, wanted)
    payload = {"expected_revision": expected, **wanted}
    try:
        answer = client.request("PUT", _path(member_id), payload=payload)
    except CloudApiError as exc:
        if exc.code == "delegation_conflict":
            current = _read(client, member_id)
            raise _conflict(
                member, current, wanted, identity, expected=expected, published=True
            ) from None
        if bare_forbidden(exc):
            raise _refused(client, exc, member_id, expected, wanted) from None
        if cloud_refused(exc):
            raise
        # Cloud may have published it: only a read showing exactly this revision says so.
        return _read_back(client, member, member_id, expected, wanted, identity, action, exc)
    publication = answer.get("publication")
    try:
        after = _read(client, member_id)
    except (CloudApiError, CloudAuthError) as exc:
        raise DelegationError(
            "delegation_unverified",
            f"Cayu Cloud acknowledged the {action} as revision {expected + 1}, but reading it "
            f"back failed ({exc}), so what is in force now wasn't checked: the {action} has "
            f"most likely taken effect. {_check_again(exc)}",
            details={
                "member": _member_summary(member),
                "expected_revision": expected,
                "acknowledged": True,
                "publication": publication,
            },
        ) from None
    if not _published(after, expected, wanted):
        raise DelegationError(
            "delegation_changed",
            f"Cayu Cloud published revision {expected + 1}, but reading it back shows "
            f"{_seen(after)}: it changed again since. Read it with `delegations show` before "
            "deciding again.",
            details=_described(member, after, identity) | {"publication": publication},
        )
    return _verified(member, after, identity, action, publication=publication)


def _verified(
    member: Mapping[str, Any] | None,
    after: Mapping[str, Any] | None,
    identity: CloudIdentity,
    action: str,
    **outcome: object,
) -> dict[str, Any]:
    """A write read back as published."""

    return {
        **_described(member, after, identity),
        "action": action,
        "changed": True,
        "verified": True,
        **outcome,
    }


def _refused(
    client: CloudApiClient,
    exc: CloudApiError,
    member_id: str,
    expected: int,
    wanted: Mapping[str, Any],
) -> DelegationError:
    # Cloud's `forbidden` names no reason, so a fresh read says which check failed.
    reason = _refusal_reason(client, member_id, wanted)
    return DelegationError(
        "delegation_refused",
        f"Cayu Cloud refused the delegation, and nothing was changed: "
        f"{reason}. Read the member again with "
        f"`cayu cloud gateway delegations show --user {terminal_safe(member_id)}`.",
        code=exc.code,
        status_code=403,
        details={"member_id": member_id, "expected_revision": expected},
    )


def _refusal_reason(client: CloudApiClient, member_id: str, wanted: Mapping[str, Any]) -> str:
    """Why Cloud answered its one 403, as a fresh read of the caller and the member shows it
    first; all the reasons when that read fails."""

    every = "; or ".join((REFUSED_NOT_ADMIN, REFUSED_MEMBERSHIP, REFUSED_OTHER))
    try:
        # Fresh reads: what changed is what this answers, so nothing earlier is reused.
        caller = client.request("GET", "/v1/me")
    except (CloudApiError, CloudAuthError):
        return every
    if caller.get("role") != "admin":
        return REFUSED_NOT_ADMIN
    if wanted["enabled"] is not True:
        # Turning a delegation off needs no membership or role: only an admin.
        return REFUSED_REVOKE
    try:
        member = _find_member(client, member_id)
    except (CloudApiError, CloudAuthError):
        return every
    if (
        member is None
        or member.get("status") != "active"
        or member.get("membership_id") != wanted["membership_generation"]
    ):
        return REFUSED_MEMBERSHIP
    if _eligible(member) is False:
        roles = ", ".join(sorted(_roles(member) or [])) or "none"
        return REFUSED_ROLE.format(role=terminal_safe(roles))
    return REFUSED_OTHER


def _roles(member: Mapping[str, Any]) -> list[str] | None:
    """The member's roles as the listing gives them (`roles`, else its one `role`), or None."""

    roles, role = member.get("roles"), member.get("role")
    listed = _strings(roles)
    if not listed and isinstance(role, str):
        return [role]
    # An empty list with no `role` beside it names no role: none that holds keys.
    return listed if isinstance(roles, list) else None


def _eligible(member: Mapping[str, Any]) -> bool | None:
    """Whether the member's role holds personal keys, or None when the listing doesn't say."""

    roles = _roles(member)
    return None if roles is None else bool(set(roles) & _PERSONAL_KEY_ROLES)


def _strings(value: object) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _read_back(
    client: CloudApiClient,
    member: Mapping[str, Any] | None,
    member_id: str,
    expected: int,
    wanted: Mapping[str, Any],
    identity: CloudIdentity,
    action: str,
    failure: CloudApiError,
) -> dict[str, Any]:
    try:
        after = _read(client, member_id)
    except (CloudApiError, CloudAuthError) as exc:
        after, read, unread = None, False, exc
    else:
        read, unread = True, None
    if read and _published(after, expected, wanted):
        return _verified(member, after, identity, action, publication=None, answer_lost=True)
    seen = _seen(after) if read else "nothing (reading it failed too)"
    raise DelegationError(
        "delegation_outcome_unknown",
        f"{failure} Cayu Cloud's answer to the {action} was lost, and reading the delegation "
        f"back shows {seen}, not revision {expected + 1} as sent, so whether it was published "
        f"isn't known; it may still be. It wasn't sent again. {_check_again(unread)}",
        details={
            **(
                _described(member, after, identity) if read else {"member": _member_summary(member)}
            ),
            "expected_revision": expected,
            "read_back": read,
        },
    )


def _check_again(failure: Exception | None) -> str:
    """What to do after a write whose outcome this command couldn't read: check the revision
    first, after signing in again when the sign-in is what ended."""

    sign_in = (
        "Sign in again (`cayu cloud login`), then run"
        if isinstance(failure, CloudAuthError)
        else "Run"
    )
    return (
        f"{sign_in} `cayu cloud gateway delegations show` and check the revision before "
        "acting again; don't send it again."
    )


def cloud_refused(exc: CloudApiError) -> bool:
    """Whether Cloud answered with a refusal (a 4xx), so it wrote nothing."""

    status = exc.status_code
    return exc.category == "api_request_rejected" and status is not None and status < 500


def _published(after: Mapping[str, Any] | None, expected: int, wanted: Mapping[str, Any]) -> bool:
    return (
        after is not None
        and after.get("revision") == expected + 1
        and not _differences(after, wanted)
    )


def _seen(grant: Mapping[str, Any] | None) -> str:
    return "no delegation" if grant is None else f"revision {grant['revision']}"


def _announce(
    action: str,
    member: Mapping[str, Any] | None,
    member_id: str,
    expected: int,
    wanted: Mapping[str, Any],
) -> None:
    """Say what the write does, on standard error, before it is sent."""

    who = terminal_safe(member_id)
    if member is not None and isinstance(member.get("email"), str):
        who = f"{terminal_safe(member['email'])} ({who})"
    membership = terminal_safe(str(wanted.get("membership_generation")))
    if action == "revoke":
        what = "turning off their delegation and retiring their personal keys"
    else:
        agents = ", ".join(wanted["allowed_agents"]) or "none"
        what = (
            f"models {', '.join(wanted['allowed_models'])}; Agents {agents}; keys without an "
            f"Agent {'allowed' if wanted['allow_unbound'] else 'refused'}; scopes "
            f"{', '.join(wanted['scopes'])}; until {wanted['expires_at']}; "
            + (
                f"at most {nano_to_dollars(wanted[MAXIMUM])} per key and {wanted[ACTIVE_KEYS]} "
                "active keys"
                if MAXIMUM in wanted
                else "no admin limit on its keys"
            )
        )
    print(
        f"cayu cloud: {action} for {who}, membership {membership}, revision {expected} -> "
        f"{expected + 1}: {terminal_safe(what)}",
        file=sys.stderr,
    )


# The policy file


def read_policy_file(path: Path) -> dict[str, Any]:
    """The restrictions a policy file gives, checked as Cloud checks them, so a file Cloud
    would refuse is refused before anything is read or sent."""

    try:
        raw = json.loads(path.expanduser().read_text())
    except OSError as exc:
        raise _invalid(f"Could not read the policy file {path}: {exc.strerror}.") from None
    except ValueError:
        raise _invalid(f"The policy file {path} isn't JSON.") from None
    if not isinstance(raw, dict):
        raise _invalid("The policy file must be a JSON object.")
    unknown = sorted(set(raw) - set(_FILE_FIELDS))
    if unknown:
        raise _invalid(
            f"The policy file has fields it may not set: {', '.join(unknown)}. It gives only "
            f"{', '.join(_FILE_FIELDS)}; the command sets the member, membership, revision "
            "and enabled."
        )
    missing = [
        name for name in ("allowed_models", "allow_unbound", "expires_at") if name not in raw
    ]
    if missing:
        raise _invalid(f"The policy file needs {', '.join(missing)}.")
    models = _identifiers(raw["allowed_models"], "allowed_models", least=1, most=_MAX_MODELS)
    agents = _identifiers(
        raw.get("allowed_agents", []), "allowed_agents", least=0, most=_MAX_AGENTS
    )
    unbound = raw["allow_unbound"]
    if type(unbound) is not bool:
        raise _invalid("allow_unbound must be true or false.")
    scopes = raw.get("scopes", ["inference"])
    if (
        not isinstance(scopes, list)
        or not scopes
        or any(scope not in KEY_SCOPES for scope in scopes)
        or len(set(scopes)) != len(scopes)
    ):
        raise _invalid("scopes must list inference, receipts or both, once each.")
    if not agents and not unbound:
        raise _invalid(
            "The delegation allows no keys: name Agents in allowed_agents, or set allow_unbound "
            "to allow keys without an Agent."
        )
    return {
        "allowed_models": models,
        "allowed_agents": agents,
        "allow_unbound": unbound,
        "scopes": scopes,
        "expires_at": _future(raw["expires_at"]),
        **_limits(raw),
    }


def _limits(raw: Mapping[str, Any]) -> dict[str, int]:
    """The admin's two limits on the member's personal keys: both, or neither (an install whose
    operator hasn't turned them on takes none). One without the other is refused."""

    # A null names no limit, as in Cloud's answers (`without_null_limits`).
    raw = {name: value for name, value in raw.items() if value is not None}
    has_maximum = MAXIMUM in raw or MAXIMUM_USD in raw
    has_active = ACTIVE_KEYS in raw
    if not has_maximum and not has_active:
        return {}
    if has_maximum != has_active:
        raise _invalid(
            f"The policy file gives one of the two limits but not the other: give both the "
            f'maximum per key ({MAXIMUM_USD} such as "25.50", or {MAXIMUM}) and '
            f"{ACTIVE_KEYS}, or neither. There is no default."
        )
    return {MAXIMUM: _maximum(raw), ACTIVE_KEYS: _active_keys(raw)}


def _active_keys(raw: Mapping[str, Any]) -> int:
    value = raw.get(ACTIVE_KEYS)
    if type(value) is not int or not 1 <= value <= _MAX_ACTIVE_KEYS:
        raise _invalid(f"{ACTIVE_KEYS} must be a whole number from 1 to {_MAX_ACTIVE_KEYS}.")
    return value


def _maximum(raw: Mapping[str, Any]) -> int:
    """The admin's maximum per key, required: in nano-USD as a whole number, or in USD as a
    string converted exactly (a JSON number in USD could carry float error)."""

    if MAXIMUM in raw and MAXIMUM_USD in raw:
        raise _invalid(f"Give {MAXIMUM} or {MAXIMUM_USD}, not both.")
    if MAXIMUM_USD in raw:
        value = raw[MAXIMUM_USD]
        if isinstance(value, str):
            with contextlib.suppress(argparse.ArgumentTypeError):
                return lifetime_cap(value)
        raise _invalid(
            f'{MAXIMUM_USD} must be a USD string such as "25.50", more than zero and at most '
            f"{nano_to_usd(MAX_NANO_USD)}."
        )
    amount = raw[MAXIMUM]
    if type(amount) is not int or not 1 <= amount <= MAX_NANO_USD:
        raise _invalid(
            f"{MAXIMUM} must be a whole number of nano-USD, more than zero and at most "
            f"{MAX_NANO_USD}."
        )
    return amount


def _identifiers(value: object, name: str, *, least: int, most: int) -> list[str]:
    if not isinstance(value, list) or not least <= len(value) <= most:
        raise _invalid(f"{name} must list {least} to {most} ids.")
    ids = [item for item in value if isinstance(item, str) and _IDENTIFIER.fullmatch(item)]
    if len(ids) != len(value):
        raise _invalid(f"Each of {name} must be an id of 1 to 128 letters, digits and _ . : / -.")
    if len(set(ids)) != len(ids):
        raise _invalid(f"{name} names an id twice.")
    return ids


def _future(value: object) -> str:
    from cayu.cli._cloud_gateway import instant

    try:
        at = instant(value if isinstance(value, str) else "")
    except argparse.ArgumentTypeError:
        raise _invalid(
            "expires_at must be a time with its offset, such as 2027-01-31T00:00:00Z."
        ) from None
    if at <= datetime.now(UTC):
        raise _invalid("expires_at is in the past; a delegation must end in the future.")
    return at.isoformat().replace("+00:00", "Z")


def _invalid(message: str) -> DelegationError:
    return DelegationError("invalid_input", message, details={})


# Text output


def render_delegation(outcome: Mapping[str, Any]) -> str:
    result = outcome["result"]
    member = result.get("member") or {}
    grant = result.get("delegation")
    lines = [
        f"Member: {_cell(member.get('email'))} ({_cell(member.get('user_id'))}), "
        f"{_cell(member.get('role'))}, {_cell(member.get('status'))}",
        f"Membership: {_cell(member.get('membership_id'))}",
        f"Delegation: {_STATES.get(result['state'], result['state'])}",
        f"Revision: {result['revision']} (pass --expected-revision {result['revision']} to "
        "change it)",
    ]
    if grant is not None:
        stored = {
            True: "",
            False: " (stored; this install doesn't enforce it)",
            None: " (stored; whether this install enforces it couldn't be read)",
        }.get(result.get("limits_enforced"), "")
        lines += [
            f"Bound to membership: {_cell(grant.get('membership_generation'))}",
            f"Models: {_cell(', '.join(grant.get('allowed_models') or []))}",
            f"Agents: {_cell(', '.join(grant.get('allowed_agents') or []))}",
            f"Keys without an Agent: {'allowed' if grant.get('allow_unbound') else 'refused'}",
            f"Scopes: {_cell(', '.join(grant.get('scopes') or []))}",
            f"Until: {_cell(grant.get('expires_at'))}",
            "Most per key: "
            + (
                nano_to_dollars(grant[MAXIMUM]) + stored if MAXIMUM in grant else "no admin maximum"
            ),
            "Most active keys: "
            + (_cell(grant[ACTIVE_KEYS]) + stored if ACTIVE_KEYS in grant else "no admin limit"),
        ]
    return "\n".join(lines)


_STATES = {
    "active": "in force",
    "disabled": "turned off",
    "stale": "names an earlier membership; grant it again for the current one",
    "member_absent": "the member has no active membership",
    "role_ineligible": "the member's role holds no personal keys; only developers and admins do",
    "limits_unknown": (
        "names no maximum per key or no active-key limit, and whether this install requires "
        "them couldn't be read"
    ),
    "no_maximum": (
        "names no maximum per key or no active-key limit, which this install requires: no new "
        "personal key is made under it until an admin grants it again with both"
    ),
}
