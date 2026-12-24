"""`cayu cloud api-keys create|list|revoke`: a signed-in admin's Organization API keys.

An Organization API key is how CI, Compass and other automated callers reach Cayu Cloud
without a person signing in. Only a signed-in Organization admin manages them; Cloud refuses an
API key, whatever its scopes. `create` generates the key here, writes it to a new file only its
owner can read, and sends Cloud only the key's SHA-256 digest, so the key never leaves this
machine and is never printed. Cloud gives the key the scopes its purpose names (Cayu Cloud's
`docs/runbooks/api-keys.md`), or those `--scope` names; `--expires-at` optionally sets when it stops working.
`list` prints a table for a person and the JSON envelope with `--json`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import secrets
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from cayu.cli._cloud_releases import _when
from cayu.cli._cloud_settings import _cell, _table

if TYPE_CHECKING:
    from cayu.cli._cloud_api import CloudApiClient

#: The purposes Cayu Cloud accepts; Cloud maps each purpose to its scopes.
PURPOSES = ("verifier", "ci", "release", "developer")
_PATH = "/v1/organization/api-keys"
#: How every Organization API key begins; a login's token never does.
API_KEY_PREFIX = "cayu_"


#: What an Organization API key's expiry looks like, as Cloud takes it.
_EXPIRY_FORMAT = (
    "must be an ISO 8601 date, such as 2027-01-31 (through that day UTC), or a date-time with "
    "its offset, such as 2027-01-31T18:00:00Z"
)
_EXPIRY_RANGE = "must end before 9999-12-31 UTC"
#: Cloud's refusal of any expiry, from a release that reads expiries but doesn't set them yet.
_EXPIRY_HELD = (
    "This Cayu Cloud doesn't allow key expiries yet, so it created no key. Create the key "
    "without --expires-at, or once the installation runs a newer release."
)
#: An older Cloud's refusal of the unknown `expires_at` field.
_EXPIRY_UNSUPPORTED = (
    "This Cayu Cloud doesn't know key expiries, so it refused --expires-at and created no key. "
    "Create the key without --expires-at, or once the installation runs a newer release."
)


class ApiKeyFileError(ValueError):
    """The key file can't be written as a new private file."""


def add_api_keys_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    keys = commands.add_parser(
        "api-keys",
        help="Create, list or revoke the Organization's API keys (signed-in admins).",
        description=(
            "Manage the Organization's API keys, which CI and automated callers use. Needs a "
            "signed-in Organization admin (`cayu cloud login`); an API key can't manage keys."
        ),
    )
    actions = keys.add_subparsers(dest="api_keys_command", required=True)
    create = actions.add_parser(
        "create",
        help="Create a key and write it to a new private file.",
        description=(
            "Generate a new Organization API key, write it to --key-file (a new file only you "
            "can read) and give Cloud only its digest. The key is never printed."
        ),
    )
    create.add_argument(
        "--name", required=True, help="What holds the key, such as compass or github-actions."
    )
    use = create.add_mutually_exclusive_group(required=True)
    use.add_argument(
        "--purpose",
        choices=PURPOSES,
        help="Give the key the narrowest scopes that fit: verifier, ci, release or developer.",
    )
    use.add_argument(
        "--scope",
        action="append",
        # Sent as given: Cloud knows its scopes, and its refusal of another one names them.
        metavar="SCOPE",
        help=(
            "A scope to give the key instead of a purpose; repeat for more. read: read Agents, "
            "their events and logs. report: record what a verifier found. deploy: deploy "
            "Releases and stage candidates. operate: promote, roll back and change the live "
            "service. sandboxes: run an Agent's child sandboxes as the Agent does (name it with "
            "read, which waiting for a sandbox needs). developer: all of a developer's access, "
            "named alone. Cloud refuses a scope it doesn't know and names the ones it does."
        ),
    )
    create.add_argument(
        "--key-file",
        type=Path,
        required=True,
        help="Where to write the key; it must not exist yet, unless --retry.",
    )
    create.add_argument(
        "--expires-at",
        type=_expiry,
        help=(
            "When the key stops working: a date, such as 2027-01-31 (through that day UTC), or a "
            "date-time with its offset, such as 2027-01-31T18:00:00Z. Without it, the key works "
            "until it is revoked."
        ),
    )
    create.add_argument(
        "--retry",
        action="store_true",
        help=(
            "Send the key already in --key-file again, after a create whose answer was lost. "
            "Cloud answers the key it kept, or keeps it now."
        ),
    )
    listed = actions.add_parser(
        "list",
        help="List the Organization's keys.",
        description=(
            "List the Organization's API keys, revoked ones included, never the keys: each "
            "key's id, name, scopes, who issued it, when it was created, when it expires and "
            "was last used, and whether it is active, expired or revoked."
        ),
    )
    listed.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a table."
    )
    listed.set_defaults(_cloud_render=render_keys)
    revoke = actions.add_parser(
        "revoke",
        help="Stop one key working, at once.",
        description="Revoke one Organization API key; it stays listed as revoked.",
    )
    revoke.add_argument("key_id", help="The key's id (key_...), from `api-keys list`.")


def api_keys_command(arguments: argparse.Namespace, *, client: CloudApiClient) -> dict[str, Any]:
    action = arguments.api_keys_command
    if action == "list":
        return {"operation": "api-keys.list", "result": client.request("GET", _PATH)}
    if action == "revoke":
        key = client.request("DELETE", f"{_PATH}/{quote(arguments.key_id, safe='')}")
        return {"operation": "api-keys.revoke", "result": key}
    return {"operation": "api-keys.create", "result": _create(arguments, client=client)}


def render_keys(outcome: Mapping[str, Any]) -> str:
    """The keys as a table. A field an older Cloud doesn't send shows `-`; one it sends empty
    means the key never expires, or hasn't been used since Cloud recorded it."""

    items = outcome["result"].get("items") or []
    if not items:
        return "No API keys."
    now = _now()
    return "\n".join(
        _table(
            ("KEY", "NAME", "SCOPES", "ISSUED BY", "CREATED", "EXPIRES", "LAST USED", "STATE"),
            [
                (
                    _cell(item.get("id")),
                    _cell(item.get("name")),
                    _cell(", ".join(item.get("scopes") or []) or None),
                    _cell(item.get("issued_by")),
                    _when(item.get("created_at")),
                    _since_recorded(item, "expires_at", _when),
                    _since_recorded(item, "last_used_on", _cell),
                    _state(item, now=now),
                )
                for item in items
            ],
        )
    )


def _since_recorded(item: Mapping[str, Any], field: str, shown: Callable[[object], str]) -> str:
    """`never` for a field Cloud sends empty, `-` for one an older Cloud doesn't send."""

    if field not in item:
        return "-"
    return "never" if item[field] is None else shown(item[field])


def _now() -> datetime:
    """The clock a key's expiry is compared with."""

    return datetime.now(UTC)


def _state(item: Mapping[str, Any], *, now: datetime) -> str:
    """`revoked` before `expired`: a revoked key stays revoked whatever its expiry."""

    active = item.get("active")
    if active is None:
        return "-"
    if not active:
        return "revoked"
    expires_at = item.get("expires_at")
    if isinstance(expires_at, str):
        try:
            expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        except ValueError:
            return "active"
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=UTC)
        if expiry <= now:
            return "expired"
    return "active"


def _create(arguments: argparse.Namespace, *, client: CloudApiClient) -> dict[str, Any]:
    from cayu.cli._cloud_api import CloudApiError

    key_file = arguments.key_file.expanduser()
    if arguments.retry:
        token = _read_key_file(key_file)
    else:
        token = API_KEY_PREFIX + secrets.token_urlsafe(32)
        # Written first, so Cloud never keeps a key whose only copy was lost.
        _write_new_private_file(key_file, token)
    payload: dict[str, object] = {
        "name": arguments.name,
        "api_key_digest": hashlib.sha256(token.encode()).hexdigest(),
    }
    if arguments.scope:
        payload["scopes"] = sorted(set(arguments.scope))
    else:
        payload["purpose"] = arguments.purpose
    if arguments.expires_at is not None:
        payload["expires_at"] = arguments.expires_at
    kept = (
        f"The key file {key_file} is kept, because Cloud may have created the key. Run the same "
        "command with --retry to finish, or `cayu cloud api-keys list` to check."
    )
    try:
        key = client.request("POST", _PATH, payload=payload)
    except CloudApiError as exc:
        status = exc.status_code
        if exc.category == "api_request_rejected" and status is not None and status < 500:
            # Cloud answered that it refused the key, so it keeps none: a new file goes.
            if not arguments.retry:
                key_file.unlink(missing_ok=True)
            if exc.code == "api_key_expiry_held":
                raise CloudApiError(
                    exc.category, _EXPIRY_HELD, status_code=status, code=exc.code
                ) from exc
            if status == 422 and ("body.expires_at", "extra_forbidden") in exc.rejected_fields:
                raise CloudApiError(
                    "api_key_expiry_unsupported", _EXPIRY_UNSUPPORTED, status_code=status
                ) from exc
            raise
        # The answer was lost, unreadable or a server error, which may follow a kept key.
        raise CloudApiError(
            exc.category,
            f"{exc} {kept}",
            status_code=status,
            code=exc.code,
            transport_error=exc.transport_error,
            request=exc.request,
        ) from exc
    except KeyboardInterrupt:
        print(kept, file=sys.stderr)
        raise
    return {**key, "key_file": str(key_file)}


def _expiry(value: str) -> str:
    """`--expires-at` as Cloud reads it: a date, meaning through that UTC day, or a date-time
    with its offset, sent in the extended form checked here. Cloud also requires it to be in
    the future."""

    try:
        day = date.fromisoformat(value)
    except ValueError:
        pass
    else:
        if day == date.max:
            raise argparse.ArgumentTypeError(_EXPIRY_RANGE)
        return day.isoformat()
    try:
        instant = datetime.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(_EXPIRY_FORMAT) from None
    if instant.tzinfo is None:
        raise argparse.ArgumentTypeError(_EXPIRY_FORMAT)
    try:
        instant.astimezone(UTC)
    except OverflowError:
        raise argparse.ArgumentTypeError(_EXPIRY_RANGE) from None
    return instant.isoformat()


def _read_key_file(path: Path) -> str:
    try:
        token = path.read_text().strip()
    except OSError as exc:
        raise ApiKeyFileError(f"Could not read the key file {path}: {exc.strerror}.") from None
    if not token.startswith(API_KEY_PREFIX) or any(character.isspace() for character in token):
        raise ApiKeyFileError(f"The key file {path} holds no Cayu Cloud API key.")
    return token


def _write_new_private_file(path: Path, value: str) -> None:
    write_private_file(new_private_file(path), path, value)


def new_private_file(path: Path) -> int:
    """Create ``path`` as a new file only its owner can read, and open it for writing."""

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        return os.open(path, flags, 0o600)
    except FileExistsError:
        raise ApiKeyFileError(f"The key file {path} already exists; choose a new path.") from None
    except OSError as exc:
        raise ApiKeyFileError(f"Could not create the key file {path}: {exc.strerror}.") from None


def write_private_file(descriptor: int, path: Path, value: str) -> None:
    """Write ``value`` to the file `new_private_file` opened, removing it if that fails."""

    try:
        with os.fdopen(descriptor, "w") as destination:
            destination.write(value + "\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
