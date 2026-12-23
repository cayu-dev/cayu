"""`cayu keys`: make a public authority alias keyring or a human review key, and compare
a keyring with a store.

Nothing generates these keys implicitly. ``cayu new`` leaves them unset, because a
store that has used a keyring keeps requiring it, so ``cayu keys generate`` is the
explicit step a project takes when it needs one. ``cayu keys generate --review-key``
makes a ``CAYU_HUMAN_REVIEW_KEY`` instead, which binds no store. ``cayu keys status`` says whether
the project's local database requires a keyring and whether the environment's matches.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import SecretStr

from cayu.approvals.review import HUMAN_REVIEW_KEY_ENV
from cayu.runtime.public_authority import (
    PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID_ENV,
    PUBLIC_AUTHORITY_ALIAS_KEYS_ENV,
)

if TYPE_CHECKING:
    from cayu.runtime.public_authority import PublicAuthorityAliasKeyring

_KEY_BYTES = 32
_DEFAULT_KEY_ID = "primary"
_DEFINITION = re.compile(
    r"\s*(?P<export>export\s+)?(?P<quote>'?)(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?P=quote)\s*=\s*(?P<value>.*)"
)


def add_keys_parser(subparsers: Any) -> None:
    group = subparsers.add_parser(
        "keys",
        help="Generate and check keys that Cayu reads from the environment.",
        description=(
            "Generate keys that Cayu reads from the environment, and check them against "
            "the project's local database. Nothing is written unless you pass --env-file."
        ),
    )
    commands = group.add_subparsers(dest="keys_command", required=True)
    _add_status_parser(commands)
    generate = commands.add_parser(
        "generate",
        help="Generate a public authority alias keyring, or a human review key.",
        description=(
            f"Generate a public authority alias keyring: {PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID_ENV} "
            f"names the active key and {PUBLIC_AUTHORITY_ALIAS_KEYS_ENV} is a JSON object "
            "mapping each key ID to the unpadded base64url encoding of 32 random bytes. "
            "Prints both as .env lines unless --env-file or --keys-only is given. Give "
            "every process that opens the same database the same keys. With --review-key, "
            f"generate {HUMAN_REVIEW_KEY_ENV} instead: the key a human review policy "
            "derives its binding key from when the app has no keyring. It binds no "
            "database; changing it only makes open reviews stale."
        ),
    )
    generate.add_argument(
        "--review-key",
        action="store_true",
        help=f"Generate {HUMAN_REVIEW_KEY_ENV} (32 random bytes) instead of a keyring.",
    )
    generate.add_argument(
        "--key-id",
        type=_key_id,
        help=(
            f"ID of the new key (default: {_DEFAULT_KEY_ID}): lowercase letters, digits, "
            "'-' and '_', starting with a letter, at most 32 characters."
        ),
    )
    output = generate.add_mutually_exclusive_group()
    output.add_argument(
        "--env-file",
        metavar="PATH",
        type=Path,
        help=(
            "Add both variables to this .env file, creating it if needed, instead of "
            "printing them. Refuses if the file already sets either variable, unless "
            "--replace is given."
        ),
    )
    output.add_argument(
        "--keys-only",
        action="store_true",
        help=(
            f"Print only the {PUBLIC_AUTHORITY_ALIAS_KEYS_ENV} JSON value (with --review-key, "
            f"the {HUMAN_REVIEW_KEY_ENV} value), for example to store as a secret with "
            "`cayu cloud env set ... --secret --value-file -`."
        ),
    )
    generate.add_argument(
        "--replace",
        action="store_true",
        help=(
            "With --env-file, replace the values the file already sets. A store that has "
            "used the old keyring refuses to open with a new one, so only replace keys "
            "that no database depends on. A replaced review key makes open reviews stale."
        ),
    )
    # .env lines or a sentence, except the bare value with --keys-only (JSON for a keyring).
    generate.set_defaults(_output_kind=_generated_output_kind)


def _add_status_parser(commands: Any) -> None:
    status = commands.add_parser(
        "status",
        help="Show whether the local database requires a keyring and the environment's matches.",
        description=(
            "Show whether the project's local SQLite database has used a public authority "
            "alias keyring (its key IDs and when each was first used), whether "
            f"{PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID_ENV} and {PUBLIC_AUTHORITY_ALIAS_KEYS_ENV} "
            "are set, and whether they match. Reads the database without writing. Exits 0 "
            "when a writable open would succeed with this environment, 3 when it would "
            "be refused, 4 when the store is PostgreSQL, which it doesn't inspect, and 1 "
            "when the store can't be resolved or read."
        ),
    )
    status.add_argument(
        "--sqlite",
        metavar="PATH",
        help="SQLite database to inspect (default: the project's session store).",
    )
    status.add_argument("--json", action="store_true", help="Print a JSON object.")


def _generated_output_kind(args: argparse.Namespace) -> str:
    return "json" if args.keys_only and not args.review_key else "text"


def run_keys(args: argparse.Namespace) -> int:
    if args.keys_command == "status":
        return _run_status(args)
    if args.replace and args.env_file is None:
        print("error: --replace needs --env-file.", file=sys.stderr)
        return 2
    if args.review_key:
        return _run_generate_review_key(args)
    keyring = _generate_keyring(args.key_id or _DEFAULT_KEY_ID)
    encoded_keys = _keys_json(keyring)
    if args.keys_only:
        print(encoded_keys)
        return 0
    lines = {
        PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID_ENV: (
            f"{PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID_ENV}={keyring.active_key_id}"
        ),
        # Single quotes keep the JSON literal for `uv run --env-file`, python-dotenv
        # and POSIX shells alike.
        PUBLIC_AUTHORITY_ALIAS_KEYS_ENV: f"{PUBLIC_AUTHORITY_ALIAS_KEYS_ENV}='{encoded_keys}'",
    }
    if args.env_file is None:
        for line in lines.values():
            print(line)
        return 0
    return _update_env_file(
        args,
        lines,
        kept_because=(
            "A store that has used those keys needs them to open, so they were left unchanged."
        ),
        names=(f"{PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID_ENV} and {PUBLIC_AUTHORITY_ALIAS_KEYS_ENV}"),
        detail=f" (active key {keyring.active_key_id!r})",
    )


def _run_generate_review_key(args: argparse.Namespace) -> int:
    from cayu.runtime.public_authority import _base64url_encode

    if args.key_id is not None:
        print("error: --key-id names a keyring key; --review-key has none.", file=sys.stderr)
        return 2
    key = _base64url_encode(secrets.token_bytes(_KEY_BYTES))
    if args.keys_only:
        print(key)
        return 0
    line = f"{HUMAN_REVIEW_KEY_ENV}={key}"
    if args.env_file is None:
        print(line)
        return 0
    return _update_env_file(
        args,
        {HUMAN_REVIEW_KEY_ENV: line},
        kept_because="Replacing it makes the app's open reviews stale, so it was left unchanged.",
        names=HUMAN_REVIEW_KEY_ENV,
    )


def _update_env_file(
    args: argparse.Namespace,
    lines: dict[str, str],
    *,
    kept_because: str,
    names: str,
    detail: str = "",
) -> int:
    """Write ``lines`` to ``args.env_file`` and report what changed, or the error."""

    try:
        replaced = _write_env_file(
            args.env_file, lines, replace=args.replace, kept_because=kept_because
        )
    except _EnvFileRefused as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (OSError, UnicodeError) as exc:
        print(f"error: could not update {args.env_file}: {exc}", file=sys.stderr)
        return 1
    action = "Replaced" if replaced else "Added"
    preposition = "in" if replaced else "to"
    print(
        f"{action} {names} {preposition} {args.env_file}{detail}. Keep this file out of "
        "version control."
    )
    return 0


def _run_status(args: argparse.Namespace) -> int:
    from cayu.cli._local_alias_keys import (
        environment_keyring,
        key_states,
        read_store_keyring,
        store_opens,
    )
    from cayu.cli.store_targets import (
        SessionStoreBackend,
        SessionStoreTargetError,
        resolve_session_store_target,
    )

    environment = environment_keyring()
    payload: dict[str, Any] = {
        "environment": {
            "state": environment.state,
            "error": environment.error,
            "active_key_id": (
                None if environment.codec is None else environment.codec.keyring.active_key_id
            ),
            "key_ids": (
                [] if environment.codec is None else list(environment.codec.keyring.key_ids)
            ),
        },
        "store": None,
    }
    try:
        target = resolve_session_store_target(sqlite=args.sqlite)
    except SessionStoreTargetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if target.backend is not SessionStoreBackend.SQLITE or target.sqlite_path is None:
        payload["store"] = {
            "inspected": False,
            "backend": "postgres",
            "reason": "This command reads a local SQLite store; the resolved store is PostgreSQL.",
        }
        payload["writable_open"] = "not_checked"
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            _print_status(payload)
        return 4
    path = target.sqlite_path
    try:
        store = read_store_keyring(path)
    except sqlite3.Error as exc:
        print(f"error: could not read {path}: {exc}", file=sys.stderr)
        return 1
    states = {} if store is None else key_states(store, environment)
    payload["store"] = {
        "inspected": True,
        "backend": "sqlite",
        "database": str(path),
        "exists": store is not None,
        "requires_keyring": store is not None and store.requires_keyring,
        "active_key_id": (
            None if store is None or store.recorded is None else store.recorded.active_key_id
        ),
        "keys": (
            []
            if store is None or store.recorded is None
            else [
                {
                    "key_id": key_id,
                    "first_used_at": used,
                    "environment": states[key_id],
                }
                for key_id, used in store.recorded.keys
            ]
        ),
        "retired_key_ids": [] if store is None else sorted(store.retired_key_ids),
        "aliases": 0 if store is None else store.alias_count,
    }
    opens = store_opens(store, environment)
    payload["writable_open"] = "succeeds" if opens else "refused"
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        _print_status(payload)
    return 0 if opens else 3


def _print_status(payload: dict[str, Any]) -> None:
    environment = payload["environment"]
    if environment["state"] == "set":
        print(
            f"Environment: keyring set, active key {environment['active_key_id']!r}, "
            f"key IDs {', '.join(repr(key) for key in environment['key_ids'])}."
        )
    elif environment["state"] == "invalid":
        print(f"Environment: keyring set but invalid: {environment['error']}")
    else:
        print(
            f"Environment: no keyring ({PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID_ENV} and "
            f"{PUBLIC_AUTHORITY_ALIAS_KEYS_ENV} are unset)."
        )
    store = payload["store"]
    if not store or not store.get("inspected"):
        reason = "" if not store else f" {store['reason']}"
        print(f"Store: not inspected.{reason} Whether it opens with this keyring is not checked.")
        return
    if not store["exists"]:
        print(f"Store: {store['database']} doesn't exist yet; it opens with or without a keyring.")
        return
    if not store["requires_keyring"]:
        print(f"Store: {store['database']} has not used a keyring; it opens without one.")
        if environment["state"] == "set":
            print("Opening it with this keyring makes it require the same keyring from then on.")
        return
    print(
        f"Store: {store['database']} requires a keyring (active key {store['active_key_id']!r}, "
        f"{store['aliases']} aliases)."
    )
    labels = {
        "matches": "the environment has the same key",
        "different": "the environment has DIFFERENT material for this key ID",
        "not_in_environment": "not in the environment",
    }
    for key in store["keys"]:
        used = key["first_used_at"] or "an unrecorded time"
        print(f"  {key['key_id']!r}: first used at {used}; {labels[key['environment']]}.")
    if payload["writable_open"] == "succeeds":
        print("A writable open succeeds with this environment.")
    else:
        print(
            "A writable open is refused with this environment. Set the keys this database "
            "used; for a development database whose keys are lost, `cayu storage "
            "reset-aliases` drops its alias data."
        )


class _EnvFileRefused(ValueError):
    """The .env file can't take the new values without losing existing ones."""


def _key_id(value: str) -> str:
    from cayu.runtime.public_authority import _require_key_id

    try:
        return _require_key_id(value, field_name="key_id")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be lowercase letters, digits, '-' and '_', start with a letter and be "
            "at most 32 characters"
        ) from exc


def _generate_keyring(key_id: str) -> PublicAuthorityAliasKeyring:
    from cayu.runtime.public_authority import PublicAuthorityAliasKeyring, _base64url_encode

    # The keyring validates the key ID and the encoding, so the printed values are
    # exactly what public_authority_alias_codec_from_environment() accepts.
    key = _base64url_encode(secrets.token_bytes(_KEY_BYTES))
    return PublicAuthorityAliasKeyring(active_key_id=key_id, keys={key_id: SecretStr(key)})


def _keys_json(keyring: PublicAuthorityAliasKeyring) -> str:
    keys = {key_id: secret.get_secret_value() for key_id, secret in keyring.keys.items()}
    return json.dumps(keys, separators=(",", ":"))


def _write_env_file(path: Path, lines: dict[str, str], *, replace: bool, kept_because: str) -> bool:
    """Add or replace the variables in ``path``; return whether any were replaced.

    ``kept_because`` says why existing values are refused without ``replace``."""

    # Write through a symlink to the file it points at rather than replacing the link.
    target = path.resolve()
    # Read without newline translation so CRLF line endings survive the rewrite.
    existing = target.read_bytes().decode("utf-8") if target.exists() else ""
    rows = existing.splitlines(keepends=True)
    defined: dict[str, list[int]] = {}
    exported: set[str] = set()
    for index, row in enumerate(rows):
        match = _DEFINITION.fullmatch(row.rstrip("\r\n"))
        if match is None or match.group("name") not in lines:
            continue
        if _opens_multiline_value(match.group("value")):
            raise _EnvFileRefused(
                f"{path} sets {match.group('name')} to a value that spans several lines; "
                "edit it by hand."
            )
        name = match.group("name")
        defined.setdefault(name, []).append(index)
        if match.group("export"):
            exported.add(name)
    if defined and not replace:
        names = " and ".join(name for name in lines if name in defined)
        raise _EnvFileRefused(
            f"{path} already sets {names}. {kept_because} Pass --replace to overwrite "
            f"{'it' if len(defined) == 1 else 'them'}."
        )

    dropped: set[int] = set()
    for name, indexes in defined.items():
        first, *later = indexes
        ending = rows[first][len(rows[first].rstrip("\r\n")) :] or "\n"
        rows[first] = ("export " if name in exported else "") + lines[name] + ending
        dropped.update(later)
    rows = [row for index, row in enumerate(rows) if index not in dropped]
    missing = [line + "\n" for name, line in lines.items() if name not in defined]
    if missing and rows and not rows[-1].endswith("\n"):
        rows[-1] += "\n"
    _replace_file(target, "".join(rows + missing))
    return bool(defined)


def _opens_multiline_value(value: str) -> bool:
    value = value.strip()
    if not value or value[0] not in "'\"":
        return False
    quote = value[0]
    escaped = False
    for character in value[1:]:
        if escaped:
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == quote:
            return False
    return True


def _replace_file(target: Path, content: str) -> None:
    # A new file holds secrets, so only its owner may read it. An existing file
    # keeps its ownership and mode, so permissions never grant a different group access.
    original = target.stat() if target.exists() else None
    mode = original.st_mode & 0o7777 if original is not None else 0o600
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            if original is not None and os.name == "posix":
                created = os.fstat(stream.fileno())
                if (created.st_uid, created.st_gid) != (original.st_uid, original.st_gid):
                    os.fchown(stream.fileno(), original.st_uid, original.st_gid)
            stream.write(content)
        os.chmod(temporary, mode)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
