"""A sandboxed CLI's own login: the one owner of its values for the life of a launch.

``GuestLogin`` resolves the references, says what to redact, delivers the values to
the guest's processes, and names the private guest home that holds what they write.
The launcher removes that home when the launch closes. Nothing else handles a value.
"""

from __future__ import annotations

import asyncio
import json
import posixpath
import re
import secrets
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cayu.vaults.base import ResolvedSecret, SecretRef, SecretResolver, validate_secret_resolver

# A file's content travels to the guest in its process environment under this
# prefix, and the guest entry writes it out and unsets it before the CLI starts.
GUEST_FILE_ENV_PREFIX = "CAYU_GUEST_FILE_"
# A guest variable or a login file's key naming one of these holds a secret.
CREDENTIAL_WORDS = ("KEY", "TOKEN", "AUTHORIZATION")

LoginSource = SecretRef | Path


@dataclass(frozen=True)
class GuestLogin:
    """Resolved login values: guest variables, guest files and what to redact.

    ``home`` is a guest ``HOME`` of this launch's own, or None when no login was given.
    Another launch in the same runner never sees it, so it can't run on this login.
    """

    environment: dict[str, str] = field(repr=False)
    files: tuple[tuple[str, str], ...] = field(repr=False)
    secret_values: tuple[str, ...] = field(repr=False)
    home: str | None

    def process_environment(self) -> dict[str, str]:
        return {
            **self.environment,
            **{
                f"{GUEST_FILE_ENV_PREFIX}{index}": content
                for index, (_, content) in enumerate(self.files)
            },
        }

    def file_writes(self) -> str:
        """Shell steps that write each file under the guest home, once, owner-only."""

        steps = []
        for index, (path, _) in enumerate(self.files):
            target = f'"$HOME"/{shlex.quote(path)}'
            variable = f"{GUEST_FILE_ENV_PREFIX}{index}"
            # Starts can run at once and a start can be cut short, so the content is
            # written aside and linked into place whole. The link fails when a file is
            # there already: it is this login's, perhaps refreshed by the CLI, so keep it.
            steps.append(
                f"{{ [ -e {target} ] || (umask 077 && mkdir -p -- "
                f'"$(dirname -- {target})" && part=$(mktemp {target}.XXXXXX) && '
                f'printf %s "${variable}" > "$part" && '
                f'{{ ln -- "$part" {target} 2>/dev/null || [ -e {target} ]; }} && '
                f'rm -f -- "$part"); }} && unset {variable} && '
            )
        return "".join(steps)


def validate_guest_login(
    environment: Mapping[str, str],
    secret_env: Mapping[str, LoginSource],
    secret_files: Mapping[str, LoginSource],
    resolver: SecretResolver | None,
) -> None:
    """Refuse a login that can't be delivered, before anything is resolved or started."""

    for name in (*environment, *secret_env):
        if name.startswith(GUEST_FILE_ENV_PREFIX):
            raise ValueError(f"{GUEST_FILE_ENV_PREFIX}* names are reserved for guest files.")
    if (secret_env or secret_files) and "HOME" in environment:
        # A HOME that outlives the launch could still hold another account's login.
        raise ValueError("A guest login gets a HOME of its own; don't set HOME with it.")
    for name in secret_env:
        if type(name) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Guest secret environment keys must be portable variable names.")
        if name == "HOME" or name in environment:
            raise ValueError(f"Guest secret environment key {name} is already set.")
    for path in secret_files:
        if (
            type(path) is not str
            or not path
            or "\x00" in path
            or posixpath.isabs(path)
            or posixpath.normpath(path) != path
            or path == "."
            or path.split("/")[0] == ".."
        ):
            raise ValueError("Guest secret file paths must be normalized and relative to HOME.")
    sources = (*secret_env.values(), *secret_files.values())
    if any(type(source) is not SecretRef and not isinstance(source, Path) for source in sources):
        raise TypeError("A guest login is a SecretRef or a host file Path.")
    if any(type(source) is SecretRef for source in sources):
        if resolver is None:
            raise ValueError("A SecretRef in a guest login requires secret_resolver.")
        validate_secret_resolver(resolver, "secret_resolver")


async def resolve_guest_login(
    secret_env: Mapping[str, LoginSource],
    secret_files: Mapping[str, LoginSource],
    resolver: SecretResolver | None,
    *,
    home_prefix: str,
) -> GuestLogin:
    # A secret file usually ends its line; a variable's value doesn't include that.
    environment = {
        name: (await _resolve(source, resolver)).rstrip("\r\n")
        for name, source in secret_env.items()
    }
    resolved = []
    for path, source in secret_files.items():
        resolved.append((path, await _resolve(source, resolver)))
    values = [*environment.values()]
    for _, content in resolved:
        values.extend((content, *_credential_strings(content)))
    # A CLI or tool may print a value without the whitespace around it.
    protected = dict.fromkeys(form for value in values for form in (value, value.strip()))
    home = f"{home_prefix}-{secrets.token_hex(16)}" if values else None
    return GuestLogin(environment, tuple(resolved), tuple(protected), home)


async def _resolve(source: LoginSource, resolver: SecretResolver | None) -> str:
    if isinstance(source, Path):
        try:
            value = (await asyncio.to_thread(source.read_bytes)).decode("utf-8")
        except UnicodeDecodeError:
            # The decoder's error carries the file's bytes.
            raise ValueError("A guest login file must be UTF-8 text.") from None
    else:
        assert resolver is not None
        resolved = await resolver.resolve(source)
        if type(resolved) is not ResolvedSecret:
            raise TypeError("Secret resolvers must return ResolvedSecret instances.")
        value = resolved.value.get_secret_value()
    if not value.strip() or "\x00" in value:
        raise ValueError("A guest login value must be nonblank text without NUL bytes.")
    return value


def _credential_strings(content: str) -> list[str]:
    """The string values under credential-named keys of a JSON login file.

    A CLI keeps its login as JSON (Codex's ``auth.json``) and may quote one token
    of it alone, so each token is redacted as well as the whole file.
    """

    try:
        document = json.loads(content)
    except ValueError:
        return []
    except RecursionError:
        raise ValueError("A guest login file is nested too deeply to protect.") from None
    found: list[str] = []

    def visit(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for name, item in value.items():
                visit(item, str(name))
        elif isinstance(value, list):
            for item in value:
                visit(item, key)
        elif (
            isinstance(value, str)
            and value.strip()
            and any(word in key.upper() for word in CREDENTIAL_WORDS)
        ):
            found.append(value)

    visit(document)
    return found
