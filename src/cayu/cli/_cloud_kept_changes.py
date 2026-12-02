"""Promoted Compound changes a deploy would drop, for `cayu cloud deploy`.

A change a person approved from a Compound mission becomes a candidate Release, and once it is
promoted Cayu Cloud refuses a deploy whose source doesn't carry it (HTTP 409
`drops_kept_change`), naming each change, its mission, the Release that promoted it and the
paths. There are two ways forward: put the change in the source (`cayu cloud compound changes
pull` writes it into the local repository as a commit on a new branch), or deploy without it on
purpose, naming it with `--acknowledge-dropped-change`, which only a signed-in person may do (an
Organization API key is refused with `person_required`).

The acknowledgement is sent as `acknowledge_dropped_changes` on both routes that create a
Release, and only when given, so a deploy without the flag sends what it always has. A Cayu
Cloud that predates the check rejects the field as unknown; the deploy then stops and says so
rather than deploying without it, since the person asked to record a decision that Cloud has no
way to record.
"""

from __future__ import annotations

import argparse
import re
import shlex
import unicodedata
from collections.abc import Sequence
from itertools import pairwise
from typing import Any, cast
from urllib.parse import urlsplit, urlunsplit

from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_diagnostics import safe_text

DROPS_KEPT_CHANGE = "drops_kept_change"
# Cayu Cloud's bound on one deploy's acknowledgements; keep it identical to Cloud's.
MAX_ACKNOWLEDGED_CHANGES = 32
_FIELD = "acknowledge_dropped_changes"
_FLAG = "--acknowledge-dropped-change"
_CHANGE_ID = re.compile(r"[0-9a-f]{64}")
_MISSION_ID = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._:-]{0,126}[A-Za-z0-9])?")
_RELEASE_ID = re.compile(r"dep_[a-z0-9]{1,64}")
# Cloud lists at most 20 paths of a change; this many changes of one refusal are shown.
_LISTED_PATHS = 20
_LISTED_CHANGES = 64
_PATH_BYTES = 1024
# The longest word a suggested command repeats.
_WORD_BYTES = 4096
_MESSAGE_BYTES = 512


class KeptChangeRefusalError(CloudApiError):
    """Cayu Cloud refused the deploy because its source would drop promoted Compound changes:
    the changes (`changes`) and the commands that keep or drop each (`next`)."""

    def __init__(self, cause: CloudApiError, *, message: str, details: dict[str, object]):
        super().__init__(
            cause.category,
            message,
            status_code=cause.status_code,
            code=cause.code,
            body=cause.body,
        )
        self.details = details


def add_acknowledge_dropped_change_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        _FLAG,
        dest="acknowledge_dropped_change",
        action="append",
        type=_change_id,
        metavar="CHANGE_ID",
        help=(
            "Deploy even though the source drops this promoted Compound change, recording that "
            "you dropped it on purpose (repeatable; the change's full 64-character id, as a "
            "refused deploy names it). Only a signed-in person can; Cayu Cloud refuses it from "
            "an API key. To keep the change instead, `cayu cloud compound changes pull` it into "
            "the source."
        ),
    )


def _change_id(value: str) -> str:
    if _CHANGE_ID.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(
            "must be a Compound change's full id: 64 lowercase hexadecimal characters"
        )
    return value


def acknowledged_changes(arguments: argparse.Namespace) -> tuple[str, ...]:
    """The changes `--acknowledge-dropped-change` names, each once, in a stable order."""

    given = getattr(arguments, "acknowledge_dropped_change", None) or ()
    for value in given:
        # A namespace built without the parser is checked as the parser checks it.
        try:
            _change_id(value)
        except argparse.ArgumentTypeError as exc:
            raise CloudApiError("invalid_input", f"{_FLAG}: {exc}") from None
    changes = tuple(sorted(set(given)))
    if len(changes) > MAX_ACKNOWLEDGED_CHANGES:
        raise CloudApiError(
            "invalid_input",
            f"At most {MAX_ACKNOWLEDGED_CHANGES} distinct {_FLAG} changes can be given.",
        )
    return changes


def acknowledgement_payload(changes: Sequence[str]) -> dict[str, Any] | None:
    # Omitted when empty, so a deploy without the flag sends what it always has.
    return {_FIELD: list(changes)} if changes else None


def raise_acknowledgement_unsupported(exc: CloudApiError) -> None:
    """Explain an HTTP 422 from a Cayu Cloud that predates the check of promoted changes."""

    if exc.status_code == 422 and (f"body.{_FIELD}", "extra_forbidden") in exc.rejected_fields:
        raise CloudApiError(
            "dropped_change_acknowledgement_unsupported",
            "This Cayu Cloud doesn't check deploys against promoted Compound changes, so "
            f"{_FLAG} has nothing to acknowledge and it rejected the flag; nothing was "
            f"deployed. Run the deploy again without {_FLAG}.",
        ) from exc


def raise_kept_change_refusal(
    exc: CloudApiError,
    *,
    deploy_command: Sequence[str],
    pull_command: Sequence[str],
    pull_options: Sequence[str] = (),
    relied_on: Sequence[str] = (),
) -> None:
    """Report Cloud's `drops_kept_change` with its changes and the two ways forward.

    ``deploy_command`` is this deploy rebuilt from its parsed options, which the
    acknowledgements are added to; ``pull_command`` is `cayu cloud` with this command's Cloud
    options, and ``pull_options`` what `changes pull` needs to find the project directory.
    ``relied_on`` names the environment variables the suggestions still need, as this deploy
    had them. Every word of a suggested command passes `_pasteable` and is shell-quoted; Cloud's ids
    become words only once their shape is checked. A command that can't be shown is left out,
    and `note` says what to do instead.
    """

    if exc.status_code != 409 or exc.code != DROPS_KEPT_CHANGE:
        return
    body = exc.body or {}
    listed = body.get("changes")
    changes: list[dict[str, object]] = []
    for item in (listed if isinstance(listed, list) else [])[:_LISTED_CHANGES]:
        change = _change(item)
        if change is not None and all(
            other["change_id"] != change["change_id"] for other in changes
        ):
            changes.append(change)
    named = [str(change["change_id"]) for change in changes]
    reason = _message(body.get("message"), named)
    if reason is None:
        reason = "This source would drop a promoted Compound change a person kept."
    details: dict[str, object] = {"changes": changes}
    notes: list[str] = []
    if not changes:
        step = (
            "Nothing was deployed. Keep the change by pulling it into the source with "
            "`cayu cloud compound changes pull MISSION_ID CHANGE_ID`, or drop it on purpose by "
            f"deploying again with {_FLAG} CHANGE_ID."
        )
        raise KeptChangeRefusalError(exc, message=f"{reason} {step}", details=details) from exc
    pull_prefix, pull_stripped = _pasteable([*pull_command, "compound", "changes", "pull"])
    pull_suffix, suffix_stripped = _pasteable(pull_options)
    keep: list[str] = []
    unpullable: list[str] = []
    for change in changes:
        mission_id = change["mission_id"]
        if pull_prefix is None or pull_suffix is None or mission_id is None:
            unpullable.append(str(change["change_id"]))
            continue
        keep.append(
            shlex.join([*pull_prefix, str(mission_id), str(change["change_id"]), *pull_suffix])
        )
    nexts: dict[str, object] = {"keep": keep}
    if unpullable:
        notes.append(
            "No pull command is suggested for "
            + ", ".join(unpullable)
            + ": `cayu cloud compound changes pull MISSION_ID CHANGE_ID` in the project's "
            "checkout keeps it, with its mission's id from `cayu cloud compound list`."
        )
    drop, drop_stripped = _pasteable(_with_acknowledgements(deploy_command, named))
    if drop is not None and drop.count(_FLAG) > MAX_ACKNOWLEDGED_CHANGES:
        notes.append(
            f"One deploy acknowledges at most {MAX_ACKNOWLEDGED_CHANGES} changes, so these "
            "can't all be dropped in one deploy: pull some of them into the source first."
        )
    elif drop is None:
        notes.append(
            "The deploy can't be repeated here as a command to paste: run it again adding "
            f"{_FLAG} CHANGE_ID for each change listed."
        )
    else:
        nexts["drop"] = shlex.join(drop)
    if pull_stripped or suffix_stripped or (drop is not None and drop_stripped):
        notes.append("A user name or password in a URL was left out of the suggested commands.")
    if relied_on and (keep or "drop" in nexts):
        notes.append(
            "The suggested commands rely on "
            + " and ".join(relied_on)
            + " being set as they were for this deploy."
        )
    details["next"] = nexts
    if notes:
        details["note"] = " ".join(notes)
    step = (
        "Nothing was deployed. Keep each change by pulling it into the source and deploying "
        "that (`next.keep`), or drop it on purpose by deploying again with "
        f"{_FLAG} for each (`next.drop`)."
    )
    message = " ".join([reason, step, *notes])
    raise KeptChangeRefusalError(exc, message=message, details=details) from exc


def _with_acknowledgements(command: Sequence[str], changes: Sequence[str]) -> list[str]:
    """``command``, which ends with its source, with an acknowledgement for each of
    ``changes`` it doesn't name yet, before the source (and any `--` ahead of it)."""

    words = list(command)
    given = {value for flag, value in pairwise(words) if flag == _FLAG}
    flags = [item for change in changes if change not in given for item in (_FLAG, change)]
    end = words.index("--") if "--" in words else max(len(words) - 1, 0)
    return [*words[:end], *flags, *words[end:]]


# `user:password@host:path`: a password in an scp-like address, which has no URL to strip.
_SCP_PASSWORD = re.compile(r"[^/@:]*:[^/@]*@")


def _pasteable(words: Sequence[str]) -> tuple[list[str] | None, bool]:
    """``words`` safe to show as a command to paste, and whether credentials were left out.

    A URL's user name and password are removed (the rest of it is kept exactly, unlike the
    remote a deploy records, which also drops its query); an scp-like `user@host:path` is
    kept, since it names no password. None when a word can't be shown: one too long, with a
    control character, a URL that can't be read, or an scp-like address with a password.
    """

    shown: list[str] = []
    stripped = False
    for word in words:
        if not _shown_text(word, _WORD_BYTES):
            return None, stripped
        if "://" in word:
            try:
                parts = urlsplit(word)
                host = parts.hostname
                port = parts.port
            except ValueError:
                return None, stripped
            if parts.username is not None or parts.password is not None:
                if not host:
                    return None, stripped
                netloc = (f"[{host}]" if ":" in host else host) + (
                    "" if port is None else f":{port}"
                )
                word = urlunsplit(parts._replace(netloc=netloc))
                stripped = True
        elif _SCP_PASSWORD.match(word):
            return None, stripped
        shown.append(word)
    return shown, stripped


def _message(value: object, changes: Sequence[str]) -> str | None:
    """Cloud's message within the CLI's bound, cut back to whole sentences when it is longer.

    The filter Cloud's text passes refuses any run of 64 letters and digits, as a credential
    might be one, and so every change id; the ids of ``changes``, already checked, are let
    through, and any other such run still refuses the message.
    """

    if not isinstance(value, str):
        return None
    shown = value.split("\n", 1)[0].strip()
    try:
        while len(shown.encode()) > _MESSAGE_BYTES and ". " in shown:
            shown = shown.rsplit(". ", 1)[0] + "."
        if len(shown.encode()) > _MESSAGE_BYTES:
            return None
    except UnicodeError:
        return None
    masked = shown
    for change in changes:
        masked = masked.replace(change, "CHANGE_ID")
    return shown if safe_text(masked, _MESSAGE_BYTES) is not None else None


def _change(value: object) -> dict[str, object] | None:
    """One change of Cloud's refusal, its ids checked; paths that can't be shown are left
    out and still counted in `paths_total`."""

    if not isinstance(value, dict):
        return None
    value = cast("dict[str, object]", value)
    change_id = value.get("change_id")
    mission_id = value.get("mission_id")
    release_id = value.get("release_id")
    if not (isinstance(change_id, str) and _CHANGE_ID.fullmatch(change_id)):
        return None
    listed = value.get("paths")
    paths = [
        path
        for path in (listed if isinstance(listed, list) else [])[:_LISTED_PATHS]
        if _shown_text(path, _PATH_BYTES)
    ]
    total = value.get("paths_total")
    return {
        "change_id": change_id,
        # Shown, and put in a command, only in a mission id's shape.
        "mission_id": (
            mission_id
            if isinstance(mission_id, str) and _MISSION_ID.fullmatch(mission_id)
            else None
        ),
        "release_id": (
            release_id
            if isinstance(release_id, str) and _RELEASE_ID.fullmatch(release_id)
            else None
        ),
        "paths": paths,
        "paths_total": total if type(total) is int and total >= len(paths) else len(paths),
    }


def _shown_text(value: object, limit: int) -> bool:
    """Text shown as it is unless empty, longer than ``limit`` bytes or holding a control
    character; the output is JSON, which escapes anything else."""

    if not isinstance(value, str) or not value:
        return False
    try:
        if len(value.encode()) > limit:
            return False
    except UnicodeError:
        return False
    return not any(unicodedata.category(c) in {"Cc", "Cf"} for c in value)
