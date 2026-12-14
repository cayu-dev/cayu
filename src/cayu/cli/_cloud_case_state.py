"""What `cayu cloud cases` keeps on this computer between commands, for one Agent.

A request that spends or decides is kept here before it is sent and dropped once Cayu Cloud
answers it (a decision, once its command's every decision is answered), so that when its answer is lost (a timeout, a cut connection, a server error) a later
command can find out what became of it instead of doing it twice:

- `cases write`: the window, the job the request named (``after_job_id``), the figure the person
  confirmed, when it was kept, and when it expires. Cloud names a start by its window, the person
  and that job, so the kept request is what a later command sends again, without a confirmed
  figure, to ask Cloud whether it started that job (`_cloud_case_writes`). Each kept request is
  keyed by that identity, so two terminals keep and drop only their own.
- `cases confirm|discard`: the decision and its idempotency key, which the case's revisions are
  part of, the cases of the command that sent it, and the case service's receipt once it
  answered. Once recorded, the case is no longer listed among the proposals, so neither the
  revisions nor the receipt could be read again; each decision is kept until every decision of
  its command is answered, so that command run again can finish.

It also keeps the case-writing jobs this computer started or was answered, newest first, since
Cloud on main has no route that lists an Agent's jobs (`cases writes list`).

Each Agent's file is named by a digest of the Cloud, the Organization, the person and the Agent,
read from the login or CLI sign-in the command acts with (`SignedIn`),
in a `case-review` directory beside the CLI's config, written privately and atomically. Every
read-modify-write holds a cooperative lock on that file (`cooperative_path_lock`, as the login
file's updates do), so two commands at once don't lose each other's entries. Nothing in it is a
credential.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from cayu._filesystem_lock import cooperative_path_lock
from cayu.cli._cloud_compass_probes import _MAX_EXPIRY_HOURS
from cayu.cli._cloud_private_state import write_private_json

#: How many case-writing jobs are kept for `cases writes list`, newest first.
KEPT_JOBS = 20
#: A kept request whose expiry is unknown expires this long after it was kept: the longest a
#: model-run allowance lasts (`cayu cloud compass model-runs allow --expires-in-hours`), so no job it started can still be spending under the figure confirmed for it.
LONGEST_ALLOWANCE = timedelta(hours=_MAX_EXPIRY_HOURS)
_DIRECTORY = "case-review"
_LOCKS = "cayu-cloud-case-review-locks-v1"


def write_identity(request: Mapping[str, Any]) -> str:
    """What makes two kept starts the same request: Cloud's own key for it, less the person
    and the Agent this file already belongs to."""

    return json.dumps(
        [
            request.get("agent"),
            request.get("start"),
            request.get("end"),
            request.get("after_job_id"),
        ],
        separators=(",", ":"),
    )


def _instant(value: object) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else None


@dataclass(frozen=True)
class SignedIn:
    """Who a command acts as, read from this computer alone (no sign-in is renewed and Cloud is
    not asked): the Cloud, and the Organization and person of the saved login or CLI sign-in it
    acts with; neither for an API key, which names them only to Cloud."""

    api_url: str
    organization_id: str | None
    user_id: str | None


def _scope(signed_in: SignedIn, application_id: str) -> dict[str, Any]:
    return {
        "api_url": signed_in.api_url.rstrip("/"),
        "organization_id": signed_in.organization_id,
        "user_id": signed_in.user_id,
        "application_id": application_id,
    }


def expires_at(request: Mapping[str, Any]) -> datetime:
    """When a kept start stops mattering: when the allowance it was confirmed under expires, or
    `LONGEST_ALLOWANCE` after it was kept where that isn't known."""

    given = _instant(request.get("expires_at"))
    if given is not None:
        return given
    kept = _instant(request.get("kept_at")) or datetime.now(UTC)
    return kept + LONGEST_ALLOWANCE


@dataclass(frozen=True)
class CaseReviewState:
    """One Agent's kept requests and jobs, as one person in one Organization of one Cloud."""

    path: Path
    #: Whose file it is (the Cloud, the Organization, the person and the Agent's id) and the
    #: name the command gave the Agent by, written into the file so `matching` can find it
    #: from this computer alone.
    scope: Mapping[str, Any] | None = None
    reference: str | None = None

    @classmethod
    def for_agent(
        cls,
        directory: Path,
        signed_in: SignedIn,
        application_id: str,
        reference: str | None = None,
    ) -> CaseReviewState:
        scope = _scope(signed_in, application_id)
        digest = hashlib.sha256(
            json.dumps(list(scope.values()), separators=(",", ":")).encode()
        ).hexdigest()
        return cls(directory / _DIRECTORY / f"{digest[:32]}.json", scope, reference)

    @classmethod
    def matching(
        cls, directory: Path, signed_in: SignedIn, reference: str
    ) -> list[CaseReviewState]:
        """This person's files for the Agent ``reference`` names (its id, or a name a command
        gave it by), in this Cloud and Organization, found without asking Cloud."""

        found = []
        for path in sorted((directory / _DIRECTORY).glob("*.json")):
            value = cls(path)._read()
            scope = value.get("scope")
            if not isinstance(scope, dict):
                continue
            mine = _scope(signed_in, str(scope.get("application_id")))
            references = value.get("references")
            named = scope.get("application_id") == reference or (
                isinstance(references, list) and reference in references
            )
            if scope == mine and named:
                found.append(cls(path))
        return found

    @property
    def person(self) -> str | None:
        """The person whose file it is, as their sign-in names them; None for an API key."""

        return None if self.scope is None else self.scope.get("user_id")

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with cooperative_path_lock(self.path.parent, self.path.name, lock_directory_name=_LOCKS):
            yield

    def _read(self) -> dict[str, Any]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Missing or unreadable keeps nothing; a request is then sent as new.
            return {}
        return value if isinstance(value, dict) else {}

    def _update(self, change: Callable[[dict[str, Any]], Any]) -> Any:
        """Apply ``change`` to the file's content under the lock, and write it back when it
        changed anything; answer what ``change`` answered."""

        with self._locked():
            value = self._read()
            before = json.dumps(value, sort_keys=True)
            answer = change(value)
            if self.scope is not None and (value or before != "{}"):
                value["scope"] = dict(self.scope)
                references = value.get("references")
                named = (
                    [item for item in references if isinstance(item, str)]
                    if isinstance(references, list)
                    else []
                )
                if self.reference is not None and self.reference not in named:
                    named.append(self.reference)
                value["references"] = named
            if json.dumps(value, sort_keys=True) != before:
                write_private_json(self.path, value)
            return answer

    # --- cases write ------------------------------------------------------------------

    @staticmethod
    def _writes(value: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        kept = value.get("pending_writes")
        if not isinstance(kept, dict):
            return {}
        return {
            identity: request
            for identity, request in kept.items()
            if isinstance(request, dict)
            and all(isinstance(request.get(name), str) for name in ("start", "end"))
        }

    def pending_writes(
        self, *, now: datetime | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The kept starts still worth asking about, oldest first, and the ones that expired,
        which are dropped."""

        moment = now or datetime.now(UTC)

        def split(value: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            kept = self._writes(value)
            live = {key: request for key, request in kept.items() if expires_at(request) > moment}
            expired = [request for key, request in kept.items() if key not in live]
            if expired:
                value["pending_writes"] = live
            ordered = sorted(live.values(), key=lambda request: str(request.get("kept_at")))
            return ordered, expired

        return self._update(split)

    def keep_write(self, request: Mapping[str, Any]) -> None:
        def keep(value: dict[str, Any]) -> None:
            kept = self._writes(value)
            kept[write_identity(request)] = dict(request)
            value["pending_writes"] = kept

        self._update(keep)

    def drop_write(self, request: Mapping[str, Any]) -> None:
        def drop(value: dict[str, Any]) -> None:
            kept = self._writes(value)
            if kept.pop(write_identity(request), None) is not None:
                value["pending_writes"] = kept

        self._update(drop)

    def forget_writes(self) -> list[dict[str, Any]]:
        """Drop every kept start without sending it; answer what was dropped."""

        def forget(value: dict[str, Any]) -> list[dict[str, Any]]:
            kept = list(self._writes(value).values())
            value.pop("pending_writes", None)
            return kept

        return self._update(forget)

    def jobs(self) -> list[dict[str, Any]]:
        listed = self._read().get("jobs")
        if not isinstance(listed, list):
            return []
        return [
            job for job in listed if isinstance(job, dict) and isinstance(job.get("job_id"), str)
        ]

    def remember_job(self, job_id: str, *, agent: object, window: Mapping[str, Any]) -> None:
        entry = {
            "job_id": job_id,
            "agent": agent if isinstance(agent, str) else None,
            "start": window.get("start"),
            "end": window.get("end"),
        }

        def remember(value: dict[str, Any]) -> None:
            listed = value.get("jobs")
            kept = [
                job
                for job in (listed if isinstance(listed, list) else [])
                if isinstance(job, dict) and job.get("job_id") != job_id
            ]
            value["jobs"] = [entry, *kept][:KEPT_JOBS]

        self._update(remember)

    # --- cases confirm|discard ------------------------------------------------------------

    def decisions(self) -> dict[str, dict[str, Any]]:
        """The kept decisions by case: each one's idempotency key and body, the cases of the
        command that kept it (``batch``), and once the case service answered it, its
        ``receipt``."""

        kept = self._read().get("pending_decisions")
        if not isinstance(kept, dict):
            return {}
        return {
            case_id: record
            for case_id, record in kept.items()
            if isinstance(record, dict)
            and isinstance(record.get("key"), str)
            and isinstance(record.get("body"), dict)
            and record["body"].get("case_id") == case_id
            and isinstance(record.get("batch"), list)
        }

    def keep_decision(self, key: str, body: Mapping[str, Any], *, batch: list[str]) -> None:
        def keep(value: dict[str, Any]) -> None:
            decisions = value.get("pending_decisions")
            decisions = dict(decisions) if isinstance(decisions, dict) else {}
            decisions[str(body["case_id"])] = {"key": key, "body": dict(body), "batch": batch}
            value["pending_decisions"] = decisions

        self._update(keep)

    def answer_decision(self, case_id: str, receipt: Mapping[str, Any]) -> None:
        """Keep the case service's receipt beside the decision until every decision of its
        command is answered (`settle_decisions`), so that command run again answers this case
        from it: once recorded, the case is no longer among the proposals."""

        def answer(value: dict[str, Any]) -> None:
            decisions = value.get("pending_decisions")
            record = decisions.get(case_id) if isinstance(decisions, dict) else None
            if isinstance(record, dict):
                record["receipt"] = dict(receipt)

        self._update(answer)

    def drop_decision(self, case_id: str) -> None:
        def drop(value: dict[str, Any]) -> None:
            decisions = value.get("pending_decisions")
            if isinstance(decisions, dict) and decisions.pop(case_id, None) is not None:
                value["pending_decisions"] = decisions

        self._update(drop)

    def settle_decisions(self) -> None:
        """Drop the decisions of every command whose decisions are all answered or dropped: none
        of them is left to find out about."""

        def settle(value: dict[str, Any]) -> None:
            decisions = value.get("pending_decisions")
            if not isinstance(decisions, dict):
                return

            def answered(case_id: object) -> bool:
                record = decisions.get(case_id)
                return not isinstance(record, dict) or isinstance(record.get("receipt"), dict)

            settled = [
                case_id
                for case_id, record in decisions.items()
                if not isinstance(record, dict)
                or not isinstance(record.get("batch"), list)
                or all(answered(other) for other in record["batch"])
            ]
            for case_id in settled:
                decisions.pop(case_id)
            value["pending_decisions"] = decisions

        self._update(settle)
