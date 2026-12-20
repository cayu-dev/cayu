"""What `cayu cloud cases` keeps on this computer between commands, for one Agent.

A request that spends or decides is kept here before it is sent and dropped once Cayu Cloud
answers it (a decision, once its command's every decision is answered):

- `cases write`: kept under a unique local id (`unverified_writes` for unguarded starts) or under
  its `confirmation_id` (`pending_guarded_writes` for guarded return-mode starts) before it is
  sent and dropped once Cloud answers cleanly. When the answer is lost, the entry stays kept and
  is never sent again as a purchase automatically: guarded entries are looked up with
  `resolve_only: true`, and legacy `pending_writes` entries are moved into `unverified_writes`
  under the file lock on first read so older binaries cannot re-send them.
- `cases confirm|discard`: the decision and its idempotency key, which the case's revisions are
  part of, the cases of the command that sent it, and the case service's receipt once it
  answered. Once recorded, the case is no longer listed among the proposals, so neither the
  revisions nor the receipt could be read again; each decision is kept until every decision of
  its command is answered, so that command run again can finish.

It also keeps the case-writing jobs this computer started or was answered, newest first, since
Cloud on main has no route that lists an Agent's jobs (`cases writes list`).

Each Agent's file is named by a digest of the Cloud, the Organization, the person and the Agent,
read from the login or CLI sign-in the command acts with (`SignedIn`), in a `case-review`
directory beside the CLI's config, written privately and atomically. Every read-modify-write
holds a cooperative lock on that file (`cooperative_path_lock`). An unreadable or mismatched file
fails closed rather than acting as empty. Nothing in it is a credential.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cayu._filesystem_lock import cooperative_path_lock
from cayu.cli._cloud_private_state import write_private_json

#: How many case-writing jobs are kept for `cases writes list`, newest first.
KEPT_JOBS = 20
_DIRECTORY = "case-review"
_LOCKS = "cayu-cloud-case-review-locks-v1"
_SUPPORTED_SCHEMA_VERSIONS = frozenset({1})
_KNOWN_KEYS = frozenset(
    {
        "schema_version",
        "scope",
        "references",
        "jobs",
        "pending_decisions",
        "pending_writes",
        "unverified_writes",
        "pending_guarded_writes",
    }
)


class UnverifiedWritesPendingError(RuntimeError):
    """Raised under the lock when unverified write entries block saving a new start."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        super().__init__("Unverified case-writing requests are kept for this Agent.")
        self.entries = entries


def _state_error(path: Path, problem: str) -> Exception:
    from cayu.cli.cloud import CloudCommandError

    return CloudCommandError(
        "case_review_state_unreadable",
        f"Kept case-review state ({path}) {problem}. Inspect or remove that file after "
        "checking Case review job history.",
    )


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

        direct = cls.for_agent(directory, signed_in, reference)
        if direct.path.exists():
            direct._read_existing()
            return [direct]
        found = []
        for path in sorted((directory / _DIRECTORY).glob("*.json")):
            value = cls(path)._read_existing()
            if value is None:
                continue
            scope = value.get("scope")
            if not isinstance(scope, dict):
                continue
            application_id = scope.get("application_id")
            if not isinstance(application_id, str):
                continue
            mine = _scope(signed_in, application_id)
            references = value.get("references")
            named = application_id == reference or (
                isinstance(references, list) and reference in references
            )
            if scope == mine and named:
                found.append(cls(path, mine))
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

    def _read_existing(self) -> dict[str, Any] | None:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeDecodeError:
            raise _state_error(self.path, "is not valid UTF-8") from None
        except OSError as exc:
            raise _state_error(self.path, f"could not be read ({exc.strerror or exc})") from None
        try:
            value = json.loads(raw)
        except ValueError:
            raise _state_error(self.path, "is not valid JSON") from None
        if not isinstance(value, dict):
            raise _state_error(self.path, "must be a JSON object") from None
        if self.scope is not None:
            if value.get("scope") != dict(self.scope):
                raise _state_error(
                    self.path, "does not match this Cloud, Organization, person and Agent"
                )
            if "schema_version" in value:
                version = value["schema_version"]
                if type(version) is not int or version not in _SUPPORTED_SCHEMA_VERSIONS:
                    raise _state_error(
                        self.path,
                        f"uses unsupported schema_version {version!r}; upgrade the CLI",
                    )
            unknown = sorted(set(value) - _KNOWN_KEYS)
            if unknown:
                raise _state_error(
                    self.path,
                    f"contains unrecognized state ({', '.join(unknown)}) from a newer or "
                    "incompatible CLI; upgrade the CLI",
                )
        return value

    def _save_if_changed(self, value: dict[str, Any], before: str | None) -> None:
        if before is None and not value:
            return
        if self.scope is not None and (value or before is not None):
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

    def _update(self, change: Callable[[dict[str, Any]], Any]) -> Any:
        """Apply ``change`` to the file's content under the lock, migrating legacy
        ``pending_writes`` first and writing back when anything changed (even if ``change``
        raises ``UnverifiedWritesPendingError``)."""

        with self._locked():
            existing = self._read_existing()
            value = {} if existing is None else existing
            before = None if existing is None else json.dumps(existing, sort_keys=True)
            self._migrate_legacy(value)
            try:
                answer = change(value)
            except UnverifiedWritesPendingError:
                self._save_if_changed(value, before)
                raise
            self._save_if_changed(value, before)
            return answer

    # --- cases write ------------------------------------------------------------------

    def _validated_writes(self, value: Mapping[str, Any], field: str) -> dict[str, dict[str, Any]]:
        if field not in value:
            return {}
        raw = value[field]
        if not isinstance(raw, dict):
            raise _state_error(self.path, f"has an invalid `{field}` map")
        valid: dict[str, dict[str, Any]] = {}
        for entry_id, request in raw.items():
            if not (
                isinstance(entry_id, str)
                and entry_id
                and isinstance(request, dict)
                and isinstance(request.get("start"), str)
                and isinstance(request.get("end"), str)
            ):
                raise _state_error(self.path, f"has a malformed `{field}` entry")
            valid[entry_id] = dict(request)
        return valid

    def _migrate_legacy(self, value: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Move legacy ``pending_writes`` under lock into ``unverified_writes`` with unique ids."""

        kept = self._validated_writes(value, "unverified_writes")
        if "pending_writes" in value:
            for request in self._validated_writes(value, "pending_writes").values():
                local_id = str(uuid.uuid4())
                kept[local_id] = {**request, "id": local_id}
            value.pop("pending_writes", None)
            self._store_unverified(value, kept)
        return kept

    @staticmethod
    def _store_unverified(value: dict[str, Any], kept: dict[str, dict[str, Any]]) -> None:
        if kept:
            value["unverified_writes"] = kept
        else:
            value.pop("unverified_writes", None)

    @staticmethod
    def _ordered(kept: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            ({**request, "id": entry_id} for entry_id, request in kept.items()),
            key=lambda request: (str(request.get("kept_at") or ""), str(request.get("id") or "")),
        )

    def unverified_writes(self) -> list[dict[str, Any]]:
        return self._update(
            lambda value: self._ordered(self._validated_writes(value, "unverified_writes"))
        )

    def keep_unverified_write(
        self, request: Mapping[str, Any], *, require_clear: bool = False
    ) -> str:
        def keep(value: dict[str, Any]) -> str:
            kept = self._validated_writes(value, "unverified_writes")
            guarded = self._validated_guarded(value)
            if require_clear and (kept or guarded):
                raise UnverifiedWritesPendingError([*self._ordered(guarded), *self._ordered(kept)])
            local_id = str(uuid.uuid4())
            kept[local_id] = {**request, "id": local_id}
            value["unverified_writes"] = kept
            return local_id

        return self._update(keep)

    def drop_unverified_writes(self, local_ids: Sequence[str]) -> list[dict[str, Any]]:
        def drop(value: dict[str, Any]) -> list[dict[str, Any]]:
            kept = self._validated_writes(value, "unverified_writes")
            dropped = [kept.pop(local_id) for local_id in local_ids if local_id in kept]
            if dropped:
                self._store_unverified(value, kept)
            return dropped

        return self._update(drop)

    def _validated_guarded(self, value: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        if "pending_guarded_writes" not in value:
            return {}
        raw = value["pending_guarded_writes"]
        if not isinstance(raw, dict):
            raise _state_error(self.path, "has an invalid `pending_guarded_writes` map")
        valid: dict[str, dict[str, Any]] = {}
        required = ("confirmation_id", "agent", "start", "end", "estimate_binding")
        for cid, entry in raw.items():
            if not (
                isinstance(cid, str)
                and cid
                and isinstance(entry, dict)
                and entry.get("confirmation_id") == cid
                and all(isinstance(entry.get(key), str) and entry[key] for key in required)
            ):
                raise _state_error(self.path, "has a malformed `pending_guarded_writes` entry")
            valid[cid] = dict(entry)
        return valid

    @staticmethod
    def _ordered_guarded(guarded: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            guarded.values(),
            key=lambda item: (str(item.get("kept_at") or ""), str(item["confirmation_id"])),
        )

    def guarded_writes(self) -> list[dict[str, Any]]:
        return self._update(lambda value: self._ordered_guarded(self._validated_guarded(value)))

    def keep_guarded_write(self, entry: Mapping[str, Any], *, require_clear: bool = False) -> str:
        cid = str(entry["confirmation_id"])

        def keep(value: dict[str, Any]) -> str:
            unverified = self._validated_writes(value, "unverified_writes")
            guarded = self._validated_guarded(value)
            if require_clear and (unverified or guarded):
                raise UnverifiedWritesPendingError(
                    [*self._ordered(guarded), *self._ordered(unverified)]
                )
            guarded[cid] = dict(entry)
            value["pending_guarded_writes"] = guarded
            return cid

        return self._update(keep)

    def drop_guarded_write(self, confirmation_id: str) -> None:
        def drop(value: dict[str, Any]) -> None:
            guarded = self._validated_guarded(value)
            if guarded.pop(confirmation_id, None) is not None:
                if guarded:
                    value["pending_guarded_writes"] = guarded
                else:
                    value.pop("pending_guarded_writes", None)

        self._update(drop)

    def forget_writes(self) -> list[dict[str, Any]]:
        def forget(value: dict[str, Any]) -> list[dict[str, Any]]:
            unverified = self._ordered(self._validated_writes(value, "unverified_writes"))
            guarded = self._ordered_guarded(self._validated_guarded(value))
            value.pop("unverified_writes", None)
            value.pop("pending_guarded_writes", None)
            return [*guarded, *unverified]

        return self._update(forget)

    def jobs(self) -> list[dict[str, Any]]:
        def read_jobs(value: dict[str, Any]) -> list[dict[str, Any]]:
            listed = value.get("jobs")
            if not isinstance(listed, list):
                return []
            return [
                job
                for job in listed
                if isinstance(job, dict) and isinstance(job.get("job_id"), str)
            ]

        return self._update(read_jobs)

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

        def read_decisions(value: dict[str, Any]) -> dict[str, dict[str, Any]]:
            kept = value.get("pending_decisions")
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

        return self._update(read_decisions)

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
