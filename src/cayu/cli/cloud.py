"""First-party customer CLI for Cayu Cloud."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import sys
import time
import webbrowser
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Never
from urllib.parse import quote, urlsplit

from cayu.cli._agent_commands import named_organization
from cayu.cli._cloud_activity import activity_command, add_activity_parser
from cayu.cli._cloud_activity_reader import READER_CHANGES
from cayu.cli._cloud_agent_call import add_agent_parser, agent_address, agent_command
from cayu.cli._cloud_agent_homes import (
    ORGANIZATION_ID,
    AgentOrganizationError,
    Organization,
    acting_organization,
    find_agent_home,
    remember_agent_home,
    require_agent_home,
    require_intended_organization,
)
from cayu.cli._cloud_agent_sign_ins import end_kept_sign_ins
from cayu.cli._cloud_api import (
    CANDIDATE_REFUSAL_CODES,
    CLOUD_READ_HOLD_LIMIT_SECONDS,
    CloudApiClient,
    CloudApiError,
    CloudLogin,
    _is_loopback,
    archived_agent_error,
)
from cayu.cli._cloud_api_keys import add_api_keys_parser, api_keys_command
from cayu.cli._cloud_auth import (
    CliSignInPaths,
    CloudAuthCredentials,
    CloudAuthError,
    CloudAuthStore,
    WorkOSDeviceAuthClient,
    _canonical_http_url,
    cloud_credentials_in_organization,
    forget_organization_credentials,
    fresh_cloud_credentials,
    switch_cloud_organization,
)
from cayu.cli._cloud_case_state import SignedIn
from cayu.cli._cloud_case_writes import forget_command as cases_forget
from cayu.cli._cloud_cases import CHANGES as CASES_CHANGES
from cayu.cli._cloud_cases import KEEPING as CASES_KEEPING
from cayu.cli._cloud_cases import add_cases_parser, cases_command
from cayu.cli._cloud_cli_sign_in import (
    CLI_SESSION_FILE,
    CliSession,
    CliSessionStore,
    CliToken,
    CloudCliSignInClient,
    device_name,
)
from cayu.cli._cloud_compass import (
    CompassWriteError,
    _invalid_here,
    add_compass_parser,
    compass_command,
)
from cayu.cli._cloud_compass_grants import WRITES as COMPASS_GRANT_WRITES
from cayu.cli._cloud_compass_probes import MODEL_RUNS_WRITES as COMPASS_MODEL_RUNS_WRITES
from cayu.cli._cloud_compass_probes import PROBE_WRITES as COMPASS_PROBE_WRITES
from cayu.cli._cloud_compass_probes import _positive_whole_number
from cayu.cli._cloud_compound import MISSION_WRITES as COMPOUND_MISSION_WRITES
from cayu.cli._cloud_compound import add_compound_parser, compound_command
from cayu.cli._cloud_compound_pull import ChangePullError
from cayu.cli._cloud_connections import (
    ConnectionCheckFailedError,
    add_connections_parsers,
    add_moved_models_parser,
    connections_command,
    connectors_command,
)
from cayu.cli._cloud_console import PROJECT_WRITES as CONSOLE_PROJECT_WRITES
from cayu.cli._cloud_console import add_console_parser, console_command
from cayu.cli._cloud_console_source import ConsoleError
from cayu.cli._cloud_data import add_data_parser, data_command
from cayu.cli._cloud_data_moves import add_data_move_parser, data_move_command
from cayu.cli._cloud_data_transfers import (
    COMMANDS as DATA_TRANSFER_COMMANDS,
)
from cayu.cli._cloud_data_transfers import (
    AgentDataTransferFailedError,
    AgentDataTransferStillRunningError,
    add_data_transfer_parsers,
    data_transfer_command,
)
from cayu.cli._cloud_database import (
    DatabaseRefusalError,
    add_database_parser,
    database_command,
)
from cayu.cli._cloud_database_health import add_service_database_arguments, service_database
from cayu.cli._cloud_deployment_lifecycle import (
    LIFECYCLE_ACTIONS as DEPLOYMENT_LIFECYCLE_ACTIONS,
)
from cayu.cli._cloud_deployment_lifecycle import (
    add_deployment_lifecycle_parsers,
    deployment_lifecycle_command,
)
from cayu.cli._cloud_diagnostics import CloudDeploymentFailure as _CloudDeploymentFailure
from cayu.cli._cloud_diagnostics import parse_build_failure, safe_text
from cayu.cli._cloud_email import CHANGES as EMAIL_CHANGES
from cayu.cli._cloud_email import add_email_parser, email_command
from cayu.cli._cloud_evals import CloudEvalError, add_eval_parser, eval_command
from cayu.cli._cloud_evidence import EvidenceRecorder
from cayu.cli._cloud_features import WRITES as FEATURE_WRITES
from cayu.cli._cloud_features import _reworded, add_features_parser, features_command
from cayu.cli._cloud_gateway import add_gateway_parser, gateway_command, public_gateway
from cayu.cli._cloud_gateway_delegations import DelegationError
from cayu.cli._cloud_gateway_providers import WRITES as GATEWAY_PROVIDER_WRITES
from cayu.cli._cloud_hosts import add_hosts_parser, hosts_command
from cayu.cli._cloud_inbox import DECISIONS as INBOX_DECISIONS
from cayu.cli._cloud_inbox import MARKS as INBOX_MARKS
from cayu.cli._cloud_inbox import add_inbox_parser, inbox_command
from cayu.cli._cloud_kept_changes import (
    KeptChangeRefusalError,
    acknowledged_changes,
    acknowledgement_payload,
    add_acknowledge_dropped_change_argument,
    raise_acknowledgement_unsupported,
    raise_kept_change_refusal,
)
from cayu.cli._cloud_notifications import CHANGES as NOTIFICATION_CHANGES
from cayu.cli._cloud_notifications import (
    add_notifications_parser,
    notifications_command,
)
from cayu.cli._cloud_organization_limits import WRITES as ORGANIZATION_LIMIT_WRITES
from cayu.cli._cloud_organization_limits import (
    add_organization_limits_parser,
    organization_limits_command,
)
from cayu.cli._cloud_organization_telemetry import WRITES as ORGANIZATION_TELEMETRY_WRITES
from cayu.cli._cloud_organization_telemetry import (
    add_organization_telemetry_parser,
    organization_telemetry_command,
)
from cayu.cli._cloud_private_state import write_private_json as _write_private_json
from cayu.cli._cloud_project import (
    CloudSourceInputsError,
    RepositoryDeploySource,
    RepositoryPreview,
    ResolvedCloudProject,
    check_project_manifest,
    describe_source_size,
    initialize_project,
    is_application_slug,
    repository_deploy_source,
    resolve_project,
    schedule_input_json,
    schedule_option,
)
from cayu.cli._cloud_reach import WRITES as REACH_WRITES
from cayu.cli._cloud_reach import add_reach_parser, reach_command
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_release_sbom import SbomDownloadError, download_release_sbom, render_sbom
from cayu.cli._cloud_release_source import (
    SourceDownloadError,
    download_release_source,
    render_source,
)
from cayu.cli._cloud_releases import DEFAULT_LIMIT as _DEFAULT_RELEASE_LIMIT
from cayu.cli._cloud_releases import add_output_argument as _add_release_output_argument
from cayu.cli._cloud_releases import (
    list_releases,
    release_application_id,
    render_application,
    render_releases,
    show_application,
    with_last_request_at,
)
from cayu.cli._cloud_sandboxes import add_sandboxes_parser, sandboxes_command
from cayu.cli._cloud_schedule_runs import ScheduleRunsError
from cayu.cli._cloud_schedule_runs import add_runs_parser as add_schedule_runs_parser
from cayu.cli._cloud_schedule_runs import (
    add_wait_for_argument as add_schedule_run_wait_for_argument,
)
from cayu.cli._cloud_schedule_runs import runs_command as schedule_runs_command
from cayu.cli._cloud_schedule_runs import wait_for_run as wait_for_schedule_run
from cayu.cli._cloud_schedules import DEFAULT_SCHEDULE_TIMEZONE
from cayu.cli._cloud_service_check import (
    OperatorCheckFailedError,
    add_service_check_arguments,
    service_check,
)
from cayu.cli._cloud_service_health import (
    add_service_health_arguments,
    paused_by_text,
    service_health,
)
from cayu.cli._cloud_service_logs import add_service_logs_arguments, service_logs
from cayu.cli._cloud_service_switch import ServiceStillSwitchingError, send_when_not_switching
from cayu.cli._cloud_session_chains import add_sessions_parser, sessions_command
from cayu.cli._cloud_settings import CloudSettingsError, add_settings_parser, settings_command
from cayu.cli._cloud_task_health import fenced_tasks_warning
from cayu.cli._cloud_team import TEAM_CHANGES, add_team_parser, team_command
from cayu.cli._cloud_tool_guards import AGENT_WRITES as TOOL_GUARD_AGENT_WRITES
from cayu.cli._cloud_tool_guards import WRITES as TOOL_GUARD_WRITES
from cayu.cli._cloud_tool_guards import add_tool_guards_parser, tool_guards_command
from cayu.cli._cloud_writes import CloudWriteError
from cayu.cli._output import note_output_kind, terminal_safe

if TYPE_CHECKING:
    import httpx

_DEPLOYMENT_FAILURES = {"cancelled", "destroyed", "failed"}
_DEPLOYMENT_IN_PROGRESS = {
    "accepted",
    "image_built",
    "image_scanned",
    "policy_compiled",
    "sandbox_template_ready",
    "source_resolved",
}
_DEPLOYMENT_READY = {"smoke_tested", "promoted"}
_DEPLOYMENT_STATUSES = _DEPLOYMENT_FAILURES | _DEPLOYMENT_IN_PROGRESS | _DEPLOYMENT_READY
# `deployment` reads that find the release's Agent from a `dep_...` id without --application.
_RELEASE_ID_ACTIONS = frozenset({"logs", "sbom", "source", "status", "timeline", "wait"})
_SERVICE_FAILURES = {"degraded", "failed", "stopped"}
_SERVICE_IN_PROGRESS = {"deleting", "deploying", "sleeping", "starting", "stopping"}
_SERVICE_READY = {"running"}
# `archived` is readable but never waited on: archive retired the service for good.
_SERVICE_STATUSES = _SERVICE_FAILURES | _SERVICE_IN_PROGRESS | _SERVICE_READY | {"archived"}
# `service` changes Cloud refuses while the service switches; they take `--wait`, like
# `schedule run`.
_SWITCH_REFUSED_SERVICE_ACTIONS = frozenset(
    {"destroy", "pause", "restart", "resume", "sleep", "wake"}
)
# The `runtimes` commands that change a retained runtime artifact.
_RUNTIME_CHANGES = ("hold", "release-hold", "retire")
# The commands that change something, and how each names what it changes: "agent" names an
# Agent by any reference `_application_id` resolves, "agent_slug" by its exact slug (its id), and
# "organization" changes the Organization itself. Each says which Organization it acts in, and
# one that changes an Agent is refused outside the Cloud and Organization the Agent deploys to
# (`_cloud_agent_homes`).
_CHANGING_COMMANDS: dict[tuple[str, ...], str] = {
    ("deploy",): "agent_slug",
    ("applications", "archive"): "agent_slug",
    ("applications", "import"): "agent_slug",
    ("deployment", "promote"): "agent",
    ("deployment", "discard"): "agent",
    ("deployment", "retry"): "agent",
    **{("deployment", action): "agent" for action in DEPLOYMENT_LIFECYCLE_ACTIONS},
    ("rollback",): "agent",
    **{
        ("service", action): "agent"
        for action in (
            "destroy",
            "pause",
            "quarantine",
            "redeploy",
            "restart",
            "resume",
            "sleep",
            "wake",
        )
    },
    # A call to an Agent's own route may change it, as the person.
    ("agent", "call"): "agent",
    ("env", "set"): "agent",
    ("env", "unset"): "agent",
    ("settings", "set"): "agent",
    ("settings", "unset"): "agent",
    ("schedule", "run"): "agent",
    ("data-move", "run"): "agent",
    ("data-move", "resume"): "agent",
    ("compass", "enroll"): "agent_slug",
    ("compass", "disable"): "agent_slug",
    ("compass", "verify"): "agent_slug",
    ("compass", "pass"): "agent_slug",
    ("compass", "findings", "accept"): "agent_slug",
    ("compass", "findings", "dismiss"): "agent_slug",
    **{("compass", "grants", action): "agent_slug" for action in COMPASS_GRANT_WRITES},
    **{("compass", "model-runs", action): "agent_slug" for action in COMPASS_MODEL_RUNS_WRITES},
    **{("compass", "probe", action): "agent_slug" for action in COMPASS_PROBE_WRITES},
    ("compound", "start"): "agent",
    ("compound", "evaluation", "set"): "agent",
    # A mission belongs to one Organization, which a change to it acts in.
    **{("compound", action): "organization" for action in COMPOUND_MISSION_WRITES},
    ("compound", "requests", "answer"): "organization",
    **{("compound", "changes", action): "organization" for action in ("approve", "reject")},
    # A Console project belongs to one Organization. Creating one may open an existing Agent;
    # a first deploy may name a new Agent's slug, which Cloud creates.
    **{("console", action): "organization" for action in CONSOLE_PROJECT_WRITES},
    ("console", "create"): "agent",
    ("console", "deploy"): "agent_slug",
    # A decision on an inbox item acts on the Agent whose item it is.
    **{("inbox", action): "agent" for action in INBOX_DECISIONS},
    # An Agent's address, senders and mail, and the Organization's daily cap.
    **{("email", *action): change for action, change in EMAIL_CHANGES.items()},
    # The Organization's notifications, and the person's own notification email there.
    **{("notifications", *action): "organization" for action in NOTIFICATION_CHANGES},
    # The person's own marks, in the Inbox of the Organization acted in.
    **{("inbox", action): "organization" for action in INBOX_MARKS},
    ("eval", "run"): "agent",
    ("eval", "runs", "cancel"): "agent",
    ("eval", "baseline"): "agent",
    ("api-keys", "create"): "organization",
    ("api-keys", "revoke"): "organization",
    **{("team", action): "organization" for action in TEAM_CHANGES},
    ("team", "set-agent-people"): "agent",
    **{("features", action): "organization" for action in FEATURE_WRITES},
    **{("organizations", "limits", action): "organization" for action in ORGANIZATION_LIMIT_WRITES},
    **{
        ("organizations", "telemetry", action): "organization"
        for action in ORGANIZATION_TELEMETRY_WRITES
    },
    # An exemption changes one Agent's, so its recorded home is checked like other Agent writes.
    **{
        ("organizations", "tool-guards", action): (
            "agent" if action in TOOL_GUARD_AGENT_WRITES else "organization"
        )
        for action in TOOL_GUARD_WRITES
    },
    # Turning an Agent's case review on or off, writing its cases and deciding one change that
    # Agent's.
    **{("cases", action): "agent" for action in CASES_CHANGES},
    # Making, ending or rotating a grant changes one Agent's fork controller.
    **{("reach", action): "agent" for action in REACH_WRITES},
    # An optional --application names the Agent a Gateway change acts on.
    ("gateway", "keys", "create"): "agent",
    **{("gateway", "keys", action): "organization" for action in ("rotate", "restrict", "revoke")},
    ("gateway", "models", "set"): "agent",
    ("gateway", "models", "use"): "agent",
    ("gateway", "models", "reset"): "agent",
    ("gateway", "models", "pin"): "agent",
    ("gateway", "models", "fallback"): "organization",
    ("gateway", "limits", "set"): "agent",
    ("gateway", "limits", "alerts"): "agent",
    ("gateway", "timezone", "set"): "organization",
    **{("gateway", "providers", action): "organization" for action in GATEWAY_PROVIDER_WRITES},
    **{("gateway", "delegations", action): "organization" for action in ("grant", "revoke")},
    **{
        ("connections", action): "organization"
        for action in (
            "add",
            "agents",
            "authorize",
            "connect",
            "rotate",
            "remove",
            "binding",
            "approve",
            "decline",
        )
    },
    # Pointing the GitHub App's webhook at Cloud, and replacing its destination or secret.
    ("connections", "github-events", "enable"): "organization",
    ("connectors", "personal"): "organization",
    ("connections", "bind"): "agent",
    ("connections", "unbind"): "agent",
    ("connections", "run-tool"): "agent",
    # Holding, releasing or retiring a runtime artifact, and setting up or restarting the
    # activity reader, change one Agent.
    **{("runtimes", action): "agent" for action in _RUNTIME_CHANGES},
    **{("activity", "reader", action): "agent" for action in READER_CHANGES},
}
_ORGANIZATION_HELP = (
    "Act in this Organization (its id, one of `cayu cloud organizations`) for this command "
    "only; the login's own Organization stays as `organizations use` set it. Defaults to "
    "CAYU_CLOUD_ORGANIZATION. An Organization API key acts only in its own. Naming it also lets "
    "a command act on an Agent that deploys to another Organization or Cayu Cloud."
)
# `cayu cloud`'s Organization for every command, when `--organization` names none.
_ORGANIZATION_VARIABLE = "CAYU_CLOUD_ORGANIZATION"
# A service or archive wait tolerates this many consecutive throttled, unavailable or 5xx reads.
_SERVICE_POLL_TRANSIENT_LIMIT = 5
_TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}
_CLOUD_DEPLOYMENT_ID = re.compile(r"dep_[a-z0-9]{1,64}")
_PRODUCTION_API_URL = "https://cloud.cayu.ai"
# `login --api-url` keeps each other install's context and login in a directory of its own.
_INSTALLS_DIRECTORY = "installs"
_INSTALL_CONTEXT_FILE = "context.json"
_INSTALL_LOGIN_FILE = "auth.json"
# Cloud's bounds on the breaking Cayu storage revisions one Release acknowledges.
_MAX_STORAGE_REVISION = 1_000_000
_MAX_STORAGE_ACKNOWLEDGEMENTS = 32
_STORAGE_ACKNOWLEDGEMENT_REQUIRED = "storage_breaking_acknowledgement_required"
# Publication failures that a retry of the same Release can get past.
_RETRYABLE_STORAGE_PUBLICATION_FAILURES = frozenset(
    {"storage_migration_state_unknown", "storage_writers_not_stopped"}
)
# Cloud's documented breaking-storage publication failures, reported as `error.code`.
_STORAGE_PUBLICATION_FAILURES = _RETRYABLE_STORAGE_PUBLICATION_FAILURES | {
    _STORAGE_ACKNOWLEDGEMENT_REQUIRED,
    "storage_newer_than_release",
}
_ACKNOWLEDGE_BREAKING_LIST = re.compile(r'"acknowledge_breaking":\s*\[([0-9, ]{1,400})\]')
_ACKNOWLEDGE_BREAKING_FLAG = re.compile(r"--acknowledge-breaking ([0-9]{1,7})\b")
_LEGACY_RETRY_REJECTION = "Only paused or failed deployments can be retried."
# Cloud's refusal to pause or resume an Agent with no service; a Cloud that records a pause for
# an Agent's next deploy refuses only a resume with nothing to resume this way.
_NOT_DEPLOYED = "Application service is not deployed."
# An ISO 8601 time as Cloud answers it, the only form of one shown from a refusal's body.
_TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?")
# Cloud's owner choice for the serving release's unfinished sessions.
_SESSION_POLICIES = ("wait", "block", "proceed")
_DEFAULT_SESSION_WAIT_SECONDS = 900
_MIN_SESSION_WAIT_SECONDS = 60
_MAX_SESSION_WAIT_SECONDS = 3600
_MAX_SESSION_ACKNOWLEDGEMENTS = 200
_MAX_SESSION_ID_LENGTH = 256
_ACKNOWLEDGE_ALL_SESSIONS = "*"
# Publication refusals for unfinished sessions and the tasks the serving worker holds; a
# retry with a new choice gets past them.
_SESSION_PUBLICATION_FAILURES = frozenset(
    {"unfinished_sessions", "sessions_unreadable", "held_tasks"}
)
# Session checks after which Cloud publishes, whatever choice is stored later.
_PASSED_SESSION_CHECKS = frozenset(
    {"clear", "acknowledged", "consented", "unsupported", "not_running"}
)
# A waiting preflight's `waiting_for` (Cloud names sessions, session_read or agent_wake).
_SESSION_WAITING_FOR = re.compile(r"[a-z][a-z0-9_]{0,63}")
# `--evaluated-against none`: the change was evaluated while the Agent had no selected release.
_NO_BASELINE = "none"
# Conflicts that no release of the submitted source can explain, so none is looked up. A
# candidate's refusals are reported before this applies.
_CONFLICTS_WITHOUT_RELEASE = frozenset({"application_archived"})
# Compound brief and requirement IDs and Arena receipt IDs; snapshot roots and receipt
# fingerprints are lowercase SHA-256 digests.
_EVALUATION_ID = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._:-]{0,254}[A-Za-z0-9])?")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class CloudCommandError(RuntimeError):
    """Stable customer-facing Cloud command failure."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


class _CloudDeployCheckError(CloudCommandError):
    """The local deploy check found problems that stop the public service starting."""

    def __init__(self, message: str, *, details: dict[str, object]) -> None:
        super().__init__("deploy_check_failed", message)
        self.details = details.copy()


class _CloudServiceHealthError(CloudApiError):
    """Safe structured Agent service health failure."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        issues: Sequence[dict[str, Any]],
    ) -> None:
        super().__init__(category, message)
        self.issues = [dict(issue) for issue in issues]


class _CloudServicePublicationError(CloudApiError):
    """Cayu Cloud promoted the release but could not publish it to the service."""

    def __init__(
        self,
        publication_error: dict[str, Any],
        *,
        application_id: str | None = None,
        deployment_id: str | None = None,
        recovery_arguments: Sequence[str] = (),
        release: dict[str, Any] | None = None,
    ) -> None:
        app = None if application_id is None else _cloud_application_id(application_id)
        deployment = None if deployment_id is None else _cloud_deployment_id(deployment_id)
        self.details: dict[str, object] = {}
        if app is not None:
            self.details["application"] = app
        if deployment is not None:
            self.details["deployment_id"] = deployment
        parts = [
            publication_error[key] for key in ("message", "detail") if key in publication_error
        ]
        code = publication_error.get("code")
        # A refusal Cloud says no retry of this Release can pass (for example once it is an
        # expired candidate) gets no retry steps; Cloud's hint says what to do instead.
        recovery = None if publication_error.get("retryable") is False else code
        revisions = (
            _requested_storage_acknowledgement(publication_error)
            if recovery == _STORAGE_ACKNOWLEDGEMENT_REQUIRED
            else ()
        )
        flags = [
            item for revision in revisions for item in ("--acknowledge-breaking", str(revision))
        ]
        sessions: list[str] = (
            _session_retry_acknowledgements(publication_error, release) or []
            if recovery in _SESSION_PUBLICATION_FAILURES
            else []
        )
        retry_command = None
        wait_command = None
        if app is not None and deployment is not None:
            command = ["cayu", "cloud", *recovery_arguments, "deployment"]
            suffix = [deployment, "--application", app]
            commands = {
                action: shlex.join([*command, action, *suffix]) for action in ("status", "timeline")
            }
            if revisions:
                retry_command = shlex.join([*command, "retry", *suffix, *flags])
            elif recovery in _RETRYABLE_STORAGE_PUBLICATION_FAILURES:
                retry_command = shlex.join([*command, "retry", *suffix])
            elif sessions:
                retry_command = shlex.join(
                    [
                        *command,
                        "retry",
                        *suffix,
                        *(
                            item
                            for session in sessions
                            for item in ("--acknowledge-session", session)
                        ),
                    ]
                )
            if recovery in _SESSION_PUBLICATION_FAILURES:
                # A retry replaces the Release's choice, so keep a longer wait it had.
                waited = _stored_session_wait_seconds(release)
                wait_command = shlex.join(
                    [
                        *command,
                        "retry",
                        *suffix,
                        "--session-policy",
                        "wait",
                        *(
                            ["--session-wait-seconds", str(waited)]
                            if waited > _DEFAULT_SESSION_WAIT_SECONDS
                            else []
                        ),
                    ]
                )
                commands["retry_wait"] = wait_command
            if retry_command is not None:
                commands["retry"] = retry_command
            self.details["commands"] = commands
        if wait_command is not None:
            unfinished = code in {"unfinished_sessions", "held_tasks"}
            wait_step = (
                "wait for them again" if unfinished else "wait for Cloud to read them"
            ) + f" with `{wait_command}`"
            if retry_command is not None:
                # Cloud's hint names the portal first for older CLIs; give this CLI's steps.
                self.details["acknowledge_sessions"] = sessions
                everyone = sessions == [_ACKNOWLEDGE_ALL_SESSIONS]
                if code == "held_tasks":
                    # `cayu task` takes --context, not the other Cloud flags.
                    context = [
                        item
                        for flag, value in zip(
                            recovery_arguments[::2], recovery_arguments[1::2], strict=False
                        )
                        if flag == "--context"
                        for item in (flag, value)
                    ]
                    settle_command = shlex.join(
                        [
                            "cayu",
                            "task",
                            "fenced",
                            "--application",
                            str(app),
                            *context,
                            "--settle",
                        ]
                    )
                    parts.append(
                        "Let the tasks finish and retry, or accept that "
                        + ("every task the worker holds is" if everyone else "they are")
                        + f" interrupted with `{retry_command}`, or {wait_step}. "
                        "Any unfinished sessions named by the retry may not resume on this "
                        "release. A task held by a worker that has stopped never finishes: "
                        f"use `{settle_command}` for eligible tasks and check any still "
                        "waiting before retrying."
                    )
                    commands["settle_fenced"] = settle_command
                else:
                    parts.append(
                        (
                            "Answer or finish the sessions and retry, or "
                            if unfinished
                            else "Retry once the Agent answers, or "
                        )
                        + f"accept that {'every unfinished session' if everyone else 'they'} "
                        + f"may not resume on this release with `{retry_command}`, or "
                        + f"{wait_step}."
                    )
            else:
                # Without a list of sessions a retry can pass with (Cloud's is missing,
                # invalid or truncated), keep Cloud's hint (the portal's Acknowledge and
                # retry) and add the wait alternative.
                parts.extend(
                    [
                        *([publication_error["hint"]] if "hint" in publication_error else []),
                        f"Or {wait_step}.",
                    ]
                )
        elif revisions:
            # Cloud's hint names its operator tooling; give the customer CLI's own steps.
            self.details["acknowledge_breaking"] = list(revisions)
            parts.append(
                "A breaking migration stops the previous release while the database migrates, "
                "until this release starts, and releases built with the older Cayu can't be "
                "rolled back to afterwards. To proceed, "
                + (f"run `{retry_command}`, or " if retry_command is not None else "")
                + f"run `cayu cloud deploy` again with `{' '.join(flags)}`."
            )
        elif "hint" in publication_error:
            parts.append(publication_error["hint"])
        required = _required_breaking(publication_error)
        if (
            publication_error.get("retryable") is not False
            and not revisions
            and (sessions or not publication_error.get("acknowledge_sessions"))
        ):
            # `deploy` of the same source finds this Release and retries its publication,
            # given the acknowledgements Cloud asks for. A breaking refusal says so above.
            deploy_command = shlex.join(
                [
                    "cayu",
                    "cloud",
                    *recovery_arguments,
                    "deploy",
                    *(
                        item
                        for revision in required
                        for item in ("--acknowledge-breaking", str(revision))
                    ),
                    *(item for session in sessions for item in ("--acknowledge-session", session)),
                ]
            )
            parts.append(f"Deploying the same source again with `{deploy_command}` retries it.")
        super().__init__(
            "service_publication_failed",
            " ".join(parts),
            code=code
            if code in _STORAGE_PUBLICATION_FAILURES or code in _SESSION_PUBLICATION_FAILURES
            else None,
        )
        self.publication_error = publication_error.copy()


class _CloudRetrySubmissionError(CloudApiError):
    def __init__(self, cause: CloudApiError, *, deployment_id: str, retry_key: str):
        super().__init__(
            cause.category,
            str(cause),
            status_code=cause.status_code,
            transport_error=cause.transport_error,
            request=cause.request,
        )
        self.details = {"deployment_id": deployment_id, "retry_idempotency_key": retry_key}


class _CloudPromotionConflictError(CloudApiError):
    """Cloud refused the CLI's promote and has not promoted the release since."""

    def __init__(
        self,
        cause: CloudApiError,
        *,
        application_id: str,
        deployment_id: str,
        recovery_arguments: Sequence[str],
        status: str,
    ) -> None:
        reason = f" Cayu Cloud said: {cause.detail}" if cause.detail is not None else ""
        super().__init__(
            "deployment_promotion_conflict",
            f"Cayu Cloud refused to promote this release and has not promoted it.{reason}",
            status_code=cause.status_code,
            detail=cause.detail,
        )
        self.details: dict[str, object] = {"status": status}
        app = _cloud_application_id(application_id)
        deployment = _cloud_deployment_id(deployment_id)
        if app is not None:
            self.details["application"] = app
        if deployment is not None:
            self.details["deployment_id"] = deployment
        if app is not None and deployment is not None:
            command = ["cayu", "cloud", *recovery_arguments, "deployment"]
            suffix = [deployment, "--application", app]
            self.details["commands"] = {
                action: shlex.join([*command, action, *suffix])
                for action in ("status", "timeline", "promote")
            }


class _CloudDeploymentFailureError(CloudApiError):
    """Safe structured Cayu Cloud deployment failure."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        failure: _CloudDeploymentFailure,
        details: dict[str, object],
    ) -> None:
        super().__init__(category, message)
        self.failure = failure.copy()
        self.details = details.copy()


class _CloudDeploymentDiagnosticUnavailableError(CloudApiError):
    def __init__(self, details: dict[str, object]) -> None:
        super().__init__(
            "deployment_failed", f"Deployment reached terminal status: {details['status']}"
        )
        self.details = details


class _CloudDeploymentStillRunningError(CloudApiError):
    """A local wait ended while Cayu Cloud retained the deployment operation."""

    def __init__(
        self,
        *,
        application_id: str,
        deployment_id: str,
        recovery_arguments: Sequence[str] = (),
        status: str,
        last_issue: str | None = None,
        waited_seconds: float | None = None,
    ) -> None:
        self.application_id = _cloud_application_id(application_id)
        self.deployment_id = _cloud_deployment_id(deployment_id)
        self.recovery_arguments = tuple(recovery_arguments)
        self.status = status if status in _DEPLOYMENT_IN_PROGRESS else "processing"
        self.last_issue = last_issue
        self.waited_seconds = waited_seconds
        message = "Cayu Cloud is still processing this deployment."
        if waited_seconds is not None:
            # Name what the wait was for, so a wait that ends is never a mystery.
            named = "the Release" if self.deployment_id is None else f"Release {self.deployment_id}"
            message = (
                f"Cayu Cloud is still processing {named} (`{self.status}`); the CLI stopped "
                f"waiting after {waited_seconds:.0f}s, and Cloud keeps working on it."
            )
        if last_issue is not None:
            message = f"{message} Last report: {last_issue}"
        super().__init__("deployment_still_running", message)

    def public_details(self) -> dict[str, object]:
        details: dict[str, object] = {"status": self.status}
        if self.waited_seconds is not None:
            details["waited_seconds"] = round(self.waited_seconds)
        if self.last_issue is not None:
            details["last_issue"] = self.last_issue
        if self.application_id is not None:
            details["application"] = self.application_id
        if self.deployment_id is not None:
            details["deployment_id"] = self.deployment_id
        if self.application_id is not None and self.deployment_id is not None:
            command = ["cayu", "cloud", *self.recovery_arguments, "deployment"]
            suffix = [self.deployment_id, "--application", self.application_id]
            details["commands"] = {
                action: shlex.join([*command, action, *suffix])
                for action in ("status", "timeline", "wait")
            }
        return details


class _CloudReleaseNotSelectedError(CloudApiError):
    """A promoted Release the Agent no longer selects, so its service won't run it.

    `deploy` finds one when unchanged source resolves to it and Cloud refuses to select it
    (``reason``, Cloud's), and `deployment wait --live` when it is asked to wait for one.
    """

    def __init__(
        self,
        *,
        application_id: str,
        deployment_id: str,
        current_deployment_id: object,
        recovery_arguments: Sequence[str] = (),
        reason: str | None = None,
    ) -> None:
        app = _cloud_application_id(application_id)
        deployment = _cloud_deployment_id(deployment_id)
        current = (
            _cloud_deployment_id(current_deployment_id)
            if isinstance(current_deployment_id, str)
            else None
        )
        selected = (
            f"the Agent's selected Release is {current}"
            if current is not None
            else "the Agent has no selected Release"
        )
        message = (
            f"This source is already Release {deployment or 'in Cayu Cloud'}, but {selected} "
            f"and Cayu Cloud can't select the reused one: {reason.rstrip('.')}. To build a "
            "new Release, change the source or `version` in cayu-cloud.toml."
            if reason is not None
            else f"{'The Release' if deployment is None else f'Release {deployment}'} was "
            f"promoted, but {selected}, so the Agent's service won't run it. Select it again "
            "with `cayu cloud rollback`."
        )
        super().__init__("release_not_selected", message)
        self.details: dict[str, object] = {"current_deployment_id": current}
        if app is not None:
            self.details["application"] = app
        if deployment is not None:
            self.details["deployment_id"] = deployment
        if app is not None and deployment is not None:
            command = ["cayu", "cloud", *recovery_arguments]
            self.details["commands"] = {
                "status": shlex.join([*command, "service", "status", "--application", app]),
            }
            if reason is None:
                self.details["commands"]["rollback"] = shlex.join(
                    [*command, "rollback", deployment, "--application", app, "--wait"]
                )


class _CloudReleaseSupersededError(CloudApiError):
    """Cloud selected another Release while this one waited for unfinished sessions."""

    def __init__(
        self,
        message: str,
        *,
        application_id: str,
        deployment_id: str,
        recovery_arguments: Sequence[str] = (),
        status: str = "smoke_tested",
    ) -> None:
        # Only a Release selected before can be selected again with a rollback.
        remedy = (
            "select it again with `cayu cloud rollback`"
            if status == "promoted"
            else "change `version` in cayu-cloud.toml and deploy again"
        )
        super().__init__(
            "release_superseded",
            f"{message} Cayu Cloud won't publish this Release, and the Agent keeps the one it "
            f"selected. To serve this source, {remedy}.",
        )
        self.details: dict[str, object] = {"status": status}
        app = _cloud_application_id(application_id)
        deployment = _cloud_deployment_id(deployment_id)
        if app is not None:
            self.details["application"] = app
        if deployment is not None:
            self.details["deployment_id"] = deployment
        if app is not None and deployment is not None:
            command = ["cayu", "cloud", *recovery_arguments, "deployment"]
            suffix = [deployment, "--application", app]
            commands = {
                action: shlex.join([*command, action, *suffix]) for action in ("status", "timeline")
            }
            if status == "promoted":
                commands["rollback"] = shlex.join(
                    ["cayu", "cloud", *recovery_arguments, "rollback", *suffix, "--wait"]
                )
            self.details["commands"] = commands


class _CloudSessionChoiceNotAppliedError(CloudApiError):
    """Cloud kept a more permissive session choice than the command asked for."""

    def __init__(
        self,
        not_applied: dict[str, Any],
        *,
        application_id: str,
        deployment_id: str,
        recovery_arguments: Sequence[str] = (),
    ) -> None:
        super().__init__(
            "session_choice_not_applied",
            f"{not_applied['message']} That choice may let it replace the serving release "
            "over unfinished sessions this command's choice would have kept.",
        )
        self.details: dict[str, object] = {"not_applied": not_applied}
        app = _cloud_application_id(application_id)
        deployment = _cloud_deployment_id(deployment_id)
        if app is not None:
            self.details["application"] = app
        if deployment is not None:
            self.details["deployment_id"] = deployment
        if app is not None and deployment is not None:
            command = ["cayu", "cloud", *recovery_arguments, "deployment"]
            suffix = [deployment, "--application", app]
            self.details["commands"] = {
                action: shlex.join([*command, action, *suffix]) for action in ("status", "timeline")
            }


def _report_not_applied(
    not_applied: dict[str, Any] | None,
    *,
    application_id: str,
    deployment_id: str,
    recovery_arguments: Sequence[str],
    already_selected: bool,
) -> dict[str, Any] | None:
    """Fail on a more permissive kept choice, or report what Cloud didn't apply.

    A Release Cloud selected before the command publishes under its choice whatever the
    command does, so only stderr says so; otherwise a more permissive kept choice fails.
    """

    if not_applied is None:
        return None
    if not_applied.get("more_permissive") and not already_selected:
        raise _CloudSessionChoiceNotAppliedError(
            not_applied,
            application_id=application_id,
            deployment_id=deployment_id,
            recovery_arguments=recovery_arguments,
        )
    print(f"cayu cloud: {not_applied['message']}", file=sys.stderr)
    return not_applied


class _CloudArchiveStillRunningError(CloudApiError):
    """A local wait ended while Cayu Cloud keeps retiring the archived Agent."""

    def __init__(
        self,
        *,
        application_id: str,
        operation: dict[str, Any],
        recovery_arguments: Sequence[str] = (),
    ) -> None:
        super().__init__(
            "archive_still_running",
            "Cayu Cloud is still archiving this Agent; it continues without the CLI.",
        )
        self.application_id = application_id
        self.recovery_arguments = tuple(recovery_arguments)
        self.status = str(operation.get("status"))
        blockers = operation.get("blockers")
        self.blockers = [
            {"code": str(item.get("code")), "message": str(item.get("message"))}
            for item in (blockers if isinstance(blockers, list) else [])
            if isinstance(item, dict)
        ]

    def public_details(self) -> dict[str, object]:
        return {
            "application": self.application_id,
            "blockers": self.blockers,
            "commands": {
                "status": shlex.join(
                    [
                        "cayu",
                        "cloud",
                        *self.recovery_arguments,
                        "applications",
                        "archive-status",
                        self.application_id,
                    ]
                )
            },
            "status": self.status,
        }


class _CloudServiceStillRunningError(CloudApiError):
    """A local wait ended while Cayu Cloud retained a service operation."""

    def __init__(
        self,
        *,
        application_id: str,
        deleting: bool,
        recovery_arguments: Sequence[str] = (),
        status: str,
        waited_seconds: float | None = None,
        last_issue: str | None = None,
        waiting_for: str | None = None,
    ) -> None:
        message = (
            "Cayu Cloud is still deleting this Agent service."
            if deleting
            else "Cayu Cloud is still starting this Agent service."
        )
        if waited_seconds is not None:
            message = f"{message[:-1]} after {waited_seconds:.0f}s."
        if waiting_for is not None:
            # Name what the wait was for, so a wait that ends is never a mystery.
            message = f"{message} The CLI was waiting for {waiting_for}."
        if last_issue is not None:
            message = f"{message} Last report: {last_issue}"
        super().__init__(
            "service_deletion_still_running" if deleting else "service_still_starting",
            message,
        )
        self.application_id = _cloud_application_id(application_id)
        self.recovery_arguments = tuple(recovery_arguments)
        self.status = status if status in _SERVICE_IN_PROGRESS else "processing"
        self.waited_seconds = waited_seconds
        self.last_issue = last_issue

    def public_details(self) -> dict[str, object]:
        details: dict[str, object] = {"status": self.status}
        if self.waited_seconds is not None:
            details["waited_seconds"] = round(self.waited_seconds)
        if self.last_issue is not None:
            details["last_issue"] = self.last_issue
        if self.application_id is not None:
            details["application"] = self.application_id
            details["commands"] = {
                "status": shlex.join(
                    [
                        "cayu",
                        "cloud",
                        *self.recovery_arguments,
                        "service",
                        "status",
                        "--application",
                        self.application_id,
                    ]
                )
            }
        return details


def _cloud_deployment_id(value: str) -> str | None:
    return value if _CLOUD_DEPLOYMENT_ID.fullmatch(value) is not None else None


def _cloud_application_id(value: str) -> str | None:
    return value if is_application_slug(value) else None


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise CloudCommandError("invalid_input", message)


def add_cloud_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "cloud",
        help="Manage Cayu Cloud.",
        description="Manage Cayu Cloud.",
    )
    _configure_parser(parser)


def run_cloud(arguments: argparse.Namespace) -> int:
    return _run_cloud(arguments)


def run_cloud_cli(arguments: Sequence[str]) -> int:
    from cayu.cli._cursor_arguments import attach_cursor_values

    try:
        parser = _build_parser()
        parsed = parser.parse_args(attach_cursor_values(parser, arguments))
    except (
        CloudApiError,
        CloudAuthError,
        CloudCommandError,
        KeyError,
        OSError,
        ValueError,
    ) as exc:
        return _cloud_failure(exc)
    return _run_cloud(parsed)


def _run_cloud(arguments: argparse.Namespace) -> int:
    # A command with its own text output (`settings`) prints JSON only with `--json`.
    render = None if getattr(arguments, "json", False) else arguments._cloud_render
    try:
        result = _execute(arguments)
    except (
        CloudApiError,
        CloudAuthError,
        CloudCommandError,
        KeyError,
        OSError,
        ValueError,
    ) as exc:
        return _cloud_failure(
            exc, render=None if render is None else arguments._cloud_render_failure
        )
    # A command that succeeded but whose outcome a script should branch on (a data move
    # that wasn't clean) says which status to exit with; it isn't printed.
    exit_status = result.pop("_exit_status", 0)
    # A renderer answers None for a result it has no text for, which prints the JSON envelope.
    text = None if render is None else render(result)
    if text is not None:
        note_output_kind("text")
        # A command that printed its output as it went (`service logs --follow`) renders "".
        if text:
            print(text)
        return exit_status
    note_output_kind("json")
    # What only the text says (an approval's grant as reviewed) never reaches the JSON.
    result.pop("_text_only", None)
    print(json.dumps({"ok": True, **result}, sort_keys=True))
    return exit_status


def _cloud_failure(
    exc: Exception, *, render: Callable[[dict[str, Any]], str | None] | None = None
) -> int:
    if isinstance(exc, (CloudApiError, CloudAuthError, CloudCommandError)):
        category, message = exc.category, str(exc)
    elif isinstance(exc, OSError):
        category = "local_state_unavailable"
        message = "Could not update local Cayu Cloud state."
    elif isinstance(exc, KeyError):
        category = "api_response_invalid"
        message = "Cayu Cloud API response is missing required data."
    else:
        category, message = "invalid_input", str(exc)
    error: dict[str, object] = {"category": category, "message": message}
    if isinstance(exc, CloudApiError) and exc.code is not None:
        error["code"] = exc.code
    if isinstance(exc, CloudApiError) and exc.transport_error is not None:
        error["transport_error"] = exc.transport_error
        error["request"] = exc.request
    if isinstance(exc, CloudSourceInputsError):
        error.update({"path": exc.path, "reason": exc.reason, "hint": exc.hint})
    if isinstance(
        exc,
        (
            _CloudDeploymentDiagnosticUnavailableError,
            _CloudDeploymentFailureError,
            _CloudPromotionConflictError,
            _CloudReleaseNotSelectedError,
            _CloudReleaseSupersededError,
            _CloudRetrySubmissionError,
            _CloudSessionChoiceNotAppliedError,
            SbomDownloadError,
            ScheduleRunsError,
        ),
    ):
        error.update(exc.details)
    if isinstance(exc, _CloudDeploymentFailureError):
        error["failure"] = exc.failure
    if isinstance(
        exc,
        (
            _CloudDeployCheckError,
            _CloudRepositoryRefusalError,
            KeptChangeRefusalError,
            AgentOrganizationError,
            CompassWriteError,
            CloudWriteError,
            DelegationError,
            ConsoleError,
            CloudSettingsError,
            CloudEvalError,
            ConnectionCheckFailedError,
            OperatorCheckFailedError,
            ServiceStillSwitchingError,
            SourceDownloadError,
            DatabaseRefusalError,
            ChangePullError,
        ),
    ):
        error.update(exc.details)
    if isinstance(
        exc,
        (
            _CloudArchiveStillRunningError,
            _CloudDeploymentStillRunningError,
            _CloudServiceStillRunningError,
            AgentDataTransferFailedError,
            AgentDataTransferStillRunningError,
        ),
    ):
        error.update(exc.public_details())
    if isinstance(exc, _CloudServiceHealthError):
        error["issues"] = exc.issues
    if isinstance(exc, _CloudServicePublicationError):
        error.update(exc.details)
        error["publication_error"] = exc.publication_error
    # A renderer answers None for a failure it has no text for, which prints the JSON envelope.
    text = None if render is None else render(error)
    if text is not None:
        note_output_kind("text")
        print(text, file=sys.stderr)
        return 2
    note_output_kind("json")
    print(
        json.dumps(
            {"error": error, "ok": False},
            sort_keys=True,
        )
    )
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = _JsonArgumentParser(prog="cayu cloud", description="Manage Cayu Cloud.")
    _configure_parser(parser)
    return parser


def _configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(
        _cloud_change=None,
        _cloud_preflight=None,
        _cloud_render=None,
        _cloud_render_failure=None,
        timeout_seconds_given=False,
    )
    parser.add_argument("--api-key-file", type=Path, help="Defaults to context.")
    parser.add_argument("--context", type=Path, help="Private Cayu Cloud context JSON.")
    parser.add_argument("--evidence-dir", type=Path)
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_finite_seconds,
        default=30.0,
        action=_TimeoutSecondsGiven,
        help=(
            "How long each request waits for Cayu Cloud's answer (default 30). Without it, a "
            f"read of Compass or Compound waits {CLOUD_READ_HOLD_LIMIT_SECONDS:g}, how long "
            "Cloud may hold it while the product wakes; given, it bounds every request."
        ),
    )
    parser.add_argument(
        "--organization", dest="intended_organization", metavar="ORG_ID", help=_ORGANIZATION_HELP
    )
    commands = parser.add_subparsers(dest="command", required=True)

    login = commands.add_parser(
        "login",
        help="Sign in through WorkOS.",
        description=(
            "Sign in to Cayu Cloud through WorkOS in a web browser. Behind a proxy or a "
            "sandbox allowlist, run `cayu cloud hosts` first: it lists the hosts to allow, the "
            "Cayu Cloud address and the sign-in host it names, without a login."
        ),
    )
    login.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the verification URL and code without opening a browser.",
    )
    login.add_argument(
        "--api-url",
        type=_install_api_url,
        metavar="URL",
        help=(
            "Sign in to the Cayu Cloud install at URL (where its portal opens) instead of "
            "production, and select a context for it."
        ),
    )
    login.add_argument(
        "--organization",
        metavar="ORG_ID",
        help=(
            "Act in this Organization (one of `cayu cloud organizations`) once signed in, "
            "whichever one the browser sign-in chose."
        ),
    )
    organizations = commands.add_parser(
        "organizations",
        help="List your Organizations, or choose the one to act in.",
        description=(
            "List the Cayu Cloud Organizations you belong to, with your role in each and which "
            "one this login acts in (`current`). `organizations use ORG_ID` makes the login act "
            "in another of them, without a new browser sign-in. Needs `cayu cloud login`; an "
            "Organization API key belongs to one Organization."
        ),
    )
    organization_commands = organizations.add_subparsers(dest="organization_command")
    use = organization_commands.add_parser(
        "use",
        help="Act in another of your Organizations.",
        description="Make the saved login act in ORG_ID, one of your Organizations.",
    )
    use.add_argument("organization_id", metavar="ORG_ID")
    add_organization_limits_parser(organization_commands)
    add_organization_telemetry_parser(organization_commands)
    add_tool_guards_parser(organization_commands)
    commands.add_parser(
        "logout",
        help="Delete the local login.",
        description="Delete the local interactive Cayu Cloud login.",
    )
    commands.add_parser(
        "whoami",
        help="Show the current user and Organization.",
        description="Show the current Cayu Cloud user and Organization.",
    )

    applications = commands.add_parser(
        "applications",
        help="List, show, archive, export or import deployed Agent applications.",
        description=(
            "List Agent applications deployed in the selected Cayu Cloud, archive one, or "
            "export one's database and /data files and import them into another."
        ),
    )
    application_commands = applications.add_subparsers(
        dest="application_command",
        required=True,
    )
    application_list = application_commands.add_parser(
        "list",
        help="List Agent applications and their selected releases.",
        description="List Agent applications and their selected releases.",
    )
    application_list.add_argument(
        "--lifecycle",
        choices=("active", "archived", "all"),
        default="active",
        help="Active Agents by default; archived also lists Agents being archived.",
    )
    archive = application_commands.add_parser(
        "archive",
        help="Archive an Agent for good, keeping its data and history.",
        description=(
            "Archive an Agent: stop its service, schedules and ingress for good and keep its "
            "Releases, configuration, data and history. Requires an organization "
            "administrator login and can't be undone. Without --expected-revision it shows "
            "the Agent and asks for its slug at a terminal before archiving."
        ),
    )
    archive.add_argument("application", type=_application_slug, help="The exact Agent slug.")
    archive.add_argument(
        "--expected-revision",
        type=int,
        help=(
            "The Agent revision the decision was made on (`applications archive-status`); "
            "archives without asking, as a script needs."
        ),
    )
    archive.add_argument("--idempotency-key", help="Defaults to one derived from the revision.")
    archive.add_argument("--no-wait", action="store_true", help="Return once requested.")
    archive.add_argument("--poll-seconds", type=_positive_finite_seconds, default=5.0)
    archive.add_argument("--wait-seconds", type=_positive_finite_seconds, default=900.0)
    archive_status = application_commands.add_parser(
        "archive-status",
        help="Show an Agent's lifecycle, revision and archive progress.",
        description="Show an Agent's lifecycle, revision and archive progress.",
    )
    archive_status.add_argument("application", type=_application_slug)
    add_data_transfer_parsers(
        application_commands, application=_application_slug, seconds=_positive_finite_seconds
    )
    application_show = application_commands.add_parser(
        "show",
        help="Show an Agent's selected release and when it last served a request.",
        description=(
            "Show an Agent's selected release (when it was selected, its source revision and "
            "the Cayu runtime its image is built with), when it last served a request, and any "
            "candidate or in-flight release."
        ),
    )
    application_show.add_argument(
        "application_positional",
        nargs="?",
        metavar="APPLICATION",
        help="The Agent's slug or name; the same as --application.",
    )
    application_show.add_argument("--application", help=APPLICATION_HELP)
    _add_release_output_argument(application_show, render_application)

    context = commands.add_parser(
        "context",
        help="Select or inspect a private connection context.",
        description="Select or inspect the private Cayu Cloud connection context.",
    )
    context_commands = context.add_subparsers(dest="context_command", required=True)
    context_use = context_commands.add_parser(
        "use",
        description="Select a private Cayu Cloud context file for later commands.",
    )
    context_use.add_argument("context_path", type=Path)
    context_commands.add_parser(
        "show",
        description="Show the selected context without exposing its API key.",
    )
    context_commands.add_parser(
        "clear",
        description="Forget the selected Cayu Cloud context on this machine.",
    )

    commands.add_parser(
        "doctor",
        help="Verify authentication and API access.",
        description="Verify authentication and API access to the selected Cayu Cloud.",
    )
    add_hosts_parser(commands)

    initialize = commands.add_parser(
        "init",
        help="Generate cayu-cloud.toml.",
        description=(
            "Generate cayu-cloud.toml from a Python Agent project. For a `cayu serve` web "
            "process, also add the cayu server extra and the environment Developer "
            "dashboard auth target to pyproject.toml when they are missing; an existing "
            "auth target is never replaced. With --check, write nothing and say whether the "
            "existing cayu-cloud.toml is valid, as `cayu cloud deploy` would read it, without "
            "a login or an upload."
        ),
    )
    initialize.add_argument("path", nargs="?", default=Path("."), type=Path)
    initialize.add_argument(
        "--force",
        action="store_true",
        help=(
            "Replace an existing cayu-cloud.toml. What init doesn't generate is kept: home, "
            "[env], [storage], [webhooks], [operator_check], [[schedules]] and "
            "[session_replacement]; the result names what was kept and any generated field "
            "it wrote differently."
        ),
    )
    initialize.add_argument(
        "--schedule",
        action="append",
        default=[],
        metavar="NAME=EXPRESSION=COMMAND",
        help=(
            "Add a [[schedules]] entry (repeatable), for example "
            "'digest=cron(0 8 * * ? *)=python -m agent digest'. With --force, one with the "
            "name of a kept schedule replaces it."
        ),
    )
    initialize.add_argument(
        "--schedule-timezone",
        metavar="ZONE",
        help=(
            "The IANA time zone the --schedule cron() expressions are read in, such as "
            "America/Los_Angeles, so they fire at the same local time all year (default UTC)."
        ),
    )
    initialize.add_argument(
        "--check",
        action="store_true",
        help=(
            "Write nothing: check the existing cayu-cloud.toml with the deploy's own loader "
            "and Cloud's schedule rules, and run the deploy check's file checks. It doesn't "
            "boot the project; `cayu check --deploy` does."
        ),
    )

    deploy = commands.add_parser(
        "deploy",
        help="Publish an immutable Agent release.",
        description=(
            "Publish and activate an immutable Agent release from a local directory, or "
            "stage it as a candidate release with --no-promote. A GitHub repository "
            "(OWNER/NAME or its URL) is built by Cayu Cloud through one of the "
            "Organization's GitHub App connections."
        ),
    )
    deploy.add_argument(
        "source",
        nargs="?",
        default=".",
        help="A local directory (default .), or a GitHub repository as OWNER/NAME or its URL.",
    )
    deploy.add_argument(
        "--manifest",
        "--manifest-path",
        dest="manifest",
        type=Path,
        help=(
            "The cayu-cloud.toml to deploy, relative to the source (default cayu-cloud.toml); "
            "in a repository, a path such as agents/desk/cayu-cloud.toml."
        ),
    )
    deploy.add_argument(
        "--ref",
        help=(
            "A repository's branch, tag or commit, which Cloud resolves once (default: the "
            "repository's default branch)."
        ),
    )
    deploy.add_argument(
        "--revision",
        help="A repository's exact 40-character commit, instead of --ref.",
    )
    deploy.add_argument(
        "--connection",
        metavar="NAME",
        help=(
            "The GitHub App connection Cloud reads the repository through; needed only when "
            "more than one is available to the Agent."
        ),
    )
    deploy.add_argument(
        "--application",
        type=_application_slug,
        help=(
            "Create or update this application slug; defaults to the application "
            "declared in cayu-cloud.toml. For a repository that a Cayu Cloud with repository "
            "builds builds, the manifest's Agent is used and this must match it; an older "
            "Cloud takes it as for a local directory."
        ),
    )
    deploy.add_argument(
        "--no-wait",
        action="store_true",
        help="Return once Cayu Cloud accepts the release, without following it.",
    )
    deploy.add_argument(
        "--no-wait-live",
        action="store_true",
        help=(
            "Return once the release is promoted, without waiting for the Agent's service to "
            "run it."
        ),
    )
    _add_candidate_arguments(deploy)
    deploy.add_argument(
        "--retry-failed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retry a replayed Cloud-side terminal failure with a fresh submission key (default: enabled).",
    )
    deploy.add_argument(
        "--skip-deploy-check",
        action="store_true",
        help=(
            "Upload even when the local `cayu check --deploy` finds problems that stop a "
            "public service starting on Cayu Cloud."
        ),
    )
    deploy.add_argument(
        "--paused",
        action="store_true",
        help=(
            "Pause the Agent's worker and schedules before uploading, so the release starts "
            "with them paused while its web process serves; `service resume` starts them. "
            "Pausing also stops the worker of a release already running. Needs a Cayu Cloud "
            "that can pause an Agent that isn't deployed."
        ),
    )
    deploy.add_argument(
        "--no-git-provenance",
        action="store_true",
        help=(
            "Don't send where a local directory's source came from in git (the commit, the "
            "branch, the remote it pushes to without credentials, and whether the uploaded "
            "files have uncommitted changes), which a deploy from a git checkout sends to a "
            "Cayu Cloud that records it."
        ),
    )
    _add_acknowledge_breaking_argument(deploy)
    add_acknowledge_dropped_change_argument(deploy)
    _add_session_choice_arguments(deploy)
    deploy.add_argument("--poll-seconds", type=_positive_finite_seconds, default=5.0)
    deploy.add_argument("--wait-seconds", type=_positive_finite_seconds, default=1800.0)
    deploy.set_defaults(_cloud_preflight=_preflight_deploy_wait)

    deployment = commands.add_parser(
        "deployment",
        help="Inspect or operate an immutable release.",
        description=(
            "Inspect, wait for, promote, discard, retry, cancel, resume or destroy one "
            "immutable Agent release."
        ),
    )
    deployment_commands = deployment.add_subparsers(
        dest="deployment_command",
        required=True,
    )
    deployment_list = deployment_commands.add_parser(
        "list",
        description=(
            "List an Agent's releases, newest first, with their status, when each was "
            "created and selected, its source revision and Cayu runtime."
        ),
    )
    deployment_list.add_argument("--application", required=True, help=APPLICATION_HELP)
    deployment_list.add_argument(
        "--limit",
        type=_positive_whole_number,
        default=_DEFAULT_RELEASE_LIMIT,
        metavar="N",
        help=f"The newest N releases (default {_DEFAULT_RELEASE_LIMIT}).",
    )
    _add_release_output_argument(deployment_list, render_releases)
    deployment_descriptions = {
        "logs": "Read structured publication logs for one release.",
        "status": "Show the current publication status of one release.",
        "timeline": "Show the publication milestones for one release.",
        "wait": (
            "Wait until one release is promotable or terminal, or with --live until the "
            "Agent's service runs it."
        ),
        "promote": (
            "Select a smoke-tested release for its Agent application. A candidate release "
            "is published instead: Cloud prepares, selects and publishes it while the Agent "
            "still selects the release it was evaluated against."
        ),
        "discard": "Discard a candidate release so it is never published.",
        "retry": "Create a new immutable release attempt from retained source.",
        "source": (
            "Download the source bundle `cayu cloud deploy` uploaded for one release, verify "
            "its digest, and extract it into a new or empty directory, or with --archive keep "
            "the .tar.gz itself."
        ),
        "sbom": (
            "Download the CycloneDX SBOM one release's image build recorded (the file SBOM "
            "admission scanned, with every package), verify its digest, and save it to a new "
            "file."
        ),
    }
    for action, description in deployment_descriptions.items():
        operation = deployment_commands.add_parser(action, description=description)
        operation.add_argument("deployment_id")
        if action in _RELEASE_ID_ACTIONS:
            operation.add_argument(
                "--application",
                help="The Agent the release belongs to; a dep_... id finds it on its own.",
            )
        else:
            operation.add_argument("--application", required=True, help=APPLICATION_HELP)
        if action == "retry":
            operation.add_argument("--idempotency-key")
            _add_acknowledge_breaking_argument(operation)
        if action in {"promote", "retry"}:
            _add_control_acknowledgement(operation)
            _add_session_choice_arguments(operation)
            operation.set_defaults(_cloud_preflight=_preflight_acknowledgements)
        if action == "source":
            operation.add_argument(
                "--output",
                type=Path,
                required=True,
                help=(
                    "The directory to extract into (created if missing; it must be empty), or "
                    "with --archive the new .tar.gz file."
                ),
            )
            operation.add_argument(
                "--archive",
                action="store_true",
                help="Write the verified .tar.gz to --output instead of extracting it.",
            )
            _add_release_output_argument(operation, render_source)
        if action == "sbom":
            operation.add_argument(
                "--output",
                type=Path,
                default=None,
                metavar="FILE",
                help="The new file to write (default RELEASE.cdx.json in this directory).",
            )
            _add_release_output_argument(operation, render_sbom)
        if action == "logs":
            operation.add_argument("--diagnostic-offset", type=_diagnostic_offset, default=None)
            operation.add_argument("--diagnostic-limit", type=_diagnostic_limit, default=None)
        if action == "wait":
            operation.add_argument(
                "--live",
                action="store_true",
                help=(
                    "Also wait until the Agent's service runs the release, or report why it can't."
                ),
            )
            operation.add_argument("--poll-seconds", type=_positive_finite_seconds, default=5.0)
            operation.add_argument("--wait-seconds", type=_positive_finite_seconds, default=1800.0)
            operation.set_defaults(_cloud_preflight=_preflight_wait)
    add_deployment_lifecycle_parsers(
        deployment_commands,
        application_help=APPLICATION_HELP,
        seconds=_positive_finite_seconds,
        preflight_wait=_preflight_switch_wait,
    )

    rollback = commands.add_parser(
        "rollback",
        help="Select an earlier immutable release.",
        description="Select an earlier immutable release and recreate the Agent service.",
    )
    rollback.add_argument("deployment_id")
    rollback.add_argument("--application", required=True, help=APPLICATION_HELP)
    rollback.add_argument(
        "--wait",
        action="store_true",
        help=(
            "Wait until the Agent service runs the selected release, and report Cloud's "
            "publication failure if it refuses it."
        ),
    )
    _add_control_acknowledgement(rollback)
    _add_session_choice_arguments(rollback)
    rollback.add_argument("--poll-seconds", type=_positive_finite_seconds, default=5.0)
    rollback.add_argument("--wait-seconds", type=_positive_finite_seconds, default=1800.0)
    rollback.set_defaults(_cloud_preflight=_preflight_rollback_wait)

    runtimes = commands.add_parser(
        "runtimes",
        help="Inspect, hold, release or retire retained runtime artifacts.",
        description=(
            "Inspect the immutable runtime artifacts Cloud retains for an Agent, and change "
            "one's lifecycle: hold it so it is never retired, release that hold, or retire it "
            "now. Cloud lets the Organization's developers and admins change them."
        ),
    )
    runtime_commands = runtimes.add_subparsers(dest="runtime_command", required=True)
    runtime_list = runtime_commands.add_parser(
        "list",
        description="List retained runtime artifacts for an Agent application.",
    )
    runtime_list.add_argument("--application", required=True, help=APPLICATION_HELP)
    runtime_status = runtime_commands.add_parser(
        "status",
        description="Show one retained runtime artifact and its lifecycle state.",
    )
    runtime_status.add_argument("artifact_id")
    runtime_status.add_argument("--application", required=True, help=APPLICATION_HELP)
    for action, summary in (
        ("hold", "Keep the artifact from being retired, with a reason Cloud records."),
        ("release-hold", "Release the artifact's hold, so it can be retired again."),
        ("retire", "Retire the artifact now."),
    ):
        change = runtime_commands.add_parser(action, help=summary, description=summary)
        change.add_argument("artifact_id", help="The runtime artifact's id.")
        change.add_argument("--application", required=True, help=APPLICATION_HELP)
        if action == "hold":
            change.add_argument("--reason", required=True, help="Why it must be kept.")

    service = commands.add_parser(
        "service",
        help="Operate long-horizon Agent infrastructure.",
        description="Operate the long-running web, worker, and schedule infrastructure.",
    )
    service_commands = service.add_subparsers(dest="service_command", required=True)
    service_descriptions = {
        "check": (
            "Run the Agent's own post-deploy check: Cayu Cloud calls the route its "
            "cayu-cloud.toml declares in [operator_check] with the Agent's operator login, and "
            "this prints the Agent's answer. A failed check exits 2."
        ),
        "database": (
            "Show where the Agent's database time goes: Cayu Cloud's round trips to the "
            "instance, the Agent role's connections, PgBouncer's query times and waits for it, "
            "and the shared instance's CPU and CPU credits. It changes nothing."
        ),
        "credentials": (
            "Show the Agent's own Developer dashboard (/cayu/) username and password. The "
            "output is a credential: keep it out of logs and shared terminals."
        ),
        "destroy": "Remove the Agent services and schedules but retain its releases.",
        "health": (
            "Show the Agent's health: for each task type run since --since, when a task last "
            "completed and last failed and how many failed in a row since, what waits in its "
            "inbox, and its service status. An Organization API key with the read scope is "
            "enough where Cayu Cloud forwards task reads. It changes nothing."
        ),
        "logs": (
            "Read the output of the Agent's web process, worker and schedules, each line "
            "with its time, process and release."
        ),
        "pause": (
            "Scale the Agent worker to zero and stop its schedules starting runs; the web "
            "process keeps serving. Deploys and restarts keep the Agent paused until resume."
        ),
        "redeploy": (
            "Publish the Agent's selected Release to its service again, with the bindings Cayu "
            "Cloud gives Agents now (for example its Gateway once the install turns it on). "
            "Cayu Cloud queues the publication and this returns at once; `service status` "
            "shows when the service runs. `restart` keeps the bindings the service was "
            "published with, and `deploy` of unchanged source reuses the Release without "
            "publishing it again."
        ),
        "restart": (
            "Restart the Agent service on its selected immutable release, with the bindings it "
            "was published with; `redeploy` publishes it again with current ones."
        ),
        "quarantine": (
            "Cut the Agent off at once and keep it for review: its web process, worker and "
            "schedules stop, and its connections, Gateway key, reach to and from it and its "
            "sandboxes are refused, naming the quarantine. Deploys, restarts, resumes and "
            "wakes are refused until it is lifted. Nothing is deleted. `quarantine lift` "
            "restores exactly what it stopped; only an Organization admin signed in as a "
            "person can lift it."
        ),
        "resume": "Start the paused Agent worker again and let its schedules run.",
        "sleep": "Scale only the Agent web service to zero.",
        "status": "Show the Agent web, worker, schedule, endpoint and email state.",
        "wake": "Start only the Agent web service.",
    }
    for action, description in service_descriptions.items():
        operation = service_commands.add_parser(
            action, help=_SERVICE_HELP[action], description=description
        )
        operation.add_argument("--application", required=True, help=APPLICATION_HELP)
        if action == "logs":
            add_service_logs_arguments(operation)
        if action == "database":
            add_service_database_arguments(operation)
        if action == "health":
            add_service_health_arguments(operation)
        if action == "check":
            add_service_check_arguments(operation)
        if action == "pause":
            operation.add_argument(
                "--reason",
                help=(
                    "Why the Agent is paused. Cayu Cloud records it with who paused it, and "
                    "`service status` shows both until the Agent is resumed."
                ),
            )
        if action == "quarantine":
            operation.add_argument(
                "step",
                nargs="?",
                choices=("lift",),
                help="`lift` lifts the Agent's quarantine instead.",
            )
            operation.add_argument(
                "--reason",
                help=(
                    "Why the Agent is quarantined; required to quarantine. Cayu Cloud records "
                    "it with who quarantined it, and every refusal while it holds repeats it."
                ),
            )
        if action in _SWITCH_REFUSED_SERVICE_ACTIONS:
            _add_switch_wait_argument(operation)
        if action == "destroy":
            operation.add_argument("--poll-seconds", type=_positive_finite_seconds, default=2.0)
            operation.add_argument("--wait-seconds", type=_positive_finite_seconds, default=180.0)
            operation.set_defaults(_cloud_preflight=_preflight_wait)
        elif action in _SWITCH_REFUSED_SERVICE_ACTIONS:
            _add_switch_wait_seconds_arguments(operation)

    environment = commands.add_parser(
        "env",
        help="Manage Agent environment variables and secrets.",
        description="Manage Agent-owned environment variables and write-only secrets.",
    )
    environment_commands = environment.add_subparsers(
        dest="environment_command",
        required=True,
    )
    environment_list = environment_commands.add_parser(
        "list",
        description="List environment variables without revealing secret values.",
    )
    environment_list.add_argument("--application", required=True, help=APPLICATION_HELP)
    _add_environment_scope(environment_list)
    environment_set = environment_commands.add_parser(
        "set",
        description=(
            "Set NAME=value, or use NAME --secret --value-file PATH. Several assignments in "
            "one call are one change with one Agent restart: plain NAME=value pairs, and "
            "secret NAMEs with --secret and one --value-file each, in the same order. Give "
            "every assignment before the options (for example A=1 B=2 KEY1 KEY2 --secret "
            "--value-file k1.txt --value-file k2.txt). Either every value is set or none is."
        ),
    )
    environment_set.add_argument("assignments", nargs="+", metavar="assignment")
    environment_set.add_argument("--application", required=True, help=APPLICATION_HELP)
    _add_environment_scope(environment_set)
    environment_set.add_argument("--secret", action="store_true")
    environment_set.add_argument(
        "--value-file",
        type=Path,
        action="append",
        help=(
            "Read a secret from PATH; use - for standard input. Repeat it once for each "
            "secret NAME, in the same order as the NAMEs."
        ),
    )
    environment_unset = environment_commands.add_parser(
        "unset",
        description=(
            "Remove Agent environment variables. Several NAMEs in one call are one change "
            "with one Agent restart."
        ),
    )
    environment_unset.add_argument("names", nargs="+", metavar="name")
    environment_unset.add_argument("--application", required=True, help=APPLICATION_HELP)
    _add_environment_scope(environment_unset)

    schedule = commands.add_parser(
        "schedule",
        help="List an Agent's schedules and their runs, or run one now.",
        description="Read the Agent's [[schedules]], or operate them outside their expressions.",
    )
    schedule_commands = schedule.add_subparsers(dest="schedule_command", required=True)
    schedule_list = schedule_commands.add_parser(
        "list",
        description=(
            "List the schedules of the Agent's selected release: each one's name, "
            "expression, the time zone it is read in (UTC unless it sets one) and command."
        ),
    )
    schedule_list.add_argument("--application", required=True)
    schedule_run = schedule_commands.add_parser(
        "run",
        description=(
            "Start one run of a deployed schedule now, as its expression would, also while "
            "the Agent is paused. Its output is in `service logs`; `schedule runs` shows "
            "where it is, and --wait-for waits for it."
        ),
    )
    add_schedule_runs_parser(schedule_commands)
    schedule_run.add_argument("name", help="The schedule's name in cayu-cloud.toml.")
    schedule_run.add_argument("--application", required=True, help=APPLICATION_HELP)
    schedule_run.add_argument(
        "--input",
        type=_schedule_input,
        help=(
            "JSON the run reads from CAYU_SCHEDULE_INPUT instead of the schedule's own input "
            "(at most 4096 bytes compact; never a secret)."
        ),
    )
    _add_switch_wait_argument(schedule_run)
    add_schedule_run_wait_for_argument(schedule_run)
    _add_switch_wait_seconds_arguments(schedule_run)

    add_settings_parser(commands)
    add_sandboxes_parser(commands)
    add_activity_parser(commands, organization_help=_ORGANIZATION_HELP)
    add_sessions_parser(commands)

    add_data_parser(commands)
    add_database_parser(commands, seconds=_positive_finite_seconds)
    add_data_move_parser(commands)

    add_api_keys_parser(commands)
    add_team_parser(commands)
    add_gateway_parser(commands)
    add_features_parser(commands)
    add_cases_parser(commands, seconds=_positive_finite_seconds)
    add_reach_parser(commands)

    add_connections_parsers(commands, seconds=_positive_finite_seconds)
    add_moved_models_parser(commands)
    add_agent_parser(commands)

    add_compass_parser(commands, application=_application_slug, seconds=_positive_finite_seconds)
    add_compound_parser(commands, seconds=_positive_finite_seconds)
    add_console_parser(commands, application=_application_slug, seconds=_positive_finite_seconds)
    add_inbox_parser(commands)
    add_email_parser(commands)
    add_notifications_parser(commands)

    add_eval_parser(commands, seconds=_positive_finite_seconds)

    evidence = commands.add_parser(
        "evidence",
        help="Inspect local Cloud command evidence.",
        description="Inspect local content-free records produced by Cloud commands.",
    )
    evidence_commands = evidence.add_subparsers(dest="evidence_command", required=True)
    evidence_commands.add_parser(
        "list",
        description="List local Cayu Cloud command evidence records.",
    )
    show = evidence_commands.add_parser(
        "show",
        description="Show one local content-free evidence record.",
    )
    show.add_argument("evidence_id")
    evidence_commands.add_parser(
        "verify",
        description="Verify the integrity of every local evidence record.",
    )
    # The moved `models` stub stays out of the usage line too; remove this with the stub.
    commands.metavar = "{" + ",".join(name for name in commands.choices if name != "models") + "}"
    _mark_changing_commands(parser)


def _mark_changing_commands(parser: argparse.ArgumentParser) -> None:
    """Give each of `_CHANGING_COMMANDS` its kind of change and its own `--organization`."""

    for path, change in _CHANGING_COMMANDS.items():
        command = parser
        for name in path:
            (choices,) = (
                action.choices
                for action in command._actions
                if isinstance(action, argparse._SubParsersAction)
            )
            command = choices[name]
        command.set_defaults(_cloud_change=change)
        # Also after the command; without a default, so `cayu cloud --organization` stays.
        command.add_argument(
            "--organization",
            dest="intended_organization",
            metavar="ORG_ID",
            default=argparse.SUPPRESS,
            help=_ORGANIZATION_HELP,
        )


def _add_switch_wait_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wait",
        action="store_true",
        help=(
            "If Cayu Cloud refuses because the Agent's service is being deployed or changed "
            "right now, wait for that to finish and send the request again, for up to "
            "--wait-seconds."
        ),
    )


def _add_switch_wait_seconds_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--poll-seconds", type=_positive_finite_seconds, default=5.0)
    parser.add_argument("--wait-seconds", type=_positive_finite_seconds, default=1800.0)
    parser.set_defaults(_cloud_preflight=_preflight_switch_wait)


def _add_acknowledge_breaking_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--acknowledge-breaking",
        action="append",
        type=_storage_revision,
        metavar="REVISION",
        help=(
            "Acknowledge a breaking Cayu storage revision the release migrates the Agent "
            "database across (repeatable). Cloud stops the previous release for the "
            "migration, and releases built with the older Cayu can't be rolled back to."
        ),
    )


def _add_session_choice_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--session-policy",
        choices=_SESSION_POLICIES,
        help=(
            "What Cayu Cloud does about the serving release's unfinished sessions before "
            "this release replaces it: wait (the default) holds publication until none "
            "blocks, block refuses at once, proceed publishes once every blocking session "
            "is acknowledged."
        ),
    )
    parser.add_argument(
        "--session-wait-seconds",
        type=_session_wait_seconds,
        metavar="SECONDS",
        help=(
            f"How long --session-policy wait holds publication ({_MIN_SESSION_WAIT_SECONDS} "
            f"to {_MAX_SESSION_WAIT_SECONDS}; Cloud's default is "
            f"{_DEFAULT_SESSION_WAIT_SECONDS})."
        ),
    )
    parser.add_argument(
        "--acknowledge-session",
        action="append",
        type=_session_id,
        metavar="SESSION_ID",
        help=(
            "Accept that this unfinished session may not resume on the new release "
            "(repeatable; '*' for every unfinished session). Implies --session-policy proceed."
        ),
    )


def _add_candidate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help=(
            "Stage a candidate release: Cloud builds and smoke-tests it but publishes it only "
            "when someone runs `deployment promote` while the Agent still selects the release "
            "it was evaluated against, before it expires. `deployment discard` drops it. "
            "Needs --evaluated-against and a Cayu Cloud with candidate releases. Changed: "
            "earlier CLIs only skipped their own promote request, and Cloud still published "
            "the release."
        ),
    )
    parser.add_argument(
        "--evaluated-against",
        type=_evaluated_against,
        metavar="DEPLOYMENT_ID",
        help=(
            "Required with --no-promote: the release the change was evaluated against, or "
            f"'{_NO_BASELINE}' when the Agent had no selected release. Cloud stages and later "
            "publishes the candidate only while the Agent selects it."
        ),
    )
    parser.add_argument(
        "--expires-in-seconds",
        type=_candidate_lifetime_seconds,
        metavar="SECONDS",
        help=(
            "With --no-promote: how long the candidate can be promoted, in seconds; left "
            "out, Cloud decides."
        ),
    )
    parser.add_argument(
        "--snapshot-root",
        type=_sha256_digest,
        metavar="SHA256",
        help="With --no-promote: the evaluated Cayu AgentSnapshot root, in lowercase hex.",
    )
    parser.add_argument(
        "--brief",
        type=_evaluation_id,
        metavar="BRIEF_ID",
        help="With --no-promote: the brief the change was made for.",
    )
    parser.add_argument(
        "--requirement",
        action="append",
        type=_evaluation_id,
        metavar="REQUIREMENT_ID",
        help="With --no-promote: a requirement of the brief the change meets (repeatable).",
    )
    parser.add_argument(
        "--receipt",
        action="append",
        type=_evaluation_receipt,
        metavar="RECEIPT_ID=FINGERPRINT",
        help=(
            "With --no-promote: an evaluation receipt the change was accepted on, with its "
            "lowercase hex SHA-256 fingerprint (repeatable)."
        ),
    )


def _evaluated_against(value: str) -> str:
    if value != _NO_BASELINE and _cloud_deployment_id(value) is None:
        raise argparse.ArgumentTypeError(
            f"must be a Cayu Cloud release ID such as dep_..., or '{_NO_BASELINE}'"
        )
    return value


def _candidate_lifetime_seconds(value: str) -> int:
    """A whole number of seconds above 0; Cloud judges the rest."""

    if re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise argparse.ArgumentTypeError("must be a whole number of seconds above 0")
    return int(value)


def _sha256_digest(value: str) -> str:
    if _SHA256_HEX.fullmatch(value) is None:
        raise argparse.ArgumentTypeError("must be a lowercase hex SHA-256 digest")
    return value


def _evaluation_id(value: str) -> str:
    if _EVALUATION_ID.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(
            "must be 1 to 256 letters, digits, '.', '_', ':' or '-', starting and ending "
            "with a letter or digit"
        )
    return value


def _evaluation_receipt(value: str) -> tuple[str, str]:
    receipt_id, separator, fingerprint = value.rpartition("=")
    if not separator:
        raise argparse.ArgumentTypeError("must be RECEIPT_ID=FINGERPRINT")
    return _evaluation_id(receipt_id), _sha256_digest(fingerprint)


def _requested_candidate(arguments: argparse.Namespace) -> dict[str, Any] | None:
    """The candidate statement `deploy --no-promote` stages its release with.

    None for a deploy that is published once smoke-tested; the candidate flags are refused
    there. The baseline is never guessed: the command names the release the change was
    evaluated against, so Cloud records only an evaluation that happened.
    """

    baseline = getattr(arguments, "evaluated_against", None)
    receipts = getattr(arguments, "receipt", None) or ()
    requirements = sorted(set(getattr(arguments, "requirement", None) or ()))
    fields = {
        "brief_id": getattr(arguments, "brief", None),
        "expires_in_seconds": getattr(arguments, "expires_in_seconds", None),
        "snapshot_root": getattr(arguments, "snapshot_root", None),
    }
    if not getattr(arguments, "no_promote", False):
        if (
            receipts
            or requirements
            or baseline is not None
            or any(value is not None for value in fields.values())
        ):
            raise CloudCommandError(
                "invalid_input",
                "--evaluated-against, --expires-in-seconds, --snapshot-root, --brief, "
                "--requirement and --receipt describe a candidate release; use them with "
                "--no-promote.",
            )
        return None
    if baseline is None:
        raise CloudCommandError(
            "invalid_input",
            "--no-promote needs --evaluated-against: the release the change was evaluated "
            f"against, or '{_NO_BASELINE}' when the Agent had no selected release.",
        )
    fingerprints: dict[str, str] = {}
    for receipt_id, fingerprint in receipts:
        if fingerprints.setdefault(receipt_id, fingerprint) != fingerprint:
            raise CloudCommandError(
                "invalid_input", f"--receipt {receipt_id} is given with two fingerprints."
            )
    return {
        "evaluated_against_deployment_id": None if baseline == _NO_BASELINE else baseline,
        **{name: value for name, value in fields.items() if value is not None},
        **({"requirement_ids": requirements} if requirements else {}),
        **(
            {
                "receipts": [
                    {"fingerprint": fingerprint, "receipt_id": receipt_id}
                    for receipt_id, fingerprint in sorted(fingerprints.items())
                ]
            }
            if fingerprints
            else {}
        ),
    }


def _candidate_statement(candidate: dict[str, Any], *, expiry: bool = True) -> dict[str, Any]:
    """A candidate statement as two are compared; without ``expiry`` when the request left
    it to Cloud, so any expiry Cloud gave the stored one matches."""

    return {
        "brief_id": candidate.get("brief_id"),
        "evaluated_against_deployment_id": candidate.get("evaluated_against_deployment_id"),
        "expires_in_seconds": candidate.get("expires_in_seconds") if expiry else None,
        "receipts": candidate.get("receipts", []),
        "requirement_ids": candidate.get("requirement_ids", []),
        "snapshot_root": candidate.get("snapshot_root"),
    }


def _require_candidate_statement(
    release: dict[str, Any],
    *,
    requested: dict[str, Any] | None,
    application_id: str,
) -> None:
    """Refuse a release of this source that isn't what the command asked for.

    `deploy --no-promote` reports only the candidate it requested, with the same baseline,
    evaluation and expiry. A plain `deploy` never takes up a candidate, which only a
    person's promotion publishes.
    """

    stored = release.get("candidate")
    release_id = _cloud_deployment_id(str(release.get("id")))
    named = "" if release_id is None else f", {release_id},"
    if requested is None:
        if not isinstance(stored, dict):
            return
        commands = (
            ""
            if release_id is None
            else f" Publish it with `cayu cloud deployment promote {release_id} --application "
            f"{application_id}`, or drop it with `cayu cloud deployment discard {release_id} "
            f"--application {application_id}`."
        )
        raise CloudCommandError(
            "candidate_conflict",
            f"Cayu Cloud already has a candidate release of this source{named} and `deploy` "
            f"never promotes a candidate.{commands}",
        )
    if not isinstance(stored, dict):
        raise CloudCommandError(
            "candidate_conflict",
            f"Cayu Cloud already has a release of this source{named} and it is not a "
            "candidate. Change the source to stage it as a candidate.",
        )
    expiry = "expires_in_seconds" in requested
    if _candidate_statement(stored, expiry=expiry) != _candidate_statement(requested):
        raise CloudCommandError(
            "candidate_conflict",
            f"Cayu Cloud already has a candidate release of this source{named} staged with "
            "another baseline, evaluation or expiry. Change the source to stage a new "
            "candidate, or promote or discard that one.",
        )


def _require_selected_baseline(
    client: CloudApiClient,
    *,
    release_id: str,
    baseline: str | None,
    application: dict[str, Any],
) -> None:
    """Refuse a candidate whose baseline the Agent no longer selects.

    Cloud checks this when it stages a new candidate; one replayed or found again was
    checked when it was first staged, so the deploy checks it again. The Agent is read again
    before refusing, in case its selection changed while the deploy ran.
    """

    if baseline == application.get("current_deployment_id"):
        return
    selected = client.request("GET", f"/v1/applications/{application['id']}").get(
        "current_deployment_id"
    )
    if baseline == selected:
        return
    named = _cloud_deployment_id(release_id)
    raise CloudCommandError(
        "candidate_baseline_changed",
        "Candidate release"
        + ("" if named is None else f" {named}")
        + " was evaluated against "
        + ("no selected release" if baseline is None else f"release {baseline}")
        + ", but the Agent "
        + ("has no selected release" if selected is None else f"now selects {selected}")
        + ", so it can't be promoted. Evaluate the change against the selected release, "
        "then stage it again from changed source or a new `version` in cayu-cloud.toml.",
    )


def _check_manifest(arguments: argparse.Namespace) -> dict[str, Any]:
    """`cayu cloud init --check`: the existing manifest as `cayu cloud deploy` reads it."""

    if arguments.force or arguments.schedule or arguments.schedule_timezone is not None:
        raise CloudCommandError(
            "invalid_input",
            "--check writes nothing, so it takes no --force, --schedule or --schedule-timezone.",
        )
    from cayu.cli._cloud_deploy_check import run_cloud_deploy_check

    project = check_project_manifest(arguments.path)
    manifest = project.manifest
    assert project.root is not None
    result: dict[str, Any] = {
        "manifest": str(project.manifest_path),
        "valid": True,
        "application": manifest.application,
        "name": manifest.name,
        "processes": [
            name
            for name, process in (("web", manifest.web), ("worker", manifest.worker))
            if process is not None
        ],
        "schedules": [
            {
                "name": item.name,
                "expression": item.expression,
                "timezone": item.timezone or DEFAULT_SCHEDULE_TIMEZONE,
                "command": item.command,
            }
            for item in manifest.schedules
        ],
    }
    # The deploy's own local check, without booting the project: booting opens its stores,
    # which can create them, and --check writes nothing.
    check = run_cloud_deploy_check(
        project.root,
        serves_web=manifest.web is not None,
        web_command=None if manifest.web is None else manifest.web.command,
        boot_service=False,
        worker_command=None if manifest.worker is None else manifest.worker.command,
        worker_environment=manifest.runtime_environment,
    )
    if check.status != "not_applicable":
        result["deploy_check"] = check.public_dict()
    if check.status == "failed":
        raise CloudCommandError(
            "deploy_check_failed",
            "cayu-cloud.toml is valid, but the local deploy check found what would stop the "
            "deploy: " + "; ".join(f"{item.code}: {item.message}" for item in check.blocking),
        )
    return {"operation": "init.check", "result": result}


def _raise_unsupported_schedule_timezone(exc: CloudApiError) -> None:
    """Explain an HTTP 422 from a Cloud that predates a schedule's `timezone`."""

    if any(
        _SCHEDULE_TIMEZONE_FIELD.fullmatch(location) and kind == "extra_forbidden"
        for location, kind in exc.rejected_fields
    ):
        raise CloudCommandError(
            "schedule_timezone_unsupported",
            "This Cayu Cloud runs schedules in UTC only, so it rejected a [[schedules]] "
            "timezone in cayu-cloud.toml; nothing was deployed. Deploy to a Cayu Cloud that "
            "takes schedule time zones, or remove timezone and write the expression in UTC.",
        ) from exc


_SCHEDULE_TIMEZONE_FIELD = re.compile(r"body\.manifest\.runtime\.schedules\.\d+\.timezone")


def _raise_unsupported_database(exc: CloudApiError) -> None:
    """Explain an HTTP 422 from a Cloud that predates `[database] migrate`."""

    if ("body.manifest.database", "extra_forbidden") in exc.rejected_fields:
        raise CloudCommandError(
            "database_migration_unsupported",
            "This Cayu Cloud doesn't run application migrations, so it rejected [database] "
            "migrate in cayu-cloud.toml; nothing was deployed. Deploy to a Cayu Cloud that "
            "runs them, or remove [database] and migrate the application's tables yourself.",
        ) from exc


def _create_release(
    client: CloudApiClient,
    path: str,
    *,
    payload: dict[str, Any],
    git_source: dict[str, object] | None,
    idempotency_key: str,
) -> dict[str, Any]:
    """Create the Release, with its git statement where there is one.

    A Cloud that predates the statement, or whose bounds are newer than this CLI's, refuses it
    while validating the request, before it records anything under the key, so the same
    request goes again under the same key without it, saying so.
    """

    if git_source is None:
        return client.request("POST", path, payload=payload, idempotency_key=idempotency_key)
    try:
        return client.request(
            "POST",
            path,
            payload={**payload, "git_source": git_source},
            idempotency_key=idempotency_key,
        )
    except CloudApiError as exc:
        refused = [
            kind
            for location, kind in exc.rejected_fields
            if location == "body.git_source" or location.startswith("body.git_source.")
        ]
        if exc.status_code != 422 or not refused or len(refused) != len(exc.rejected_fields):
            raise
        reason = (
            "doesn't record where a release's source came from in git"
            if refused == ["extra_forbidden"]
            else "refused this CLI's statement of where the source came from in git"
        )
    print(
        f"cayu cloud: this Cayu Cloud {reason}; deploying without it.",
        file=sys.stderr,
    )
    return client.request("POST", path, payload=payload, idempotency_key=idempotency_key)


def _raise_rejected_candidate(exc: CloudApiError) -> None:
    """Explain an HTTP 422 that names the candidate statement; any other passes through."""

    if ("body.candidate", "extra_forbidden") in exc.rejected_fields:
        raise CloudCommandError(
            "candidate_unsupported",
            "This Cayu Cloud doesn't support candidate releases, so it can't stage the "
            "release without publishing it; nothing was deployed. `--no-promote` needs a "
            "Cayu Cloud with candidate releases. Deploy without it to publish the release.",
        ) from exc
    if any(
        location == "body.candidate" or location.startswith("body.candidate.")
        for location, _ in exc.rejected_fields
    ):
        said = "; ".join(exc.validation_messages)
        raise CloudCommandError(
            "candidate_invalid",
            "Cayu Cloud rejected the candidate statement, whose rules may be newer than this "
            "CLI's; nothing was deployed. Check --evaluated-against, --expires-in-seconds, "
            "--snapshot-root, --brief, --requirement and --receipt."
            + (f" Cayu Cloud said: {said}" if said else ""),
        ) from exc


def _candidate_discarded(client: CloudApiClient, *, path: str, status: str) -> bool:
    """Whether a candidate in a terminal status was discarded or expired, not failed.

    A cancelled one was. A destroyed one was when its timeline ends cancelled, as Cloud
    shows a cancelled Release it later destroyed; one destroyed after a failed build ends
    failed. An unreadable timeline is not taken as a discard.
    """

    if status == "cancelled":
        return True
    if status != "destroyed":
        return False
    try:
        timeline = client.request("GET", f"{path}/timeline")
    except CloudApiError:
        return False
    items = timeline.get("items")
    return isinstance(items, list) and any(
        isinstance(item, dict)
        and item.get("key") == "agent_ready"
        and item.get("state") == "cancelled"
        for item in items
    )


def _discarded_candidate_error(release_id: str) -> CloudCommandError:
    named = _cloud_deployment_id(release_id)
    return CloudCommandError(
        "candidate_discarded",
        f"Candidate release {named or 'of this source'} was discarded or expired, so it can't "
        "be published or retried. To stage this change again, change the source or its "
        "`version` in cayu-cloud.toml.",
    )


def _raise_candidate_refusal(exc: CloudApiError) -> None:
    """Report Cloud's refusal of a candidate under the category the CLI's own check uses."""

    if exc.status_code == 409 and exc.code in CANDIDATE_REFUSAL_CODES:
        raise CloudCommandError(exc.code, exc.detail or str(exc)) from exc


def _require_stageable_candidate(
    client: CloudApiClient,
    *,
    release: dict[str, Any],
    baseline: str | None,
    application: dict[str, Any],
) -> None:
    """Refuse a candidate found again that can never be promoted, before anything retries it:
    one discarded or expired, or one whose baseline the Agent no longer selects. A promoted
    one passed the baseline check when it was promoted."""

    release_id = str(release["id"])
    status = _deployment_status(release)
    path = f"/v1/applications/{application['id']}/deployments/{release_id}"
    if _candidate_discarded(client, path=path, status=status):
        raise _discarded_candidate_error(release_id)
    if status != "promoted":
        _require_selected_baseline(
            client, release_id=release_id, baseline=baseline, application=application
        )


def _session_wait_seconds(value: str) -> int:
    if (
        re.fullmatch(r"[1-9][0-9]{0,3}", value) is None
        or not _MIN_SESSION_WAIT_SECONDS <= int(value) <= _MAX_SESSION_WAIT_SECONDS
    ):
        raise argparse.ArgumentTypeError(
            f"must be a whole number of seconds between {_MIN_SESSION_WAIT_SECONDS} and "
            f"{_MAX_SESSION_WAIT_SECONDS}"
        )
    return int(value)


def _session_id(value: str) -> str:
    if not _valid_session_id(value):
        raise argparse.ArgumentTypeError(
            f"must be a Cayu session ID of at most {_MAX_SESSION_ID_LENGTH} printable "
            f"characters, or '{_ACKNOWLEDGE_ALL_SESSIONS}'"
        )
    return value


def _valid_session_id(value: object) -> bool:
    # Cloud's rule: nonempty, no surrounding whitespace, no control characters.
    return (
        isinstance(value, str)
        and bool(value.strip())
        and value == value.strip()
        and len(value) <= _MAX_SESSION_ID_LENGTH
        and all(ord(character) >= 32 for character in value)
    )


def _session_choice(arguments: argparse.Namespace) -> dict[str, Any] | None:
    """The session choice given on the command line, as Cloud normalizes it, if any."""

    policy = getattr(arguments, "session_policy", None)
    wait_seconds = getattr(arguments, "session_wait_seconds", None)
    sessions = set(getattr(arguments, "acknowledge_session", None) or ())
    if policy is None and wait_seconds is None and not sessions:
        return None
    if len(sessions) > _MAX_SESSION_ACKNOWLEDGEMENTS:
        raise CloudCommandError(
            "invalid_input",
            f"At most {_MAX_SESSION_ACKNOWLEDGEMENTS} distinct --acknowledge-session values "
            f"can be given; use '{_ACKNOWLEDGE_ALL_SESSIONS}' to acknowledge every "
            "unfinished session.",
        )
    acknowledged = (
        [_ACKNOWLEDGE_ALL_SESSIONS] if _ACKNOWLEDGE_ALL_SESSIONS in sessions else sorted(sessions)
    )
    mode = policy or ("proceed" if acknowledged else "wait")
    if mode == "proceed" and not acknowledged:
        raise CloudCommandError(
            "invalid_input",
            "--session-policy proceed needs --acknowledge-session naming the sessions that "
            f"may not resume, or '{_ACKNOWLEDGE_ALL_SESSIONS}' for all of them.",
        )
    if mode != "proceed" and acknowledged:
        raise CloudCommandError(
            "invalid_input",
            "--acknowledge-session implies --session-policy proceed; it can't be combined "
            f"with --session-policy {mode}.",
        )
    if mode != "wait" and wait_seconds is not None:
        raise CloudCommandError(
            "invalid_input", "--session-wait-seconds applies only to --session-policy wait."
        )
    return {
        "acknowledge_sessions": acknowledged,
        "mode": mode,
        "wait_seconds": _DEFAULT_SESSION_WAIT_SECONDS if wait_seconds is None else wait_seconds,
    }


def _session_choice_payload(arguments: argparse.Namespace) -> dict[str, Any] | None:
    """The request fields for the command line's session choice.

    Omitted without a choice, so the Release keeps its current one. Explicit wait is
    retained: Cloud uses it to override the serving release's source declaration.
    """

    choice = _session_choice(arguments)
    if choice is None:
        return None
    payload: dict[str, Any] = {"session_policy": choice["mode"]}
    if getattr(arguments, "session_wait_seconds", None) is not None:
        payload["session_wait_seconds"] = choice["wait_seconds"]
    if choice["acknowledge_sessions"]:
        payload["acknowledge_sessions"] = choice["acknowledge_sessions"]
    return payload


def _default_session_choice(choice: dict[str, Any]) -> bool:
    return choice == {
        "acknowledge_sessions": [],
        "mode": "wait",
        "wait_seconds": _DEFAULT_SESSION_WAIT_SECONDS,
    }


def _stored_session_choice(deployment: dict[str, Any]) -> dict[str, Any]:
    """A Release's session choice as Cloud returns it; absent means Cloud's default."""

    stored = deployment.get("session_policy")
    if not isinstance(stored, dict):
        return {
            "acknowledge_sessions": [],
            "mode": "wait",
            "wait_seconds": _DEFAULT_SESSION_WAIT_SECONDS,
        }
    sessions = stored.get("acknowledge_sessions")
    return {
        "acknowledge_sessions": sorted(item for item in sessions if isinstance(item, str))
        if isinstance(sessions, list)
        else sessions,
        "mode": stored.get("mode"),
        "wait_seconds": stored.get("wait_seconds"),
    }


def _explicit_session_choice(deployment: dict[str, Any]) -> bool:
    """Whether Cloud positively records an operator-supplied choice."""

    stored = deployment.get("session_policy")
    return isinstance(stored, dict) and stored.get("source") == "explicit"


def _stored_session_wait_seconds(release: dict[str, Any] | None) -> int:
    """How long a Release's stored choice waits; Cloud's default when it's unreadable."""

    stored = None if release is None else release.get("session_policy")
    seconds = stored.get("wait_seconds") if isinstance(stored, dict) else None
    if type(seconds) is not int or not (
        _MIN_SESSION_WAIT_SECONDS <= seconds <= _MAX_SESSION_WAIT_SECONDS
    ):
        return _DEFAULT_SESSION_WAIT_SECONDS
    return seconds


def _session_retry_acknowledgements(
    publication_error: dict[str, Any], release: dict[str, Any] | None
) -> list[str] | None:
    """The sessions a `proceed` retry of a refused Release names, or None if none can pass.

    Cloud names the sessions and tasks the retry must acknowledge, including consented
    approvals that an explicit proceed choice would otherwise protect. A retry replaces
    the stored choice, so retain its previous proceed acknowledgements too.
    Cloud lists at most 100 sessions; when its preflight is `truncated`, a retry naming
    only those can't pass, and neither can one over Cloud's limit.
    """

    requested = publication_error.get("acknowledge_sessions")
    if not requested:
        return None
    if requested == [_ACKNOWLEDGE_ALL_SESSIONS]:
        return list(requested)
    if release is None:
        return None
    # Cloud derives the list from the preflight; without one confirming it is complete,
    # don't offer a retry.
    preflight = release.get("session_preflight")
    if not isinstance(preflight, dict) or preflight.get("truncated") is not False:
        return None
    stored = release.get("session_policy")
    acknowledged: list[str] = []
    if isinstance(stored, dict) and stored.get("mode") == "proceed":
        acknowledged = _publication_session_acknowledgements(stored.get("acknowledge_sessions"))
        if not acknowledged:
            # A proceed choice always names sessions; one that can't be read can't be kept.
            return None
    sessions = set(requested) | set(acknowledged)
    if _ACKNOWLEDGE_ALL_SESSIONS in sessions:
        return [_ACKNOWLEDGE_ALL_SESSIONS]
    if len(sessions) > _MAX_SESSION_ACKNOWLEDGEMENTS:
        return None
    return sorted(sessions)


def _storage_revision(value: str) -> int:
    if re.fullmatch(r"[1-9][0-9]{0,6}", value) is None or int(value) > _MAX_STORAGE_REVISION:
        raise argparse.ArgumentTypeError(
            f"must be a whole storage revision between 1 and {_MAX_STORAGE_REVISION}"
        )
    return int(value)


def _acknowledged_revisions(arguments: argparse.Namespace) -> tuple[int, ...]:
    """The breaking storage revisions acknowledged on the command line, as Cloud stores them."""

    revisions = tuple(sorted(set(getattr(arguments, "acknowledge_breaking", None) or ())))
    if len(revisions) > _MAX_STORAGE_ACKNOWLEDGEMENTS:
        raise CloudCommandError(
            "invalid_input",
            f"At most {_MAX_STORAGE_ACKNOWLEDGEMENTS} distinct --acknowledge-breaking "
            "revisions can be given.",
        )
    return revisions


def _acknowledgement_payload(revisions: Sequence[int]) -> dict[str, Any] | None:
    # Omitted when empty, so requests and their idempotency stay as before.
    return {"acknowledge_breaking": list(revisions)} if revisions else None


def _required_breaking(publication_error: dict[str, Any]) -> tuple[int, ...]:
    """The breaking revisions a retry of a refused publication must acknowledge."""

    listed = publication_error.get("acknowledge_breaking")
    if listed:
        return tuple(listed)
    if publication_error.get("code") == _STORAGE_ACKNOWLEDGEMENT_REQUIRED:
        return _requested_storage_acknowledgement(publication_error)
    return ()


def _requested_storage_acknowledgement(publication_error: dict[str, Any]) -> tuple[int, ...]:
    """The breaking revisions Cloud's refusal asks the owner to acknowledge."""

    hint = publication_error.get("hint", "")
    listed = _ACKNOWLEDGE_BREAKING_LIST.search(hint)
    if listed is not None:
        values = [item.strip() for item in listed.group(1).split(",")]
    else:
        values = _ACKNOWLEDGE_BREAKING_FLAG.findall(hint)
    revisions: set[int] = set()
    for value in values:
        if re.fullmatch(r"[1-9][0-9]{0,6}", value) is None or int(value) > _MAX_STORAGE_REVISION:
            return ()
        revisions.add(int(value))
    if len(revisions) > _MAX_STORAGE_ACKNOWLEDGEMENTS:
        return ()
    return tuple(sorted(revisions))


# Commands that don't act in one Organization of Cayu Cloud: `--organization` is refused there,
# and CAYU_CLOUD_ORGANIZATION ignored. `organizations limits`, `organizations telemetry` and
# `organizations tool-guards` are the exceptions among `organizations`: they read and set the
# acting Organization's own.
_COMMANDS_OUTSIDE_AN_ORGANIZATION = frozenset(
    {"context", "evidence", "init", "login", "logout", "organizations"}
)


def _acts_outside_an_organization(arguments: argparse.Namespace) -> bool:
    return arguments.command in _COMMANDS_OUTSIDE_AN_ORGANIZATION and not (
        arguments.command == "organizations"
        and getattr(arguments, "organization_command", None)
        in {"limits", "telemetry", "tool-guards"}
    )


def _chosen_organization(arguments: argparse.Namespace) -> str | None:
    """The Organization this command acts in when it names one: `--organization`, else
    CAYU_CLOUD_ORGANIZATION; None to act where the login or context does."""

    flag = arguments.intended_organization
    named, source = (
        (flag, "--organization")
        if flag is not None
        else (os.environ.get(_ORGANIZATION_VARIABLE), _ORGANIZATION_VARIABLE)
    )
    if named is None:
        return None
    if ORGANIZATION_ID.fullmatch(named) is None:
        # An empty or mistyped value in a script must never fall back to another Organization.
        raise CloudCommandError(
            "invalid_input",
            f"{source} must be an Organization id such as org_01...; "
            + (
                "unset it to act in the login's own Organization."
                if source == _ORGANIZATION_VARIABLE
                else "`cayu cloud organizations` lists yours."
            ),
        )
    return named


def _execute(arguments: argparse.Namespace) -> dict[str, Any]:
    preflight: Callable[[argparse.Namespace], None] | None = arguments._cloud_preflight
    if preflight is not None:
        preflight(arguments)
    if arguments.intended_organization is not None and _acts_outside_an_organization(arguments):
        raise CloudCommandError(
            "invalid_input",
            f"`--organization` names where a command acts in Cayu Cloud; `cayu cloud "
            f"{arguments.command}` doesn't. Sign in to an Organization with `cayu cloud login "
            "--organization ORG_ID` or switch with `cayu cloud organizations use ORG_ID`.",
        )
    arguments._cloud_organization = (
        None if _acts_outside_an_organization(arguments) else _chosen_organization(arguments)
    )
    if arguments.command == "init" and arguments.check:
        return _check_manifest(arguments)
    if arguments.command == "init":
        initialized = initialize_project(
            arguments.path,
            force=arguments.force,
            schedules=tuple(schedule_option(value) for value in arguments.schedule),
            schedule_timezone=arguments.schedule_timezone,
        )
        result: dict[str, Any] = {
            "application": initialized.application,
            "manifest": str(initialized.manifest_path),
            "name": initialized.name,
            "runtime": initialized.runtime,
            "sign_in": initialized.sign_in,
        }
        if initialized.database_migrate is not None:
            result["database"] = {"migrate": initialized.database_migrate}
        if initialized.serve is not None:
            result["serve"] = initialized.serve
        if initialized.runtime == "web" and initialized.worker_command is not None:
            result["worker"] = {"command": initialized.worker_command}
        if initialized.schedules:
            result["schedules"] = list(initialized.schedules)
        notes = list(initialized.notes)
        if initialized.kept:
            result["kept"] = list(initialized.kept)
            notes.append(
                "Kept from the replaced cayu-cloud.toml, which init doesn't generate: "
                + ", ".join(initialized.kept)
                + "."
            )
        if initialized.replaced:
            result["replaced"] = list(initialized.replaced)
            notes.append(
                "Replaced fields init generates that the old cayu-cloud.toml set differently: "
                + ", ".join(initialized.replaced)
                + ". Set them again by hand if they were deliberate."
            )
        if notes:
            result["notes"] = notes
        from cayu.cli._cloud_deploy_check import init_deploy_check_notice, run_cloud_deploy_check

        check = run_cloud_deploy_check(
            initialized.manifest_path.parent,
            serves_web=initialized.runtime == "web",
            web_command=initialized.command if initialized.runtime == "web" else None,
        )
        if check.status != "not_applicable":
            result["deploy_check"] = check.public_dict()
        notice = init_deploy_check_notice(check)
        if notice is not None:
            result["warnings"] = [notice]
        return {"operation": "init", "result": result}
    if arguments.command == "login":
        return _login(arguments)
    if arguments.command == "organizations" and arguments.organization_command == "use":
        return _use_organization(arguments, arguments.organization_id)
    if arguments.command == "logout":
        return _logout(arguments)
    if arguments.command == "hosts":
        return _hosts(arguments)
    recorder = EvidenceRecorder(_evidence_directory(arguments))
    if arguments.command == "context":
        if arguments.context_command == "use":
            result = _activate_context(arguments.context_path)
        elif arguments.context_command == "show":
            result = _context_summary(arguments.context)
        else:
            result = _clear_active_context()
        return {
            "operation": f"context.{arguments.context_command}",
            "result": result,
        }
    if arguments.command == "evidence":
        if arguments.evidence_command == "list":
            return {
                "operation": "evidence.list",
                "result": {"items": recorder.list_records()},
            }
        if arguments.evidence_command == "show":
            return {
                "operation": "evidence.show",
                "result": recorder.show(arguments.evidence_id),
            }
        return {"operation": "evidence.verify", "result": recorder.verify()}
    project: ResolvedCloudProject | RepositoryDeploySource | RepositoryPreview | None = None
    deploy_check: dict[str, Any] | None = None
    if arguments.command == "deploy":
        recorder.preflight()
        if not arguments.no_wait:
            _validate_wait(arguments.poll_seconds, arguments.wait_seconds)
        project = repository_deploy_source(
            arguments.source,
            ref=arguments.ref,
            revision=arguments.revision,
            connection=arguments.connection,
            manifest_path=arguments.manifest,
        )
        if project is None:
            project = resolve_project(
                arguments.source,
                manifest_path=arguments.manifest,
                revision=arguments.revision,
                git_provenance=not arguments.no_git_provenance,
            )
            deploy_check = _deploy_check(project, skip=arguments.skip_deploy_check)
    if arguments.command == "doctor":
        context_path = _selected_context_path(arguments.context)
        context = _read_context(context_path) if context_path is not None else {}
        client = _cloud_client(
            arguments,
            context=context,
            context_path=context_path,
            organization=arguments._cloud_organization,
        )
        acting = (
            None
            if arguments._cloud_organization is None
            else _require_acting_organization(arguments, client)
        )
        applications = client.request("GET", "/v1/applications").get("items")
        if not isinstance(applications, list):
            raise CloudApiError("api_response_invalid", "Application list is invalid.")
        return {
            **({} if acting is None else {"organization": acting.public()}),
            "operation": "doctor",
            "result": {
                "api_reachable": True,
                "api_url": client.api_url,
                "application_count": len(applications),
                "context": None if context_path is None else str(context_path),
                "deployment_id": context.get("deployment_id"),
                "region": context.get("region"),
                "status": "ready",
            },
        }
    selected_context = _selected_context_path(arguments.context)
    context = _read_context(selected_context) if selected_context is not None else {}
    sign_in = None
    if arguments.command == "cases" and arguments.cases_command in CASES_KEEPING:
        # What `cases` keeps on this computer is the signed-in person's, in the Organization the
        # command acts in, read before any client renews a login or checks a membership.
        sign_in = _cloud_sign_in(arguments, context=context, context_path=selected_context)
        arguments._cloud_signed_in = _signed_in_as(
            sign_in, organization=arguments._cloud_organization
        )
        if getattr(arguments, "forget", False):
            # Forgetting kept requests only deletes this computer's own record of them, so it
            # neither asks Cloud where it acts nor resolves the Agent there.
            return cases_forget(
                _agent_homes_directory(), arguments._cloud_signed_in, arguments.application
            )
    client = _cloud_client(
        arguments,
        context=context,
        context_path=selected_context,
        organization=arguments._cloud_organization,
        sign_in=sign_in,
    )
    if isinstance(project, RepositoryDeploySource):
        # Before any Agent is created or resolved: the Agent is the one the manifest names.
        project = _repository_deploy_project(arguments, client=client, source=project)
    if arguments._cloud_change is None and arguments._cloud_organization is None:
        return _client_command(
            arguments, client=client, recorder=recorder, project=project, deploy_check=deploy_check
        )
    # A change says where it happens before it happens, and an Agent's is refused anywhere
    # but the Cloud and Organization the Agent deploys to.
    acting = _require_acting_organization(arguments, client)
    # Where the change acts, for a refusal that asks an admin to act there instead.
    arguments._cloud_acting = acting
    agent = _changed_agent(arguments, project, client=client, acting=acting)
    if agent is not None and arguments._cloud_change == "agent":
        # The command acts on the Agent just checked, even if another one has since taken
        # the name or slug it was given.
        arguments._application_reference = arguments.application
        arguments.application = agent
    response = _client_command(
        arguments, client=client, recorder=recorder, project=project, deploy_check=deploy_check
    )
    response["organization"] = acting.public()
    if arguments.command == "deploy" and agent is not None:
        assert project is not None
        note = remember_agent_home(
            _agent_homes_directory(), agent, acting, name=_deploy_target(arguments, project)[1]
        )
        if note is not None:
            response["warnings"] = [*response.get("warnings", []), note]
    return response


def _require_acting_organization(
    arguments: argparse.Namespace, client: CloudApiClient
) -> Organization:
    """Say which Organization ``client`` acts in, and refuse when the command named another:
    an Organization API key acts only in its own, and a login's token is checked too."""

    try:
        acting = _acting_organization(client)
    except CloudApiError as exc:
        raise _sign_in_refused(exc, arguments.command, client) from None
    print(f"cayu cloud: acting in {terminal_safe(acting.describe())}", file=sys.stderr)
    require_intended_organization(arguments._cloud_organization, acting)
    return acting


def _changed_agent(
    arguments: argparse.Namespace,
    project: ResolvedCloudProject | RepositoryPreview | None,
    *,
    client: CloudApiClient,
    acting: Organization,
) -> str | None:
    """The id of the Agent a changing command acts on, once it is known to deploy where the
    command acts (`require_agent_home`); None when the command changes no one Agent.

    A reference is resolved as the command itself resolves it, so every name or alias the
    command accepts for an Agent is checked against that Agent's record.
    """

    change = arguments._cloud_change
    if change not in {"agent", "agent_slug"}:
        return None
    if arguments.command == "deploy":
        assert project is not None
        reference = _deploy_target(arguments, project)[0]
    elif getattr(arguments, "application", None) is None:
        # A release named only by its id, which belongs to one Organization.
        return None
    else:
        reference = str(arguments.application)
    directory = _agent_homes_directory()

    def require(application_id: str) -> None:
        require_agent_home(
            directory,
            application_id,
            acting,
            intended=arguments.intended_organization,
            login_command=_login_command,
        )

    if change == "agent_slug":
        require(reference)
        return reference
    try:
        application_id = _application_id(client, reference)
    except CloudApiError as exc:
        if exc.category not in {"application_not_found", "application_ambiguous"}:
            raise
        # No one Agent here answers to it, so the command would fail the same way; when this
        # machine knows where an Agent of that name deploys, say so instead.
        known = find_agent_home(directory, reference)
        if known is not None:
            require(known.application)
        raise
    require(application_id)
    return application_id


def _agent_homes_directory() -> Path:
    """The directory whose `agents/` keeps where each Agent deploys: the config's own."""

    return _active_config_path().parent


def _acting_organization(client: CloudApiClient) -> Organization:
    """The Cloud, in its one spelling, and the Organization ``client`` acts in."""

    try:
        api_url = _normalized_api_url(client.api_url)
    except ValueError:
        api_url = client.api_url
    return acting_organization(client, api_url=api_url)


def _client_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    recorder: EvidenceRecorder,
    project: ResolvedCloudProject | RepositoryPreview | None,
    deploy_check: dict[str, Any] | None,
) -> dict[str, Any]:
    if arguments.command == "organizations":
        if arguments.organization_command == "limits":
            return organization_limits_command(arguments, client=client)
        if arguments.organization_command == "telemetry":
            return organization_telemetry_command(arguments, client=client)
        if arguments.organization_command == "tool-guards":
            return tool_guards_command(
                arguments,
                client=client,
                application_id=lambda reference: _application_id(client, reference),
            )
        return {"operation": "organizations", "result": _organizations(client)}
    if arguments.command == "whoami":
        identity = _whoami(client)
        return {"operation": "whoami", "result": identity, "gateway": public_gateway(identity)}
    if arguments.command == "applications":
        return _applications(arguments, client=client)
    if arguments.command == "deploy":
        assert project is not None
        return _deploy(
            arguments,
            client=client,
            recorder=recorder,
            project=project,
            deploy_check=deploy_check,
        )
    if arguments.command == "deployment" and (
        arguments.deployment_command in DEPLOYMENT_LIFECYCLE_ACTIONS
    ):
        return deployment_lifecycle_command(
            arguments,
            client=client,
            application_id=_application_id(client, arguments.application),
            is_transient=_transient_api_error,
            transient_limit=_SERVICE_POLL_TRANSIENT_LIMIT,
        )
    if arguments.command == "deployment":
        return _deployment(arguments, client=client)
    if arguments.command == "rollback":
        return _rollback(arguments, client=client)
    if arguments.command == "runtimes":
        return _runtimes(arguments, client=client)
    if arguments.command == "service":
        return _service(arguments, client=client)
    if arguments.command == "env":
        return _environment(arguments, client=client)
    if arguments.command == "schedule":
        return _schedule(arguments, client=client)
    if arguments.command == "data":
        return data_command(
            arguments,
            client=client,
            application_id=_application_id(client, arguments.application),
        )
    if arguments.command == "database":
        return _database(arguments, client=client)
    if arguments.command == "data-move":
        return data_move_command(
            arguments,
            client=client,
            application_id=_application_id(client, arguments.application),
        )
    if arguments.command == "api-keys":
        return api_keys_command(arguments, client=client)
    if arguments.command == "team":
        return team_command(
            arguments,
            client=client,
            application_id=(
                _application_id(client, arguments.application)
                if getattr(arguments, "application", None) is not None
                else None
            ),
        )
    if arguments.command == "features":
        return features_command(arguments, client=client)
    if arguments.command == "cases":
        return cases_command(
            arguments,
            client=client,
            application_id=_application_id(client, arguments.application),
            recovery_arguments=_cloud_recovery_arguments(arguments),
            state_directory=_agent_homes_directory(),
            signed_in=getattr(arguments, "_cloud_signed_in", None),
        )
    if arguments.command == "reach":
        application_id = caller_id = None
        if getattr(arguments, "caller", None) is not None:
            # `grant` names two Agents, resolved from one read of the Organization's Agents.
            application_id, caller_id = _application_ids(
                client, [arguments.application, arguments.caller]
            )
        elif getattr(arguments, "application", None) is not None:
            application_id = _application_id(client, arguments.application)
        return reach_command(
            arguments,
            client=client,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            application_id=application_id,
            caller_id=caller_id,
        )
    if arguments.command == "gateway":
        application = getattr(arguments, "application", None)
        # A change's Agent is already resolved, and checked, by `_changed_agent`.
        if application and getattr(arguments, "_application_reference", None) is None:
            application = _application_id(client, application)
        return gateway_command(arguments, client=client, application_id=application or None)
    if arguments.command == "connectors":
        return connectors_command(arguments, client)
    if arguments.command == "connections":
        return connections_command(
            arguments,
            client=client,
            application_id=(
                _application_id(client, arguments.application)
                if getattr(arguments, "application", None) is not None
                else None
            ),
            agents=(
                _application_ids(client, arguments.agent)
                if getattr(arguments, "agent", None)
                else None
            ),
        )
    if arguments.command == "agent":
        return agent_command(
            arguments,
            client=client,
            application_id=_application_id(client, arguments.application),
        )
    if arguments.command == "settings":
        return settings_command(
            arguments,
            client=client,
            application_id=_application_id(client, arguments.application),
        )
    if arguments.command == "sandboxes":
        return sandboxes_command(
            arguments,
            client=client,
            application_id=_application_id(client, arguments.application),
        )
    if arguments.command == "activity":
        return activity_command(
            arguments,
            client=client,
            application_id=_application_id(client, arguments.application),
        )
    if arguments.command == "sessions":
        return sessions_command(
            arguments,
            client=client,
            application_id=_application_id(client, arguments.application),
        )
    if arguments.command == "compass":
        return compass_command(
            arguments,
            client=client,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            is_transient=_transient_api_error,
            transient_limit=_SERVICE_POLL_TRANSIENT_LIMIT,
            validate_wait=_validate_wait,
        )
    if arguments.command == "compound":
        return compound_command(
            arguments,
            client=client,
            application_id=(
                _application_id(client, arguments.application)
                if getattr(arguments, "application", None) is not None
                else None
            ),
            is_transient=_transient_api_error,
            transient_limit=_SERVICE_POLL_TRANSIENT_LIMIT,
            validate_wait=_validate_wait,
            recovery_arguments=_cloud_recovery_arguments(arguments),
        )
    if arguments.command == "console":
        return console_command(
            arguments,
            client=client,
            is_transient=_transient_api_error,
            transient_limit=_SERVICE_POLL_TRANSIENT_LIMIT,
            validate_wait=_validate_wait,
        )
    if arguments.command == "inbox":
        return inbox_command(
            arguments,
            client=client,
            application_id=(
                _application_id(client, arguments.application)
                if getattr(arguments, "application", None) is not None
                else None
            ),
            recovery_arguments=_cloud_recovery_arguments(arguments),
        )
    if arguments.command == "notifications":
        return notifications_command(
            arguments,
            client=client,
            agent_ids=lambda references: _application_ids(client, references),
        )
    if arguments.command == "email":
        return email_command(
            arguments,
            client=client,
            application_id=(
                _application_id(client, arguments.application)
                if getattr(arguments, "application", None) is not None
                else None
            ),
            recovery_arguments=_cloud_recovery_arguments(arguments),
        )
    if arguments.command == "eval":
        return eval_command(
            arguments,
            client=client,
            validate_wait=_validate_wait,
            recovery_arguments=_cloud_recovery_arguments(arguments),
        )
    raise CloudCommandError(
        "command_unavailable",
        f"`cayu cloud {arguments.command}` is not available.",
    )


def _login(arguments: argparse.Namespace) -> dict[str, Any]:
    api_url = _login_api_url(arguments)
    # Production keeps the one default login; every other install has a login of its own,
    # so a login never answers for an install it wasn't made for.
    install = None if api_url == _PRODUCTION_API_URL else _install_directory(api_url)
    store = CloudAuthStore() if install is None else CloudAuthStore(install / _INSTALL_LOGIN_FILE)
    auth = WorkOSDeviceAuthClient(
        api_url=api_url,
        timeout_seconds=arguments.timeout_seconds,
    )
    sign_in = auth.sign_in()
    # The portal's sign-in whenever Cloud offers it, whoever signs people in; WorkOS's own device
    # sign-in only on a WorkOS install that doesn't.
    if sign_in.cli_sign_in is not None:
        result = _portal_login(arguments, api_url, sign_in.cli_sign_in)
        if install is None:
            # Production's WorkOS login lives in the default login file, which commands fall
            # back to without a context; the portal sign-in replaces it, so it goes too.
            store.delete()
            forget_organization_credentials(store)
            end_kept_sign_ins(store.path)
        return result
    if sign_in.workos is None:
        if sign_in.authentication in {None, "api_key"}:
            raise CloudAuthError(
                "workos_unavailable",
                "This Cayu Cloud does not offer WorkOS CLI authentication.",
            )
        raise CloudAuthError(
            "cli_sign_in_unavailable",
            f"This Cayu Cloud signs people in with its own identity provider "
            f"({terminal_safe(str(sign_in.authentication))}) but doesn't sign the CLI in yet; update "
            "Cayu Cloud, or use an Organization API key.",
        )
    client_id, api_hostname = sign_in.workos
    authorization = auth.authorize_device(
        client_id=client_id,
        api_hostname=api_hostname,
    )
    print(
        f"Open {authorization.verification_uri} and enter code: {authorization.user_code}",
        file=sys.stderr,
    )
    if not arguments.no_browser:
        webbrowser.open(authorization.verification_uri_complete)
    credentials = auth.poll_for_credentials(
        authorization,
        client_id=client_id,
        api_hostname=api_hostname,
    )
    _confirm_login_identity(arguments, credentials)
    if arguments.organization is not None and arguments.organization != credentials.organization_id:
        # Switch before saving anything: if the Organization is refused, the login and
        # context in use before this command stay as they were.
        switched = auth.refresh(credentials, organization_id=arguments.organization)
        if switched is credentials:
            raise CloudAuthError(
                "login_refresh_unavailable",
                "Couldn't switch Organizations right now; retry this command.",
            )
        _confirm_login_identity(arguments, switched)
        credentials = switched
    if install is not None:
        _create_install_directory(install)
    store.save(credentials)
    # A CLI sign-in through the portal kept for this install before is replaced by this login:
    # ended at Cloud and deleted, so its token doesn't stay live beside it.
    _, replaced_warning = _end_cli_session(
        CliSessionStore(_install_directory(api_url) / CLI_SESSION_FILE),
        timeout_seconds=arguments.timeout_seconds,
    )
    # The earlier login's Agent sign-ins may be another person's or Organization's.
    end_kept_sign_ins(store.path)
    if install is None:
        _clear_active_context()
        context_path = None
        # Nothing is selected, but production gets a context file too, so a command can name
        # production with `--context` as it names any other install.
        context_file = _write_production_context(api_url, store.path)
    else:
        # The install's context names its own login, and is selected like any other context.
        context_path = install / _INSTALL_CONTEXT_FILE
        _write_private_json(
            context_path,
            {
                "api_url": api_url,
                "login_file": _INSTALL_LOGIN_FILE,
                "schema_version": 1,
                "status": "ready",
            },
        )
        _activate_context(context_path)
        context_file = context_path
    result: dict[str, Any] = {
        "operation": "login",
        "result": {
            "api_url": api_url,
            "authentication": "workos",
            # The selected context; None for production, whose login selects none.
            "context": None if context_path is None else str(context_path),
            # The context file to name this Cloud with `--context`, production's included.
            "context_file": str(context_file),
            "organization_id": credentials.organization_id,
            "status": "signed_in",
            "user_id": credentials.user_id,
        },
    }
    if replaced_warning is not None:
        result["warnings"] = [replaced_warning]
    return result


def _portal_login(
    arguments: argparse.Namespace, api_url: str, paths: CliSignInPaths
) -> dict[str, Any]:
    """`cayu cloud login` where Cloud offers its portal sign-in: the person types the
    code the CLI shows on the portal's `/cli` page, and the CLI keeps the Cloud token it then
    gets in the install's own `cli-session.json` (`_cloud_cli_sign_in`)."""

    client = CloudCliSignInClient(api_url=api_url, timeout_seconds=arguments.timeout_seconds)
    started = client.start(paths, client_name=device_name())
    print(
        f"Open {started.verification_uri} and enter code: {started.user_code}",
        file=sys.stderr,
    )
    if not arguments.no_browser:
        # Never with the code in the address: the person types it, so a link alone signs no one in.
        webbrowser.open(started.verification_uri)
    token = client.wait_for_token(paths, started)
    try:
        return _keep_cli_session(arguments, api_url, paths, token)
    except Exception:
        # Nothing usable is kept, so the token Cloud gave is ended rather than left to idle out.
        with contextlib.suppress(CloudAuthError):
            client.logout(access_token=token.access_token, logout_path=paths.logout_path)
        raise


def _keep_cli_session(
    arguments: argparse.Namespace, api_url: str, paths: CliSignInPaths, token: CliToken
) -> dict[str, Any]:
    """Confirm who Cloud signed in with ``token``, then keep it as the install's login."""

    identity = CloudApiClient(
        api_url=api_url, api_key=token.access_token, timeout_seconds=arguments.timeout_seconds
    ).request("GET", "/v1/me")
    try:
        session = CliSession(
            api_url=api_url,
            access_token=token.access_token,
            session_id=token.session_id,
            expires_at=time.time() + token.expires_in,
            logout_path=paths.logout_path,
            authentication=identity.get("authentication", ""),
            organization_id=identity.get("organization_id", ""),
            user_id=identity.get("user_id", ""),
        )
    except ValueError:
        session = None
    if session is None or session.authentication == "api_key":
        raise CloudAuthError("login_failed", "Cayu Cloud rejected the CLI sign-in identity.")
    if arguments.organization not in {None, session.organization_id}:
        raise CloudAuthError(
            "organization_unavailable",
            f"This sign-in acts in Organization {terminal_safe(session.organization_id)}, not "
            f"{terminal_safe(arguments.organization)}; it was ended.",
        )
    install = _install_directory(api_url)
    _create_install_directory(install)
    sessions = CliSessionStore(install / CLI_SESSION_FILE)
    # A sign-in kept here from before is replaced; it is ended rather than left to idle out.
    _end_cli_session(sessions, timeout_seconds=arguments.timeout_seconds)
    # A WorkOS login kept here from before would be another person's, or a stale one.
    login = CloudAuthStore(install / _INSTALL_LOGIN_FILE)
    login.delete()
    forget_organization_credentials(login)
    end_kept_sign_ins(login.path)
    sessions.save(session)
    context_path = install / _INSTALL_CONTEXT_FILE
    try:
        _write_private_json(
            context_path,
            {
                "api_url": api_url,
                "cli_session_file": CLI_SESSION_FILE,
                # The WorkOS login file stays named and absent, so an older CLI, which doesn't
                # read `cli_session_file`, finds no login instead of failing.
                "login_file": _INSTALL_LOGIN_FILE,
                "schema_version": 1,
                "status": "ready",
            },
        )
        _activate_context(context_path)
    except Exception:
        # The token is about to be ended; a file still holding it would only be refused later.
        with contextlib.suppress(CloudAuthError):
            sessions.delete()
        raise
    return {
        "operation": "login",
        "result": {
            "api_url": api_url,
            "authentication": session.authentication,
            "context": str(context_path),
            "context_file": str(context_path),
            "organization_id": session.organization_id,
            "status": "signed_in",
            "user_id": session.user_id,
        },
    }


def _context_cli_session(context_path: Path, context: dict[str, Any]) -> CliSessionStore | None:
    """Where a context keeps its CLI sign-in through the portal, or None when it has none."""

    if "cli_session_file" not in context:
        return None
    return CliSessionStore(_context_file_path(context_path, str(context["cli_session_file"])))


def _require_cli_session_for(session: CliSession, *, api_url: str) -> CliSession:
    """The saved CLI sign-in, made for the Cloud at ``api_url`` and not yet ended."""

    login = _login_command(api_url)
    if session.api_url != api_url:
        raise CloudAuthError(
            "login_api_mismatch",
            f"The saved sign-in belongs to another Cayu Cloud; run `{login}`.",
        )
    if session.expires_at <= time.time():
        raise CloudAuthError("login_expired", f"The Cayu Cloud sign-in ended; run `{login}`.")
    return session


def _end_cli_session(
    sessions: CliSessionStore, *, timeout_seconds: float
) -> tuple[bool, str | None]:
    """End the CLI sign-in kept at ``sessions`` at Cloud and delete it here: whether there was
    one, and a warning when Cloud couldn't end it."""

    try:
        session = sessions.load()
    except CloudAuthError:
        session = None
    warning = None
    if session is not None:
        try:
            ended = CloudCliSignInClient(
                api_url=session.api_url, timeout_seconds=timeout_seconds
            ).logout(access_token=session.access_token, logout_path=session.logout_path)
        except CloudAuthError:
            ended = False
        if not ended:
            warning = (
                f"{session.api_url} couldn't end this CLI sign-in, so it was only removed here; "
                "it ends after 7 days without use, or revoke it on the portal's /cli page."
            )
    return sessions.delete(), warning


def _confirm_login_identity(
    arguments: argparse.Namespace, credentials: CloudAuthCredentials
) -> None:
    """Refuse a WorkOS login Cloud doesn't see as this person in this Organization."""

    identity = CloudApiClient(
        api_url=credentials.api_url,
        api_key=credentials.access_token,
        timeout_seconds=arguments.timeout_seconds,
    ).request("GET", "/v1/me")
    if (
        identity.get("authentication") != "workos"
        or identity.get("organization_id") != credentials.organization_id
        or identity.get("user_id") != credentials.user_id
    ):
        raise CloudAuthError(
            "login_failed",
            "Cayu Cloud rejected the WorkOS login identity.",
        )


def _whoami(client: CloudApiClient) -> dict[str, Any]:
    """Cloud's answer about the credential; a refused one discovers nothing, the Gateway's
    public address included."""

    try:
        return client.request("GET", "/v1/me")
    except CloudApiError as exc:
        raise _sign_in_refused(exc, "whoami", client) from None


def _sign_in_refused(exc: CloudApiError, command: str, client: CloudApiClient) -> CloudApiError:
    """``exc`` in words when it is Cloud refusing the credential (HTTP 401) as it reads who the
    command acts as: a saved login's as `login_required`, to sign in again; an Organization API
    key's keeps its category and says to replace the key. Any other error as it is."""

    if exc.status_code != 401:
        return exc
    found = (
        "nothing about it was discovered, the Gateway's public address included"
        if command == "whoami"
        else "nothing was done"
    )
    if client.login is None:
        # An Organization API key (`--api-key-file`, a context's key or CAYU_CLOUD_API_KEY):
        # signing in again doesn't replace it, so scripts keep its category.
        return _reworded(
            exc,
            f"{exc} Cayu Cloud refused this Organization API key: revoked, expired, or for "
            f"another Cayu Cloud (check the API URL), so {found}. An Organization admin makes a "
            "new one with `cayu cloud api-keys create`.",
        )
    return _reworded(
        exc,
        f"{exc} Cayu Cloud didn't accept this sign-in, so {found}. Sign in again with "
        f"`{_login_command(client.api_url)}`.",
        category="login_required",
    )


def _organizations(client: CloudApiClient) -> dict[str, Any]:
    """The person's Organizations (`GET /v1/me/organizations`), `current` marking this login's."""

    try:
        result = client.request("GET", "/v1/me/organizations")
    except CloudApiError as exc:
        if exc.status_code == 403:
            raise CloudApiError(
                "login_required",
                "Listing your Organizations needs `cayu cloud login`; an Organization API key "
                "belongs to one Organization.",
                status_code=403,
            ) from None
        raise
    items = result.get("items")
    if not isinstance(items, list):
        raise CloudApiError("api_response_invalid", "Cayu Cloud's Organization list is invalid.")
    current = next(
        (item.get("id") for item in items if isinstance(item, dict) and item.get("current")), None
    )
    return {"current_organization_id": current, "items": items}


def _use_organization(arguments: argparse.Namespace, organization_id: str) -> dict[str, Any]:
    """Switch the saved login to ``organization_id`` and confirm Cloud sees it there."""

    store, api_url, warning, context_path = _selected_login(arguments.context)
    sessions = (
        None
        if context_path is None
        else _context_cli_session(context_path, _read_context(context_path))
    )
    if sessions is not None and sessions.load() is not None:
        raise CloudAuthError(
            "organization_switch_unavailable",
            "A CLI sign-in through the portal acts in its one Organization; to act in another, "
            "use an API key of that Organization.",
        )
    _require_login_for(store.load(), api_url=api_url)
    if context_path is None:
        _require_default_cloud_address(
            _configured_cloud_api_url(arguments, context=None, context_path=None)
        )
    credentials = switch_cloud_organization(
        store, organization_id, timeout_seconds=arguments.timeout_seconds
    )
    end_kept_sign_ins(store.path)
    identity = CloudApiClient(
        api_url=credentials.api_url,
        api_key=credentials.access_token,
        timeout_seconds=arguments.timeout_seconds,
    ).request("GET", "/v1/me")
    if identity.get("organization_id") != organization_id:
        raise CloudAuthError(
            "login_failed", "Cayu Cloud didn't accept the login in that Organization."
        )
    if api_url == _PRODUCTION_API_URL:
        # A selected context's key would otherwise keep acting in the earlier Organization.
        # An install's own login context already acts with the switched login.
        _clear_active_context()
    result: dict[str, Any] = {
        "operation": "organizations.use",
        "result": {
            "api_url": credentials.api_url,
            "organization_id": credentials.organization_id,
            "role": identity.get("role"),
            "status": "switched",
            "user_id": credentials.user_id,
        },
    }
    if warning is not None:
        result["warnings"] = [warning]
    return result


def _hosts(arguments: argparse.Namespace) -> dict[str, Any]:
    """`cayu cloud hosts` for the Cloud the other commands would act on, without a login."""

    context_path = _selected_context_path(arguments.context)
    context = _read_context(context_path) if context_path is not None else {}
    api_url = (
        _configured_cloud_api_url(arguments, context=context, context_path=context_path)
        or _PRODUCTION_API_URL
    )
    lookup: Callable[[], str] | None = None
    if arguments.application is not None:

        def lookup() -> str:
            # `_cloud_client` acts on the Cloud this lists or refuses (`context_api_mismatch`),
            # so the Agent's hosts are never another install's.
            client = _cloud_client(
                arguments,
                context=context,
                context_path=context_path,
                organization=arguments._cloud_organization,
            )
            return agent_address(client, _application_id(client, arguments.application))

    return hosts_command(
        api_url=api_url,
        timeout_seconds=arguments.timeout_seconds,
        agent_address=lookup,
        lookup_failures=(CloudApiError, CloudAuthError, CloudCommandError, ValueError),
    )


def _login_api_url(arguments: argparse.Namespace) -> str:
    context_path = _selected_context_path(arguments.context)
    context_url = None
    if context_path is not None and _context_source(arguments.context) != "persisted":
        context_url = _context_api_url(_read_context(context_path))
    if arguments.api_url is None:
        return context_url or _PRODUCTION_API_URL
    if context_url is not None and context_url != arguments.api_url:
        raise CloudCommandError(
            "invalid_input",
            "--api-url names another Cayu Cloud than the selected context; give one of them.",
        )
    return arguments.api_url


def _context_api_url(context: dict[str, Any]) -> str:
    """A context's `api_url` in its one spelling (`_normalized_api_url`)."""

    try:
        return _normalized_api_url(str(context["api_url"]))
    except ValueError:
        raise CloudCommandError(
            "context_invalid",
            "The selected context's api_url isn't an https:// URL (http:// only on loopback) "
            "without credentials, query or fragment.",
        ) from None


def _install_api_url(value: str) -> str:
    """`login --api-url`: ``value`` in its one spelling (`_normalized_api_url`), which a saved
    login also accepts, so the URL is refused before the browser sign-in rather than after."""

    try:
        api_url = _normalized_api_url(value)
        _canonical_http_url(api_url, "API URL")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be an https:// URL (http:// only on loopback) without credentials, query or "
            "fragment"
        ) from exc
    return api_url


def _normalized_api_url(value: str) -> str:
    """``value`` as one spelling per Cloud: lowercase scheme and host, the host in IDNA, no
    default port and no trailing slash, so a differently written production URL is production
    and one install never gets two logins. Plain http is accepted only on loopback, by the same
    rule as the API client. An invalid URL raises ValueError."""

    parsed = urlsplit(value.strip())
    scheme = parsed.scheme.lower()
    if (
        scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Cayu Cloud API URL is invalid.")
    if scheme == "http" and not _is_loopback(parsed.hostname):
        raise ValueError("Cayu Cloud API URL must use HTTPS outside loopback.")
    try:
        host = (parsed.hostname or "").encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError("Cayu Cloud API URL host is invalid.") from exc
    port = parsed.port
    if ":" in host:
        host = f"[{host}]"
    if port is not None and port != {"https": 443, "http": 80}[scheme]:
        host = f"{host}:{port}"
    return f"{scheme}://{host}{parsed.path}".rstrip("/")


def _install_directory(api_url: str) -> Path:
    """Where `login --api-url` keeps that install's context and login, beside the selection.

    The host names it for people; the digest of the whole URL keeps two installs apart.
    """

    digest = hashlib.sha256(api_url.encode("utf-8")).hexdigest()[:12]
    name = f"{_slug(urlsplit(api_url).netloc)}-{digest}"
    return _active_config_path().parent / _INSTALLS_DIRECTORY / name


def _write_production_context(api_url: str, login: Path) -> Path:
    """Write, without selecting, a context for production's default login.

    Production's login lives in the one default login file and selects no context; this file
    only lets a command name production with `--context PATH`. It names that login file by its
    absolute path, so signing out through it deletes the same login `logout` deletes.
    """

    directory = _install_directory(api_url)
    _create_install_directory(directory)
    path = directory / _INSTALL_CONTEXT_FILE
    _write_private_json(
        path,
        {
            "api_url": api_url,
            "login_file": str(login.expanduser().resolve()),
            "schema_version": 1,
            "status": "ready",
        },
    )
    return path


def _create_install_directory(directory: Path) -> None:
    """Create an install's directory, and the config and `installs` directories it is in, each
    private to the user (`mkdir(parents=True, mode=...)` applies the mode only to the last)."""

    installs = directory.parent
    installs.parent.parent.mkdir(parents=True, exist_ok=True)
    for level in (installs.parent, installs, directory):
        level.mkdir(mode=0o700, exist_ok=True)


def _context_login(context_path: Path, context: dict[str, Any]) -> CloudAuthStore | None:
    """The saved login a context signs in with (`login --api-url`), or None for an API key."""

    if "login_file" not in context:
        return None
    return CloudAuthStore(_context_file_path(context_path, str(context["login_file"])))


def _require_context_credential(context_path: Path, context: dict[str, Any]) -> str:
    """Check that the context's API key or login is there; its kind of authentication."""

    sessions = _context_cli_session(context_path, context)
    session = None if sessions is None else sessions.load()
    if session is not None:
        return _require_cli_session_for(session, api_url=_context_api_url(context)).authentication
    store = _context_login(context_path, context)
    if store is None:
        _read_api_key_file(_context_file_path(context_path, str(context["api_key_file"])))
        return "file"
    _require_login_for(store.load(), api_url=_context_api_url(context))
    return "workos"


def _require_login_for(
    credentials: CloudAuthCredentials | None, *, api_url: str
) -> CloudAuthCredentials:
    """The saved login, made for the Cloud at ``api_url``; never one made for another."""

    login = _login_command(api_url)
    if credentials is None:
        raise CloudAuthError("login_required", f"Sign in first with `{login}`.")
    if credentials.api_url != api_url:
        raise CloudAuthError(
            "login_api_mismatch",
            f"The saved login belongs to another Cayu Cloud; run `{login}`"
            + (" to sign in to production." if api_url == _PRODUCTION_API_URL else "."),
        )
    return credentials


def _require_default_cloud_address(configured_api_url: str | None) -> None:
    """Refuse a `CAYU_CLOUD_API_URL` other than `_PRODUCTION_API_URL`, the default Cloud URL
    that the saved login without a context is for; ``configured_api_url`` is in its one
    spelling (`_normalized_api_url`)."""

    if configured_api_url is None or configured_api_url == _PRODUCTION_API_URL:
        return
    raise CloudAuthError(
        "context_api_mismatch",
        f"CAYU_CLOUD_API_URL names {configured_api_url}, but the saved login is for "
        f"{_PRODUCTION_API_URL}. Sign in to {configured_api_url} with "
        f"`{_login_command(configured_api_url)}`, or select its context, and run this again.",
    )


def _login_command(api_url: str) -> str:
    """The command that signs in to the Cloud at ``api_url``."""

    if api_url == _PRODUCTION_API_URL:
        return "cayu cloud login"
    return shlex.join(["cayu", "cloud", "login", "--api-url", api_url])


def _selected_login(
    explicit: Path | None,
) -> tuple[CloudAuthStore, str, str | None, Path | None]:
    """The login `logout` and `organizations use` change, its Cloud, a warning, and the context
    it came from: the selected context's own login, or the default production login.

    A context named with `--context` or `CAYU_CLOUD_CONTEXT` must be readable. A persisted
    selection that can't be read any more (its file was deleted, say) would otherwise keep
    every login from being signed out, so it falls back to the production login and says so.
    """

    try:
        context_path = _selected_context_path(explicit)
        context = None if context_path is None else _read_context(context_path)
    except CloudCommandError:
        if _context_source(explicit) != "persisted":
            raise
        return CloudAuthStore(), _PRODUCTION_API_URL, _unreadable_selection_warning(), None
    if context_path is not None and context is not None:
        store = _context_login(context_path, context)
        if store is not None:
            return store, _context_api_url(context), None, context_path
    return CloudAuthStore(), _PRODUCTION_API_URL, None, None


def _unreadable_selection_warning() -> str:
    """Name the persisted selection that can't be read, and an install login it leaves."""

    try:
        selected = _persisted_context_path()
    except CloudCommandError:
        selected = None
    named = _active_config_path() if selected is None else selected
    warning = (
        f"The selected Cayu Cloud context {named} can't be read, so this acted on the "
        "production login; clear the selection with `cayu cloud context clear`."
    )
    if selected is not None:
        login = selected.parent / _INSTALL_LOGIN_FILE
        if _is_install_login(login) and login.exists():
            warning += f" That install's login is still at {login}; delete it to sign out there."
    return warning


def _is_install_login(path: Path) -> bool:
    """Whether ``path`` is the `auth.json` of an install `login --api-url` keeps."""

    installs = _active_config_path().parent / _INSTALLS_DIRECTORY
    resolved = path.expanduser().resolve()
    return resolved.name == _INSTALL_LOGIN_FILE and resolved.parent.parent == installs.resolve()


def _own_install_login(login: Path, context: Path | None) -> bool:
    """Whether ``login`` is an install's `auth.json`, selected through its own `context.json`."""

    return (
        context is not None
        and _is_install_login(login)
        and context.expanduser().resolve()
        == login.expanduser().resolve().parent / _INSTALL_CONTEXT_FILE
    )


def _logout(arguments: argparse.Namespace) -> dict[str, Any]:
    """Delete the login in use: the selected install context's own login, or production's.

    An install's own `installs/<install>/auth.json`, selected through that install's own
    `context.json` beside it, is always deleted, even when it is corrupt. Any other `login_file`
    a context names is deleted only when it holds a saved login for that install, so a context
    that names some other file, another install's login included, never removes it.
    """

    store, api_url, warning, context_path = _selected_login(arguments.context)
    sessions = (
        None
        if context_path is None
        else _context_cli_session(context_path, _read_context(context_path))
    )
    if sessions is not None:
        # A CLI sign-in through the portal is ended at Cloud too, then deleted here.
        session_signed_out, session_warning = _end_cli_session(
            sessions, timeout_seconds=arguments.timeout_seconds
        )
        if session_signed_out:
            result = _logout_result(api_url, sessions.path, signed_out=True)
            warnings = [text for text in (warning, session_warning) if text is not None]
            if warnings:
                result["warnings"] = warnings
            return result
    if context_path is not None and not _own_install_login(store.path, context_path):
        try:
            credentials = store.load()
        except CloudAuthError:
            raise CloudAuthError(
                "cloud_auth_unavailable",
                "The context's login file isn't a Cayu Cloud login; it was kept.",
            ) from None
        if credentials is not None and credentials.api_url != api_url:
            raise CloudAuthError(
                "login_api_mismatch",
                "The context's login file holds a login for another Cayu Cloud; it was kept.",
            )
    signed_out = store.delete()
    # The other Organizations' access tokens `--organization` kept go with the login.
    forget_organization_credentials(store)
    # Then the Agent sign-ins kept beside it: with the login gone first, a command still running
    # can neither open a new one nor keep one (`_cloud_agent_sign_ins.login_is_current`).
    end_kept_sign_ins(store.path)
    result = _logout_result(api_url, store.path, signed_out=signed_out)
    if warning is not None:
        result["warnings"] = [warning]
    return result


def _logout_result(api_url: str, login: Path, *, signed_out: bool) -> dict[str, Any]:
    return {
        "operation": "logout",
        "result": {
            "api_url": api_url,
            "login": str(login),
            "signed_out": signed_out,
            "status": "signed_out",
        },
    }


def _activate_context(context_path: Path) -> dict[str, Any]:
    selected = context_path.expanduser().resolve()
    context = _read_context(selected)
    _require_context_credential(selected, context)
    _write_private_json(
        _active_config_path(),
        {"active_context": str(selected), "schema_version": 1},
    )
    return {
        "context": str(selected),
        "deployment_id": context.get("deployment_id"),
        "region": context.get("region"),
        "status": "active",
    }


def _context_summary(explicit: Path | None) -> dict[str, Any]:
    selected, context = _selected_context(explicit)
    authentication = _require_context_credential(selected, context)
    return {
        "api_url": context["api_url"],
        "authentication": authentication,
        "context": str(selected),
        "deployment_id": context.get("deployment_id"),
        "region": context.get("region"),
        "source": _context_source(explicit),
        "status": "active",
    }


def _clear_active_context() -> dict[str, Any]:
    config_path = _active_config_path()
    cleared = config_path.exists()
    try:
        config_path.unlink(missing_ok=True)
    except OSError as exc:
        raise CloudCommandError(
            "context_config_unavailable",
            "Could not clear the active Cayu Cloud context.",
        ) from exc
    return {
        "cleared": cleared,
        "status": "inactive",
    }


def _deploy_check(project: ResolvedCloudProject, *, skip: bool) -> dict[str, Any] | None:
    """Run the local deploy check before anything is uploaded; refuse on blocking findings."""

    if project.root is None:
        # A repository source is built from its remote revision, not this checkout.
        return None
    from cayu.cli._cloud_deploy_check import (
        deploy_check_hint,
        deploy_check_refusal,
        run_cloud_deploy_check,
    )
    from cayu.cli._worker_process_check import is_cayu_worker_command

    manifest = project.manifest
    serves_web = manifest.web is not None
    worker_command = None if manifest.worker is None else manifest.worker.command
    if skip:
        checks_worker = is_cayu_worker_command(worker_command)
        return {"status": "skipped"} if serves_web or checks_worker else None
    check = run_cloud_deploy_check(
        project.root,
        serves_web=serves_web,
        web_command=manifest.web.command if manifest.web is not None else None,
        worker_command=worker_command,
        worker_environment=manifest.runtime_environment,
    )
    if check.status == "not_applicable":
        return None
    if check.status == "failed":
        raise _CloudDeployCheckError(
            deploy_check_refusal(check),
            details={
                "deploy_check": check.public_dict(),
                "hint": deploy_check_hint(check),
            },
        )
    return check.public_dict()


def _deploy_target(
    arguments: argparse.Namespace, project: ResolvedCloudProject | RepositoryPreview
) -> tuple[str, str]:
    """The slug of the Agent `deploy` creates or updates, and the name it creates it with: the
    manifest's, which a repository's preview read in Cloud."""

    if isinstance(project, RepositoryPreview):
        return project.application, project.name
    return str(arguments.application or project.manifest.application), project.manifest.name


_PREVIEW = "/v1/repositories/manifest"
_REPOSITORY_MANIFEST = "cayu-cloud.toml"


def _repository_deploy_project(
    arguments: argparse.Namespace, *, client: CloudApiClient, source: RepositoryDeploySource
) -> ResolvedCloudProject | RepositoryPreview:
    """What a repository deploy builds, asked of Cloud before any Agent is created or resolved.

    Cloud reads the manifest at the ref (`POST /v1/repositories/manifest`), which names the
    Agent and the commit the deploy then pins. A Cayu Cloud without repository builds answers
    that route with a bare 404: it deploys an exact commit as it always has, from the manifest
    read here with the person's own GitHub login.
    """

    # An Agent named with --application is read through as that Agent's deploy would be, so
    # its connections count; one that doesn't exist yet can only be the manifest's.
    named = arguments.application
    existing = named is not None and any(
        isinstance(item, dict) and item.get("id") == named
        for item in client.request("GET", "/v1/applications").get("items", [])
    )
    try:
        answer = client.request(
            "POST",
            _PREVIEW,
            payload={**source.request_payload(), **({"application": named} if existing else {})},
        )
    except CloudApiError as exc:
        # The framework's own answer for a route it doesn't have: exactly {"detail": "Not Found"}.
        if exc.status_code == 404 and exc.code is None and exc.detail == "Not Found":
            return _repository_project_on_older_cloud(source)
        if (
            Path(source.manifest_path).name != _REPOSITORY_MANIFEST
            and exc.status_code == 422
            and exc.code is None
        ):
            raise CloudCommandError(
                "manifest_invalid",
                "Cayu Cloud builds from a manifest named cayu-cloud.toml: give --manifest-path "
                "as a relative path to one, such as agents/desk/cayu-cloud.toml.",
            ) from exc
        _raise_repository_refusal(exc, source=source, agent=named if existing else None)
        raise
    preview = _checked_preview(answer, source=source)
    if _requested_candidate(arguments) is not None:
        raise CloudCommandError(
            "invalid_input",
            "--no-promote stages a candidate from a local directory; Cayu Cloud publishes a "
            "Release it builds from a repository. Deploy a checkout of the commit instead: "
            "`cayu cloud deploy . --no-promote ...`.",
        )
    if named is not None and preview.application != named:
        raise _CloudRepositoryRefusalError(
            _application_mismatch(preview.application, named, source=source),
            code="application_mismatch",
            details={"application": preview.application},
        )
    ref = "" if preview.ref is None else f" ({preview.ref})"
    print(
        terminal_safe(
            f"cayu cloud: Cayu Cloud read {source.manifest_path} in {source.full_name} at "
            f"{preview.revision}{ref} through the {preview.connection} connection; it deploys "
            f"{preview.application}."
        ),
        file=sys.stderr,
    )
    return preview


def _checked_preview(
    answer: dict[str, Any], *, source: RepositoryDeploySource
) -> RepositoryPreview:
    fields = {
        key: answer.get(key)
        for key in ("application", "name", "version", "revision", "ref", "connection")
    }
    if not (
        all(
            isinstance(value, str) or (key == "ref" and value is None)
            for key, value in fields.items()
        )
        and is_application_slug(str(fields["application"]))
        and re.fullmatch(r"[0-9a-f]{40}", str(fields["revision"])) is not None
    ):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud returned an invalid repository manifest."
        )
    return RepositoryPreview(
        source=source,
        application=str(fields["application"]),
        name=str(fields["name"]),
        version=str(fields["version"]),
        revision=str(fields["revision"]),
        ref=None if fields["ref"] is None else str(fields["ref"]),
        connection=str(fields["connection"]),
    )


def _application_mismatch(
    manifest_agent: str, named: str, *, source: RepositoryDeploySource
) -> str:
    return (
        f"{source.manifest_path} in {source.full_name} deploys {manifest_agent}, not {named}, "
        f"so nothing was deployed. Deploy it with --application {manifest_agent} or without "
        "--application, or change the manifest's application."
    )


def _repository_project_on_older_cloud(source: RepositoryDeploySource) -> ResolvedCloudProject:
    """The exact commit a Cayu Cloud without repository builds deploys, read here as before
    with the person's own GitHub login; a ref or a named connection it can't take."""

    if source.revision is None or source.connection is not None:
        raise CloudCommandError(
            "repository_build_unsupported",
            "This Cayu Cloud can't build from a repository, so nothing was deployed. Deploy an "
            "exact commit with --revision SHA and no --connection (its cayu-cloud.toml is read "
            "with your GitHub login), or a checkout with `cayu cloud deploy .`.",
        )
    print(
        "cayu cloud: This Cayu Cloud can't build from a repository; reading the manifest at "
        "the commit with your GitHub login instead.",
        file=sys.stderr,
    )
    return resolve_project(
        source.repository, manifest_path=Path(source.manifest_path), revision=source.revision
    )


def _repository_idempotency_key(
    *,
    application_id: str,
    preview: RepositoryPreview,
    acknowledge_breaking: Sequence[int],
    session_choice: dict[str, Any] | None,
    acknowledge_dropped: Sequence[str] = (),
) -> str:
    """The key of a repository build: the same commit, manifest and choices replay their
    Release, as a local deploy of unchanged source does."""

    identity = json.dumps(
        [
            application_id,
            preview.source.full_name.lower(),
            preview.connection,
            preview.revision,
            # The ref sent as the commit's label: another ref, or none, is another request.
            preview.source.ref,
            preview.source.manifest_path,
            sorted(set(acknowledge_breaking)),
            session_choice,
        ]
        # Only when given, so a deploy without them keeps the key it always had.
        + (
            [{"acknowledge_dropped_changes": sorted(set(acknowledge_dropped))}]
            if acknowledge_dropped
            else []
        ),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return "deploy-repository:" + hashlib.sha256(identity).hexdigest()


def _submit_repository_build(
    client: CloudApiClient,
    *,
    application_id: str,
    preview: RepositoryPreview,
    payload: dict[str, Any] | None,
    idempotency_key: str,
    explain: Callable[[CloudApiError], None],
) -> tuple[dict[str, Any], bool]:
    """Ask Cloud to build the Agent's Release from the previewed commit, and whether the
    Release is one Cloud built from it before, taken up as a local deploy takes up its earlier
    Release of the same source: `release_exists`, or a key an earlier request of that commit
    used (an HTTP 409 with no code, or `idempotency_conflict`)."""

    try:
        release = client.request(
            "POST",
            f"/v1/applications/{application_id}/deployments/repository",
            payload={**preview.deploy_payload(), **(payload or {})},
            idempotency_key=idempotency_key,
        )
    except CloudApiError as exc:
        # Refusals of the deploy itself, before any Cloud's repository refusal is read.
        explain(exc)
        key_reused = exc.status_code == 409 and exc.code in {None, "idempotency_conflict"}
        if exc.code != "release_exists" and not key_reused:
            _raise_repository_refusal(exc, source=preview.source, agent=application_id)
            raise
        version = (exc.body or {}).get("version")
        existing = _deployment_matching(
            client,
            application_id=application_id,
            matches=lambda item: item.get("version") == (version or preview.version),
        )
        if existing is None:
            raise
        return existing, True
    return release, False


def _repository_source_result(
    release: dict[str, Any], *, preview: RepositoryPreview
) -> dict[str, Any]:
    """Where Cloud read a Release it built from a repository, as `deploy` reports it."""

    # The Release's own record, which for a Release followed again (`release_exists`, or a
    # replay) can differ from the preview: another connection or ref built that commit.
    recorded = release.get("repository_source")
    if recorded is None:
        return _legacy_repository_source(release)
    fields = (
        {
            key: recorded.get(key)
            for key in ("archive_digest", "commit_sha", "connection", "manifest_path", "ref")
        }
        if isinstance(recorded, dict)
        else {}
    )
    if not (
        fields
        and all(
            isinstance(value, str) or (key == "ref" and value is None)
            for key, value in fields.items()
        )
    ):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud returned a repository Release without its source."
        )
    return {
        "connection": fields["connection"],
        "content_digest": fields["archive_digest"],
        "kind": "repository_build",
        "manifest": fields["manifest_path"],
        # The ref Cloud recorded as the commit's label; null for a commit deployed by itself.
        "ref": fields["ref"],
        "repository": preview.source.repository,
        "revision": fields["commit_sha"],
    }


def _legacy_repository_source(release: dict[str, Any]) -> dict[str, Any]:
    """The source of a Release an earlier CLI deployed from the same commit, which records
    only the manifest's repository and revision: read through no connection, with no ref."""

    manifest = release.get("manifest")
    source = manifest.get("source") if isinstance(manifest, dict) else None
    repository = source.get("repository") if isinstance(source, dict) else None
    revision = source.get("revision") if isinstance(source, dict) else None
    if not isinstance(repository, str) or not isinstance(revision, str):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud returned a repository Release without its source."
        )
    return {
        "connection": None,
        "content_digest": None,
        "kind": "repository",
        "manifest": None,
        "ref": None,
        "repository": repository,
        "revision": revision,
    }


def _release_has_processes(release: dict[str, Any]) -> bool:
    """Whether a Release Cloud built declares processes for its service to run."""

    manifest = release.get("manifest")
    runtime = manifest.get("runtime") if isinstance(manifest, dict) else None
    return isinstance(runtime, dict) and any(
        runtime.get(key) for key in ("web", "worker", "schedules")
    )


class _CloudRepositoryRefusalError(CloudCommandError):
    """Cloud refused to build the Agent from the repository, with what to do next."""

    def __init__(self, message: str, *, code: str, details: dict[str, object]) -> None:
        super().__init__("repository_deploy_refused", message)
        self.details = {"code": code, **details}


def _raise_repository_refusal(
    exc: CloudApiError, *, source: RepositoryDeploySource, agent: str | None
) -> None:
    """Explain Cloud's refusal to read or build the repository, with the next step for each
    code; ``agent`` is the Agent it was read for, None for any Agent."""

    code = exc.code
    if code is None:
        _raise_invalid_repository_request(exc)
        return
    body = exc.body or {}
    reason = safe_text(body.get("message"), 512) or str(exc)
    listed = body.get("connections")
    names = (
        [name for name in listed if isinstance(name, str) and safe_text(name, 63) == name]
        if isinstance(listed, list)
        else []
    )
    details: dict[str, object] = {} if not isinstance(listed, list) else {"connections": names}
    if code == "connection_required" and agent is None and names:
        next_step = (
            "These GitHub App connections exist but can't be used here (not ready, or "
            f"available only to some Agents): {', '.join(names)}; pass --application AGENT or "
            "make one available to every Agent."
        )
    elif code == "connection_required":
        next_step = (
            "Add a GitHub App connection installed on the repository: `cayu cloud connections "
            "add github-app --name NAME --credential app_id=APP_ID --credential "
            f"private_key=@KEY_FILE{'' if agent is None else f' --agent {agent}'}`, then deploy "
            "again."
        )
    elif code == "connection_ambiguous":
        next_step = (
            f"Pass --connection with one of: {', '.join(names)}."
            if names
            else "Pass --connection NAME to choose one."
        )
    elif code in {"too_many_calls", "too_many_previews"}:
        wait = exc.retry_after
        next_step = (
            "Run the same command again in a minute."
            if wait is None
            else f"Run the same command again in {wait} seconds."
        )
    elif code == "application_mismatch":
        manifest_agent = safe_text(body.get("application"), 63)
        if manifest_agent is None or agent is None:
            return
        raise _CloudRepositoryRefusalError(
            _application_mismatch(manifest_agent, agent, source=source),
            code=code,
            details={"application": manifest_agent},
        ) from exc
    else:
        next_step = _REPOSITORY_NEXT_STEPS.get(code, "").format(
            connection=source.connection or "NAME",
            repository=source.full_name,
            agent=agent or "AGENT",
        )
        if not next_step:
            return
    raise _CloudRepositoryRefusalError(
        f"{reason.rstrip('.')}. {next_step}", code=code, details=details
    ) from exc


def _raise_invalid_repository_request(exc: CloudApiError) -> None:
    """Show why Cloud's validation refused a repository request (an HTTP 422 with no code):
    its plain-text detail, or its errors' messages, bounded."""

    if exc.status_code != 422:
        return
    reason = exc.detail or "; ".join(exc.validation_messages)
    if len(reason) > _INVALID_REQUEST_LIMIT:
        reason = reason[: _INVALID_REQUEST_LIMIT - 3].rstrip() + "..."
    if reason:
        raise CloudCommandError(
            "repository_request_invalid", f"Cayu Cloud refused the request: {reason}"
        ) from exc


_INVALID_REQUEST_LIMIT = 512


_REPOSITORY_NEXT_STEPS = {
    "connection_not_available": (
        "An admin makes it available: `cayu cloud connections agents {connection} --agent {agent}`."
    ),
    "connection_not_found": "`cayu cloud connections list` lists the Organization's connections.",
    "connection_not_ready": "`cayu cloud connections check {connection}` checks it again.",
    "connector_not_buildable": "Pass --connection with a github-app connection.",
    "manifest_invalid": "Fix the manifest in the repository, push, and deploy again.",
    "repository_not_installed": (
        "Install the connection's GitHub App on {repository}, then deploy again."
    ),
    "scope_not_allowed": (
        "Give the GitHub App the Contents: read permission, then run `cayu cloud connections "
        "check {connection}`."
    ),
    "source_fetch_timeout": "Run the same command again.",
    "source_not_found": "Check the repository, --ref or --revision, and --manifest-path.",
    "source_too_large": (
        "Deploy a smaller subdirectory with --manifest-path, or a checkout with "
        "`cayu cloud deploy .`."
    ),
}


def _deploy(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    recorder: EvidenceRecorder,
    project: ResolvedCloudProject | RepositoryPreview,
    deploy_check: dict[str, Any] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    reference, name = _deploy_target(arguments, project)
    application = _resolve_application(client, reference=reference, name=name)
    # Before anything is uploaded, so no worker of the release starts unpaused.
    paused = (
        _pause_before_deploy(client, application_id=str(application["id"]))
        if getattr(arguments, "paused", False)
        else None
    )
    # The release the Agent served before this command; a promote below changes `application`.
    selected_before = application.get("current_deployment_id")
    correlation_id = _correlation_id("deploy")
    acknowledged = _acknowledged_revisions(arguments)
    acknowledgement = _acknowledgement_payload(acknowledged)
    # Promoted Compound changes this source drops on purpose. Sent only where a Release is
    # created, under a key that names them, so a repeat of this command replays exactly this
    # request; a retry of a Release isn't checked for them, so it never carries them.
    dropped = acknowledged_changes(arguments)
    dropped_payload = acknowledgement_payload(dropped)

    def explain_refusal(exc: CloudApiError) -> None:
        raise_acknowledgement_unsupported(exc)
        prefix, relied_on = _suggestion_prefix(arguments)
        raise_kept_change_refusal(
            exc,
            deploy_command=_deploy_command(arguments, prefix),
            pull_command=prefix,
            pull_options=_pull_options(arguments, project),
            relied_on=relied_on,
        )

    # Every explicit choice, including default wait, goes to create/retry/promote.
    # Its presence also belongs in the key because it overrides source consent.
    session_choice = _session_choice(arguments)
    session_payload = _session_choice_payload(arguments)
    candidate = _requested_candidate(arguments)
    # `--no-promote` stages a candidate, which nothing this command does publishes.
    staging = candidate is not None
    retry_payload = {**(acknowledgement or {}), **(session_payload or {})} or None
    retry: dict[str, Any] | None = None
    acknowledge_existing = False
    if isinstance(project, RepositoryPreview):
        source_key = _repository_idempotency_key(
            application_id=str(application["id"]),
            preview=project,
            acknowledge_breaking=acknowledged,
            session_choice=session_choice,
            acknowledge_dropped=dropped,
        )
        deployment, acknowledge_existing = _submit_repository_build(
            client,
            application_id=str(application["id"]),
            preview=project,
            payload={**(retry_payload or {}), **(dropped_payload or {})} or None,
            idempotency_key=source_key,
            explain=explain_refusal,
        )
        has_processes = _release_has_processes(deployment)
        running_tasks = _running_tasks_before_deploy(
            arguments, client=client, application=application, has_processes=has_processes
        )
        source = _repository_source_result(deployment, preview=project)
    else:
        has_processes = project.manifest.runtime_payload() is not None
        running_tasks = _running_tasks_before_deploy(
            arguments, client=client, application=application, has_processes=has_processes
        )
        repository = project.repository
        revision = project.revision
        # Read with the bundle when `resolve_project` built it, so it describes those files.
        git_source = None if getattr(arguments, "no_git_provenance", False) else project.git_source
        if project.bundle is not None:
            if project.content_digest is None:
                raise CloudCommandError("source_invalid", "Local source bundle digest is missing.")
            upload = client.request(
                "POST",
                "/v1/source-bundles/uploads",
                payload={
                    "content_digest": project.content_digest,
                    "size_bytes": len(project.bundle),
                },
            )
            repository, revision, upload_url = _validated_source_upload(
                upload,
                content_digest=project.content_digest,
                size_bytes=len(project.bundle),
            )
            # Said before the upload, so a bundle far larger than the project is noticed.
            print(
                f"cayu cloud: uploading the source, {describe_source_size(len(project.bundle))} "
                "compressed",
                file=sys.stderr,
            )
            client.upload_bytes(upload_url, project.bundle)
        source = {
            "content_digest": project.content_digest,
            "kind": "local_bundle" if project.bundle is not None else "repository",
            "manifest": str(project.manifest_path),
            "repository": repository,
            "revision": revision,
            **({} if project.bundle is None else {"size_bytes": len(project.bundle)}),
            # What this command read of the local checkout; None outside one.
            **({} if project.root is None else {"git": git_source}),
        }
        create_payload = {
            **(acknowledgement or {}),
            **(session_payload or {}),
            **({} if candidate is None else {"candidate": candidate}),
            **(dropped_payload or {}),
        }
        unacknowledged_payload = project.manifest.deployment_payload(
            repository=repository,
            revision=revision,
        )
        source_key = _deployment_idempotency_key(
            application_id=str(application["id"]),
            version=project.manifest.version,
            revision=revision,
            acknowledge_breaking=acknowledged,
            session_choice=session_choice,
            candidate=candidate,
            acknowledge_dropped=dropped,
        )
        try:
            deployment = _create_release(
                client,
                f"/v1/applications/{application['id']}/deployments",
                payload={**unacknowledged_payload, **create_payload},
                git_source=git_source,
                idempotency_key=source_key,
            )
        except CloudApiError as exc:
            explain_refusal(exc)
            _raise_unsupported_database(exc)
            _raise_unsupported_schedule_timezone(exc)
            if staging:
                _raise_candidate_refusal(exc)
                if exc.status_code == 422:
                    _raise_rejected_candidate(exc)
            # Once every refusal above has had its say: a value the CLI sent as given that
            # Cloud's validation refused, in Cloud's words.
            invalid = _invalid_here(exc)
            if invalid is not None:
                raise invalid from None
            if (
                exc.status_code != 409
                or (retry_payload is None and not staging)
                or exc.code in _CONFLICTS_WITHOUT_RELEASE
            ):
                raise
            # The earlier submission may have acknowledged a different set of revisions or
            # made another session choice. Its current acknowledgement and choice can also
            # have changed through publication retries, so they cannot reconstruct the
            # original submission key. Match immutable inputs.
            existing = _existing_source_deployment(
                client,
                application_id=str(application["id"]),
                payload=unacknowledged_payload,
            )
            if existing is None:
                raise
            deployment = existing
            acknowledge_existing = True
        if project.root is not None:
            # Whether the Release Cloud answered records where its source came from in git:
            # not on a Cloud that predates it, nor for a Release first created without it.
            source["git_recorded"] = isinstance(deployment.get("git_source"), dict)
    # Only a release of this submission is taken up; any other is reported as the conflict.
    _require_candidate_statement(
        deployment, requested=candidate, application_id=str(application["id"])
    )
    original = deployment
    # Cloud answers a new submission with a Release it has only just accepted, so a Release
    # past that is one it built from this source before.
    found_existing = acknowledge_existing or _deployment_status(original) != "accepted"
    if _deployment_status(deployment) in _DEPLOYMENT_FAILURES:
        deployment = _latest_source_retry(client, str(application["id"]), original)
    if candidate is not None:
        # The release found carries this statement, so this baseline.
        _require_stageable_candidate(
            client,
            release=deployment,
            baseline=candidate["evaluated_against_deployment_id"],
            application=application,
        )
    already_selected = _published_before(
        client,
        application_id=str(application["id"]),
        deployment=deployment,
        session_choice=session_choice,
    )
    if (acknowledge_existing or session_choice is not None) and not staging:
        # Publication may have failed on a retry of the original build. Acknowledge
        # that selected Release, while retaining the root for failed-build retries. A
        # replayed create can also return a Release whose choice a retry changed since.
        # A candidate is never retried this way: that would publish it.
        deployment, retry = _acknowledge_existing_release(
            client,
            application_id=str(application["id"]),
            deployment=deployment,
            acknowledged=acknowledged,
            session_choice=session_choice,
            session_payload=session_payload,
            source_key=source_key,
        )
    refused = _deployment_publication_error(deployment)
    if (
        found_existing
        and retry is None
        and not staging
        and refused is not None
        and _deployment_status(deployment) in _DEPLOYMENT_READY
    ):
        # Cloud refused this Release's publication when it was deployed before; deploying
        # its source again retries it, as the refusal says.
        deployment, retry = _retry_refused_publication(
            client,
            application_id=str(application["id"]),
            release=deployment,
            publication_error=refused,
            acknowledged=acknowledged,
            session_choice=session_choice,
            session_payload=session_payload,
            recovery_arguments=_cloud_recovery_arguments(arguments),
        )
    if _deployment_status(deployment) in _DEPLOYMENT_FAILURES:
        old_id = str(deployment["id"])
        old_status = str(deployment["status"])
        failure = _deployment_failure(
            client, path=f"/v1/applications/{application['id']}/deployments/{old_id}"
        )
        if (
            old_status in {"failed", "destroyed"}
            and getattr(arguments, "retry_failed", True)
            and failure is not None
            and failure["automatic_retryable"]
        ):
            # Retry the original, not the newest attempt: Cloud adds attempts as direct
            # children of the original and converges every member's retry on one live
            # attempt. The key names the failed attempt being replaced, so a repeated
            # deploy replays the same retry until that attempt fails too.
            retry_key = (
                "deploy-retry:" + hashlib.sha256(f"{source_key}:{old_id}".encode()).hexdigest()
            )
            try:
                deployment = client.request(
                    "POST",
                    f"/v1/applications/{application['id']}/deployments/{original['id']}/retry",
                    idempotency_key=retry_key,
                    # Cloud carries a Release's acknowledgement and session choice to its
                    # retries; this adds the ones given only now.
                    **({} if retry_payload is None else {"payload": retry_payload}),
                )
            except CloudApiError as exc:
                if staging:
                    # The baseline may have changed since it was checked above.
                    _raise_candidate_refusal(exc)
                if exc.status_code == 409:
                    _raise_terminal_deployment(
                        application_id=str(application["id"]),
                        deployment_id=old_id,
                        status=old_status,
                        recovery_arguments=_cloud_recovery_arguments(arguments),
                        failure=failure,
                        replayed=True,
                        # Servers without destroyed-failure retry reject it with exactly
                        # this reason; any other conflict is the server's to explain.
                        retry_rejection=None
                        if exc.detail == _LEGACY_RETRY_REJECTION
                        else exc.detail or str(exc),
                    )
                raise _CloudRetrySubmissionError(
                    exc, deployment_id=str(original["id"]), retry_key=retry_key
                ) from exc
            retry = {
                "previous_deployment_id": old_id,
                "deployment_id": str(deployment["id"]),
                "failure_code": failure["code"],
                "reason": failure["message"],
            }
        else:
            _raise_terminal_deployment(
                application_id=str(application["id"]),
                deployment_id=old_id,
                status=old_status,
                recovery_arguments=_cloud_recovery_arguments(arguments),
                failure=failure,
                replayed=True,
            )
    # A Release Cloud promoted before this deploy, whether replayed directly or found
    # through its retry family, is not published again by any promotion. A retry this
    # deploy submitted is published by Cloud itself.
    previously_promoted = retry is None and _deployment_status(deployment) == "promoted"
    # Unchanged source builds nothing new; say so before any wait, and which Release has it.
    unchanged_source = _unchanged_source(deployment) if found_existing and retry is None else None
    if unchanged_source is not None:
        print(f"cayu cloud: {unchanged_source['message']}", file=sys.stderr)
    # Whether the deploy waits until the Agent's service runs the release, not only until
    # it is promoted (`--no-wait-live`) or accepted (`--no-wait`).
    wait_live = not arguments.no_wait and not getattr(arguments, "no_wait_live", False)
    if not arguments.no_wait:
        followed_id = str(deployment["id"])

        def follow(*, until_built: bool = False) -> dict[str, Any]:
            return _wait_for_deployment(
                client,
                application_id=str(application["id"]),
                deployment_id=followed_id,
                include_failure_diagnostics=True,
                poll_seconds=arguments.poll_seconds,
                recovery_arguments=_cloud_recovery_arguments(arguments),
                wait_seconds=arguments.wait_seconds,
                sleep=sleep,
                monotonic=monotonic,
                until_built=until_built,
                until_promoted=not wait_live,
                candidate=staging,
            )

        def apply_choice(release: dict[str, Any]) -> dict[str, Any]:
            nonlocal previously_promoted, retry
            release, applied = _acknowledge_existing_release(
                client,
                application_id=str(application["id"]),
                deployment=release,
                acknowledged=acknowledged,
                session_choice=session_choice,
                session_payload=session_payload,
                source_key=source_key,
            )
            if applied is not None:
                if retry is not None:
                    # This deploy already retried a failed build; keep what it replaced.
                    applied["previous_deployment_id"] = retry["previous_deployment_id"]
                retry = applied
                previously_promoted = False
            return release

        if staging:
            # A candidate is followed until it is staged; a person publishes it.
            deployment = follow(until_built=True)
        elif not (
            previously_promoted
            and "current_deployment_id" in application
            and application["current_deployment_id"] != deployment.get("id")
        ):
            # A promoted Release the Agent doesn't select is built already, and following it
            # would stop at its superseded hold; it is selected below, carrying the choice.
            if _session_choice_pending(deployment, session_choice):
                # The Release was still building, or a retry returned an attempt already
                # running, so Cloud checks its publication under its earlier choice. Once it
                # is built, a retry changes a held or refused publication; otherwise the
                # promote below carries the choice.
                deployment = apply_choice(follow(until_built=True))
            deployment = follow()
            if (
                deployment.get("status") == "smoke_tested"
                and _deployment_publication_error(deployment) is not None
                and _session_choice_pending(deployment, session_choice)
            ):
                # Cloud refused it under its earlier choice after the check above.
                apply_choice(deployment)
                deployment = follow()
            if deployment.get("status") == "smoke_tested":
                # Cloud refused to publish the built Release (for example for unfinished
                # sessions) before selecting it. Promoting it would only publish it again
                # under the same choice; it waits for a retry.
                publication_error = _deployment_publication_error(deployment)
                if publication_error is not None:
                    raise _CloudServicePublicationError(
                        publication_error,
                        application_id=str(application["id"]),
                        deployment_id=str(deployment["id"]),
                        recovery_arguments=_cloud_recovery_arguments(arguments),
                        release=deployment,
                    )
    # A choice that goes with the promote may come after Cloud's finalize checked the
    # sessions under the earlier one, so the check it records is compared below.
    promoted_with_choice = False
    if not staging and deployment.get("status") == "smoke_tested":
        promoted_with_choice = _session_choice_pending(deployment, session_choice)
        application, deployment = _promote_release(
            client,
            application=application,
            deployment_id=str(deployment["id"]),
            wait=not arguments.no_wait,
            poll_seconds=arguments.poll_seconds,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            wait_seconds=arguments.wait_seconds,
            sleep=sleep,
            monotonic=monotonic,
            session_payload=session_payload if promoted_with_choice else None,
        )
    runtime_artifact = None
    runtime_artifact_id = deployment.get("runtime_artifact_id")
    if isinstance(runtime_artifact_id, str) and runtime_artifact_id:
        runtime_artifact = client.request(
            "GET",
            f"/v1/applications/{application['id']}/runtime-artifacts/{runtime_artifact_id}",
        )
    service = None
    service_publication_requested = False
    allow_sleeping = False
    selected_existing: dict[str, Any] | None = None
    # A candidate's service is published by its promotion, never by this command; its
    # release is reported as it stands.
    if not staging and has_processes and deployment.get("status") == "promoted":
        # Unchanged source replays a Release Cloud promoted earlier. The Agent may have
        # selected another Release since, and its service may have been destroyed;
        # either way no finalizer is going to publish this Release now.
        reused = previously_promoted
        # The Agent was read when this deploy resolved it; a reused Release was promoted
        # before that. Without the field the selection is unknown, and the service wait
        # below still applies. One it didn't select then is run as a deploy runs a new one.
        if (
            reused
            and "current_deployment_id" in application
            and application["current_deployment_id"] != deployment.get("id")
        ):
            choice_pending = _session_choice_pending(deployment, session_choice)
            application, deployment, retried, selected_existing = _run_built_release(
                client,
                application_id=str(application["id"]),
                deployment=deployment,
                acknowledged=acknowledged,
                session_choice=session_choice,
                session_payload=session_payload,
                recovery_arguments=_cloud_recovery_arguments(arguments),
            )
            if retried is not None:
                # Cloud publishes the retried Release itself, as after any retry.
                retry = retried
            if selected_existing is not None:
                # The selection carried the choice, as a promote does, and this command
                # selected it: its session check is compared below as a promotion's is.
                promoted_with_choice = choice_pending
                already_selected = False
            # A Release run here is being published, not reused as it serves.
            reused = retried is None and selected_existing is None
        allow_sleeping = reused and application.get("current_deployment_id") == deployment.get("id")
        service_absent = False
        if selected_existing is not None:
            # Publish the selection as `rollback` does.
            service = client.request("PUT", f"/v1/applications/{application['id']}/service")
            service_publication_requested = True
        else:
            # Promotion's finalizer owns publication. A second PUT registers and
            # restarts the same processes; observe the exact release instead.
            try:
                service = _read_or_none(client, f"/v1/applications/{application['id']}/service")
            except CloudApiError as exc:
                if not _transient_api_error(exc):
                    raise
                service = None
            else:
                service_absent = service is None
        # Only a confirmed 404 means nothing runs; an unavailable read is left to the
        # service wait, which tolerates brief outages.
        if reused and (
            service_absent
            or (
                service is not None
                and application.get("current_deployment_id") == deployment.get("id")
                and service.get("deployment_id") != deployment.get("id")
                and _publication_not_queued(
                    client, application_id=str(application["id"]), deployment=deployment
                )
            )
        ):
            # Nothing runs the selected Release, and its promotion finished long ago.
            # Publish it as `rollback` does; Cloud leaves a running service unchanged.
            service = client.request("PUT", f"/v1/applications/{application['id']}/service")
            service_publication_requested = True
        if wait_live:
            service = _wait_for_service(
                client,
                application_id=str(application["id"]),
                initial=service,
                allow_sleeping=allow_sleeping,
                expected_deployment_id=str(deployment["id"]),
                poll_seconds=arguments.poll_seconds,
                recovery_arguments=_cloud_recovery_arguments(arguments),
                wait_seconds=arguments.wait_seconds,
                sleep=sleep,
                monotonic=monotonic,
            )
    result = {
        "application": application,
        "deployment": deployment,
        "runtime_artifact": runtime_artifact,
        "service": service,
        "service_publication_requested": service_publication_requested,
        "service_publication_pending": (
            not staging
            and has_processes
            and deployment.get("status") == "promoted"
            and (service is None or service.get("deployment_id") != deployment.get("id"))
        ),
        "source": source,
    }
    if (
        allow_sleeping
        and service is not None
        and service.get("deployment_id") == deployment.get("id")
        and service.get("status") == "sleeping"
    ):
        result["message"] = "The Agent is asleep and wakes on its next request."
    if retry is not None:
        result["retry"] = retry
    if selected_existing is not None:
        result["selected_existing_release"] = selected_existing
    if unchanged_source is not None:
        result["unchanged_source"] = unchanged_source
    if paused is not None:
        result["paused"] = paused
        result["message"] = (
            "The Agent's worker and schedules are paused; its web process serves. Start them "
            f"with `{_resume_command(arguments, str(application['id']))}`."
        )
    # Without processes there's no publication for the choice to govern.
    check_preflight = promoted_with_choice and has_processes
    if check_preflight and wait_live:
        # What Cloud recorded once the service ran this Release.
        deployment = client.request(
            "GET", f"/v1/applications/{application['id']}/deployments/{deployment['id']}"
        )
        result["deployment"] = deployment
    not_applied = _report_not_applied(
        _not_applied(
            deployment,
            session_choice=session_choice,
            # A candidate found again keeps what it was staged with.
            acknowledge_breaking=acknowledged
            if staging
            else (retry or {}).get("acknowledge_breaking_not_applied", ()),
            check_preflight=check_preflight,
        ),
        application_id=str(application["id"]),
        deployment_id=str(deployment["id"]),
        recovery_arguments=_cloud_recovery_arguments(arguments),
        already_selected=already_selected,
    )
    if not_applied is not None:
        result["not_applied"] = not_applied
    if deploy_check is not None:
        result["deploy_check"] = deploy_check
    if running_tasks is not None:
        result["running_tasks"] = running_tasks
    if not arguments.no_wait:
        # Followed past its admission, the Release has the tool guards' decision, if any.
        tool_guard = _release_tool_guard(
            client, application_id=str(application["id"]), release=deployment
        )
        if tool_guard is not None:
            result["tool_guard"] = tool_guard
    safe_result = recorder.redact(result)
    response: dict[str, Any] = {
        "evidence_id": None,
        "operation": "deploy",
        "result": safe_result,
    }
    warnings = _deploy_handoff_warnings(
        client,
        application_id=str(application["id"]),
        deployment=deployment,
        service=service,
        running_tasks=running_tasks,
        reread=not check_preflight,
        waited=wait_live,
        # A rerun that found the release already selected replaced no worker.
        replaced=selected_before != deployment.get("id"),
    )
    warnings.extend(_tool_guard_warnings(result))
    if wait_live and service is not None and service.get("deployment_id") == deployment.get("id"):
        from cayu.cli._cloud_gateway_agent_models import unapproved_model_warnings

        warnings.extend(
            unapproved_model_warnings(
                client,
                application_id=str(application["id"]),
                service=service,
                suggestion=_suggestion_prefix(arguments),
            )
        )
    if warnings:
        response["warnings"] = warnings
    try:
        evidence_path = recorder.record(
            "deploy",
            result=safe_result,
            correlation_id=correlation_id,
        )
    except OSError:
        response["evidence"] = {
            "category": "local_state_unavailable",
            "message": "Deployment succeeded, but local evidence could not be recorded.",
            "status": "unavailable",
        }
    else:
        response["evidence_id"] = evidence_path.name
    return response


_PAUSE_BEFORE_DEPLOY_UNSUPPORTED = (
    "This Cayu Cloud can't pause an Agent that isn't deployed, so `--paused` couldn't keep "
    "the release's worker from starting. Nothing was deployed. Deploy without --paused once "
    "the Agent's service runs, after `cayu cloud service pause`, or use a Cayu Cloud that "
    "supports it."
)


def _pause_before_deploy(client: CloudApiClient, *, application_id: str) -> dict[str, Any]:
    """Pause the Agent's worker and schedules for `deploy --paused`, before any upload.

    Cloud keeps a pause through every later publication, and records one for an Agent with
    no service (never deployed, or torn down) so its next publication starts paused: the
    worker is created at zero replicas, never scaled down after starting. A Cloud that
    can't pause an Agent without a service refuses that with HTTP 409, and one without
    pausing at all doesn't serve the route; either is refused here, before anything is
    deployed, rather than deploying a worker that runs.
    """

    try:
        answer = _unsupported_when_missing(
            lambda: client.request("POST", f"/v1/applications/{application_id}/service/pause"),
            "deploy_paused_unsupported",
            _PAUSE_BEFORE_DEPLOY_UNSUPPORTED,
        )
    except CloudApiError as exc:
        if exc.status_code == 409 and exc.detail == _NOT_DEPLOYED:
            raise CloudCommandError(
                "deploy_paused_unsupported", _PAUSE_BEFORE_DEPLOY_UNSUPPORTED
            ) from None
        raise
    if not isinstance(answer, dict) or answer.get("paused") is not True:
        raise CloudCommandError("deploy_paused_unsupported", _PAUSE_BEFORE_DEPLOY_UNSUPPORTED)
    return {
        key: answer[key]
        for key in ("status", "paused", "paused_at", "deployment_id")
        if key in answer
    }


def _deploy_handoff_warnings(
    client: CloudApiClient,
    *,
    application_id: str,
    deployment: dict[str, Any],
    service: dict[str, Any] | None,
    running_tasks: dict[str, Any] | None,
    reread: bool,
    waited: bool,
    replaced: bool,
) -> list[str]:
    """What the deploy did to the tasks the previous worker held, once the service runs it.

    The tasks read before the upload, then (when this deploy published the release over
    another and some tasks were running) Cloud's record of what its deploy check did with
    them: tasks it interrupted, a Cloud whose check predates tasks, and the drain of the
    replaced worker. Every read here is best effort: the deploy has already succeeded.
    """

    from cayu.cli._cloud_deploy_tasks import running_tasks_warning
    from cayu.cli._cloud_worker_handoff import (
        drain_warnings,
        interrupted_tasks_warning,
        task_check_unsupported_notice,
        worker_run_warnings,
    )

    warnings: list[str] = []
    if running_tasks is not None:
        warning = running_tasks_warning(
            running_tasks,
            application_id=application_id,
            candidate=running_tasks.get("candidate") is True,
        )
        if warning is not None:
            warnings.append(warning)
    serves = (
        waited
        and isinstance(service, dict)
        and service.get("deployment_id") == deployment.get("id")
    )
    if not (serves and replaced):
        # A run left on an earlier Release is what goes on now, whichever command replaced it.
        return [*warnings, *(worker_run_warnings(service) if serves and service else [])]
    release = deployment
    if reread and isinstance(running_tasks, dict) and running_tasks.get("tasks"):
        # What Cloud recorded about the held tasks once it published this release.
        try:
            release = client.request(
                "GET", f"/v1/applications/{application_id}/deployments/{deployment['id']}"
            )
        except (CloudApiError, CloudAuthError):
            release = deployment
    for notice in (
        interrupted_tasks_warning(release),
        task_check_unsupported_notice(release, running_tasks),
    ):
        if notice is not None:
            warnings.append(notice)
    warnings.extend(drain_warnings(service, replaced_by=str(deployment.get("id"))))
    warnings.extend(worker_run_warnings(service))
    return warnings


def _release_tool_guard(
    client: CloudApiClient, *, application_id: str, release: dict[str, Any]
) -> dict[str, Any] | None:
    """The Organization's tool guards' decision at the Release's admission, as its read by id
    answers it (`tool_guard`): the one ``release`` carries, else read once, best effort, since
    Cloud's other Release answers carry null. None when no guard was on, or Cloud predates tool
    guards, whose answers have no such field and so are never read again for it."""

    if "tool_guard" not in release:
        return None
    decision = release.get("tool_guard")
    if isinstance(decision, dict):
        return decision
    try:
        read = client.request(
            "GET", f"/v1/applications/{application_id}/deployments/{release['id']}"
        )
    except (CloudApiError, CloudAuthError):
        # The deploy has already succeeded; only the warning is lost.
        return None
    decision = read.get("tool_guard") if isinstance(read, dict) else None
    return decision if isinstance(decision, dict) else None


def _tool_guard_warnings(release: dict[str, Any]) -> list[str]:
    """Cloud's warning for each tool guard it couldn't check the Release for, so admitted it
    unchecked (`tool_guard.warnings`); none for a Cloud without the field."""

    decision = release.get("tool_guard")
    warnings = decision.get("warnings") if isinstance(decision, dict) else None
    if not isinstance(warnings, list):
        return []
    return [item for item in warnings if isinstance(item, str) and item]


def _release_handoff_warnings(
    client: CloudApiClient, *, application_id: str, release: dict[str, Any]
) -> list[str]:
    """For `deployment status`: the tasks this Release interrupted, and the drain of the
    worker it replaced while that drain lasts (read from the service, best effort)."""

    from cayu.cli._cloud_worker_handoff import drain_warnings, interrupted_tasks_warning

    warning = interrupted_tasks_warning(release)
    warnings = [] if warning is None else [warning]
    if release.get("status") != "promoted":
        return warnings
    try:
        service = client.request("GET", f"/v1/applications/{application_id}/service")
    except (CloudApiError, CloudAuthError):
        # The Release's own status stands without the service's.
        return warnings
    if isinstance(service, dict):
        warnings.extend(drain_warnings(service, replaced_by=str(release.get("id"))))
    return warnings


def _running_tasks_before_deploy(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application: dict[str, Any],
    has_processes: bool,
) -> dict[str, Any] | None:
    """Read and report the tasks a published release would interrupt, before it is uploaded
    or, for one Cloud builds from a repository, followed.

    None for a release without processes, or an Agent with no selected release yet (nothing
    of it runs). A candidate (`--no-promote`) is listed for its later promotion.
    """

    if not has_processes or (
        "current_deployment_id" in application and not application["current_deployment_id"]
    ):
        return None
    candidate = _requested_candidate(arguments) is not None
    application_id = str(application["id"])
    from cayu.cli._cloud_deploy_tasks import (
        read_running_tasks,
        running_tasks_warning,
        unavailable_notice,
    )

    report = read_running_tasks(
        client, application_id, timeout_seconds=getattr(arguments, "timeout_seconds", 30.0)
    )
    for notice in (
        running_tasks_warning(report, application_id=application_id, candidate=candidate),
        unavailable_notice(report),
    ):
        if notice is not None:
            print(f"cayu cloud: {terminal_safe(notice)}", file=sys.stderr)
    return {**report, "candidate": True} if candidate else report


def _existing_source_deployment(
    client: CloudApiClient,
    *,
    application_id: str,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """Find the original Release only when every immutable submission input matches."""

    # Cloud's canonical manifest omits an absent runtime, and includes a web process's
    # unset idle timeout as null. Other optional defaults are already omitted by the
    # project serializer, just as Cloud omits them to preserve existing digests.
    manifest = dict(payload["manifest"])
    runtime = manifest.get("runtime")
    if runtime is None:
        manifest.pop("runtime", None)
    elif runtime.get("web") is not None:
        manifest["runtime"] = {
            **runtime,
            "web": {"idle_timeout_seconds": None, **runtime["web"]},
        }
    digest = hashlib.sha256(
        json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    return _deployment_matching(
        client,
        application_id=application_id,
        matches=lambda item: (
            item.get("version") == payload["version"]
            and item.get("manifest_digest") == digest
            and item.get("policy_version") == payload["policy_version"]
        ),
    )


def _deployment_matching(
    client: CloudApiClient,
    *,
    application_id: str,
    matches: Callable[[dict[str, Any]], bool],
) -> dict[str, Any] | None:
    """The Agent's first Release, newest first, that ``matches``; None when none does."""

    cursor = None
    seen = set()
    for _page in range(100):
        query = {"limit": "100"}
        if cursor is not None:
            query["cursor"] = cursor
        page = client.request("GET", f"/v1/applications/{application_id}/deployments", query=query)
        items = page.get("items")
        if not isinstance(items, list):
            raise CloudApiError(
                "api_response_invalid", "Cayu Cloud returned an invalid deployment list."
            )
        for item in items:
            if isinstance(item, dict) and matches(item):
                return item
        cursor = page.get("next_cursor")
        if cursor is None:
            return None
        if not isinstance(cursor, str) or cursor in seen:
            break
        seen.add(cursor)
    raise CloudApiError(
        "api_response_invalid", "Cayu Cloud deployment history pagination did not converge."
    )


def _acknowledge_existing_release(
    client: CloudApiClient,
    *,
    application_id: str,
    deployment: dict[str, Any],
    acknowledged: Sequence[int],
    source_key: str,
    session_choice: dict[str, Any] | None = None,
    session_payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Add the acknowledgement and session choice to an earlier submission of the same source.

    Cloud adds them when the Release's publication failed and awaits a retry, and then
    publishes the same Release again. A publication waiting for sessions takes only the
    session choice; Cloud ignores an acknowledgement there, so it isn't sent and the
    result says it wasn't applied. A failed build is retried by the caller with them; a
    Release still in progress is followed as it is.
    """

    existing = deployment.get("acknowledge_breaking")
    needs_acknowledgement = bool(acknowledged) and not (
        isinstance(existing, list) and set(acknowledged) <= set(existing)
    )
    needs_choice = _session_choice_pending(deployment, session_choice)
    if not needs_acknowledgement and not needs_choice:
        return deployment, None
    if _deployment_status(deployment) in _DEPLOYMENT_FAILURES:
        return deployment, None
    deployment_id = str(deployment["id"])
    path = f"/v1/applications/{application_id}/deployments/{deployment_id}"
    current = client.request("GET", path)
    publication_error = _deployment_publication_error(current)
    waiting = None if not needs_choice else _waiting_session_preflight(current)
    if publication_error is None and waiting is None:
        # The fresh read carries the session check Cloud recorded so far.
        return (current if needs_choice else deployment), None
    retried = client.request(
        "POST",
        f"{path}/retry",
        idempotency_key="deploy-acknowledge:"
        + hashlib.sha256(f"{source_key}:{deployment_id}".encode()).hexdigest(),
        payload={
            **(
                (_acknowledgement_payload(acknowledged) or {})
                if publication_error is not None
                else {}
            ),
            **(session_payload or {}),
        },
    )
    retry: dict[str, Any] = {
        "deployment_id": str(retried["id"]),
        "previous_deployment_id": deployment_id,
    }
    if acknowledged:
        if publication_error is None and needs_acknowledgement:
            retry["acknowledge_breaking_not_applied"] = list(acknowledged)
        else:
            retry["acknowledge_breaking"] = list(acknowledged)
    if session_choice is not None:
        retry["session_policy"] = session_choice
    if publication_error is not None:
        retry["failure_code"] = publication_error["code"]
        retry["reason"] = publication_error["message"]
    elif waiting is not None:
        retry["reason"] = waiting["message"]
    return retried, retry


def _unchanged_source(deployment: dict[str, Any]) -> dict[str, Any]:
    """What `deploy` reports when Cloud answered with a Release it built from this source.

    Cloud keeps one immutable Release per source and answers a deploy of that source again
    with it, whatever its status, instead of building another.
    """

    deployment_id = _cloud_deployment_id(str(deployment.get("id")))
    status = _deployment_status(deployment)
    named = "an earlier Release" if deployment_id is None else f"Release {deployment_id}"
    if status == "promoted":
        message = (
            f"This source is unchanged: Cayu Cloud already built it as {named}, so it reused "
            "that Release instead of building a new one. To build a new Release, change the "
            "source or `version` in cayu-cloud.toml."
        )
    else:
        message = (
            f"This source is already {named}, which Cayu Cloud reports as `{status}`, so "
            "this deploy follows that Release instead of building a new one."
        )
    return {"deployment_id": deployment_id, "message": message, "status": status}


def _published_before(
    client: CloudApiClient,
    *,
    application_id: str,
    deployment: dict[str, Any],
    session_choice: dict[str, Any] | None,
) -> bool:
    """Whether a Release this command found was already past its session check.

    Then whatever choice it keeps isn't this command's doing. A `promoted` Release may
    still be mid-check, so it counts only when its recorded check already passed or the
    Agent's service runs it; an unreadable service counts as not running it. Only read
    the service when the command's session choice differs from the Release's.
    """

    if _deployment_status(deployment) != "promoted" or session_choice is None:
        return False
    if _passed_session_check(deployment):
        return True
    if not _session_choice_pending(deployment, session_choice):
        return False
    try:
        service = _read_or_none(client, f"/v1/applications/{application_id}/service")
    except CloudApiError as exc:
        if not _transient_api_error(exc):
            raise
        return False
    return service is not None and service.get("deployment_id") == deployment.get("id")


def _passed_session_check(deployment: dict[str, Any]) -> bool:
    preflight = deployment.get("session_preflight")
    return isinstance(preflight, dict) and preflight.get("state") in _PASSED_SESSION_CHECKS


def _session_choice_pending(deployment: dict[str, Any], choice: dict[str, Any] | None) -> bool:
    """Whether the command line made a session choice the Release doesn't have."""

    if choice is None:
        return False
    if _stored_session_choice(deployment) != choice:
        return True
    # Only explicit positive evidence proves default wait overrode source consent.
    return _default_session_choice(choice) and not _explicit_session_choice(deployment)


def _not_applied(
    deployment: dict[str, Any],
    *,
    session_choice: dict[str, Any] | None,
    acknowledge_breaking: Sequence[int] = (),
    check_preflight: bool = False,
) -> dict[str, Any] | None:
    """What the command line asked for that the Release doesn't carry, if anything.

    Cloud takes a session choice only for a new Release or attempt, a publication that
    waits or was refused, or a promotion, and an acknowledgement only for a refused or
    paused publication or a new attempt. A command that comes later, or finds an attempt
    already running, leaves the Release as it was.

    A choice sent with a promote is stored even when Cloud's own finalize already passed
    the session check under the earlier one, so `check_preflight` also compares the
    Release's recorded check with the choice. Without a recorded check the choice is
    reported as unconfirmed. An existing passed check is always compared, including
    replays whose stored choice already matches: the receipt can predate that choice.
    """

    carried = deployment.get("acknowledge_breaking")
    missing = sorted(set(acknowledge_breaking) - set(carried if isinstance(carried, list) else ()))
    release = _cloud_deployment_id(str(deployment.get("id")))
    subject = "the Release" if release is None else f"Release {release}"
    result: dict[str, Any] = {}
    parts = []
    if session_choice is not None:
        stored = _stored_session_choice(deployment)
        outcome, checked = "applied", None
        if stored != session_choice:
            outcome = "not_applied"
        elif _passed_session_check(deployment):
            # The receipt proves publication's effect even when choice provenance is
            # unreadable. It does not manufacture explicit provenance for later mutations.
            outcome, checked = _checked_session_choice(deployment, session_choice)
        elif _session_choice_pending(deployment, session_choice):
            policy = deployment.get("session_policy")
            # A known default proves the explicit override was not stored. Missing or
            # unknown provenance proves neither application nor non-application.
            outcome = (
                "not_applied"
                if isinstance(policy, dict) and policy.get("source") == "default"
                else "unconfirmed"
            )
        elif check_preflight:
            outcome, checked = _checked_session_choice(deployment, session_choice)
        if outcome != "applied":
            kept = checked or stored
            result.update(
                {
                    "confirmed": outcome == "not_applied",
                    "more_permissive": _more_permissive_publication(
                        deployment, stored, session_choice
                    ),
                    "release_session_policy": stored,
                    "session_policy": session_choice,
                }
            )
            earlier = f"`{kept['mode']}` " if kept.get("mode") in _SESSION_POLICIES else ""
            if outcome == "unconfirmed":
                parts.append(
                    f"Cayu Cloud has recorded no session check for {subject} under this "
                    "command's session choice, so it isn't confirmed that publication used it."
                )
            else:
                if checked is not None:
                    result["checked_session_policy"] = checked
                parts.append(
                    f"Cayu Cloud did not apply this command's session choice to {subject}, "
                    + (
                        f"which passed its session check under the earlier {earlier}choice."
                        if checked is not None
                        else f"which keeps its earlier {earlier}choice."
                    )
                )
    if missing:
        result["acknowledge_breaking"] = missing
        parts.append(
            f"Cayu Cloud did not apply --acknowledge-breaking "
            f"{', '.join(str(revision) for revision in missing)} to {subject}; if it refuses "
            "the breaking migration later, its error gives the retry command."
        )
    if not parts:
        return None
    result["message"] = " ".join(parts)
    return result


def _checked_session_choice(
    deployment: dict[str, Any], requested: dict[str, Any]
) -> tuple[str, dict[str, Any] | None]:
    """Whether the Release's recorded session check agrees with the requested choice.

    Returns `applied`, `unconfirmed`, or `not_applied` with the choice the check
    effectively passed under. A check that found nothing blocking (or couldn't read
    sessions, which publishes under any choice) agrees with every choice. One that
    published by acknowledging sessions agrees only with a choice acknowledging them too;
    its per-session `acknowledged` flags say which, unless the list was truncated.
    """

    preflight = deployment.get("session_preflight")
    if not isinstance(preflight, dict):
        return "unconfirmed", None
    state = preflight.get("state")
    if state in {"clear", "unsupported", "not_running", "superseded"}:
        return "applied", None
    if state == "consented" and requested["mode"] != "proceed":
        return "not_applied", {"mode": "wait", "source": "default"}
    if state in {"waiting", "blocked"}:
        # Cloud rechecks a waiting or refused publication under the stored choice.
        return ("applied" if preflight.get("policy") == requested["mode"] else "unconfirmed"), None
    if state not in {"acknowledged", "consented"}:
        return "unconfirmed", None
    if _ACKNOWLEDGE_ALL_SESSIONS in requested["acknowledge_sessions"]:
        return "applied", None
    if preflight.get("read") != "complete":
        if state == "consented":
            return "unconfirmed", None
        # Unread sessions pass only under '*'.
        acknowledged = [_ACKNOWLEDGE_ALL_SESSIONS]
    else:
        sessions = preflight.get("sessions")
        if not isinstance(sessions, list) or preflight.get("truncated") is not False:
            return "unconfirmed", None
        if state == "consented" and any(
            not isinstance(item, dict)
            or not _valid_session_id(item.get("id"))
            or (
                not isinstance(item.get("replacement_consent"), dict)
                and not _safe_unconsented_session(item)
            )
            for item in sessions
        ):
            return "unconfirmed", None
        acknowledged = sorted(
            {
                item["id"]
                for item in sessions
                if isinstance(item, dict)
                and (
                    (
                        state == "acknowledged"
                        and item.get("blocking") is True
                        and item.get("acknowledged") is True
                    )
                    or (state == "consented" and isinstance(item.get("replacement_consent"), dict))
                )
                and _valid_session_id(item.get("id"))
            }
        )
    if state == "consented" and not acknowledged:
        return "unconfirmed", None
    checked = {"acknowledge_sessions": acknowledged, "mode": "proceed"}
    if _more_permissive_session_choice(checked, requested):
        return "not_applied", checked
    return "applied", None


def _safe_unconsented_session(item: dict[str, Any]) -> bool:
    """Positive Cloud evidence that an unconsented row adds no replacement risk."""

    outcome = item.get("outcome")
    return (
        "replacement_consent" in item
        and item["replacement_consent"] is None
        and item.get("blocking") is False
        and item.get("acknowledged") is False
        and isinstance(outcome, str)
        and outcome in {"at_boundary", "earlier_release"}
    )


def _more_permissive_publication(
    deployment: dict[str, Any], kept: dict[str, Any], requested: dict[str, Any]
) -> bool:
    """Whether the Release can publish over sessions the requested choice would protect.

    A recorded session check decides: one that found nothing blocking, or refused, can't
    strand a session, and one that acknowledged sessions can only if the requested
    choice doesn't acknowledge them (or its list was truncated, or its state is
    unknown). Without a check yet, or while one holds publication, Cloud decides later
    under the kept choice.
    """

    preflight = deployment.get("session_preflight")
    state = preflight.get("state") if isinstance(preflight, dict) else None
    if state is None or state == "waiting":
        if (
            _default_session_choice(kept)
            and not _explicit_session_choice(deployment)
            and _ACKNOWLEDGE_ALL_SESSIONS not in requested["acknowledge_sessions"]
        ):
            return True
        return _more_permissive_session_choice(kept, requested)
    if state == "blocked":
        return False
    return _checked_session_choice(deployment, requested)[0] != "applied"


def _more_permissive_session_choice(kept: dict[str, Any], requested: dict[str, Any]) -> bool:
    """Whether `kept` publishes over sessions that `requested` would not.

    `block` and `wait` never publish over a blocking session; they differ only in when
    they refuse. `proceed` does, and between two `proceed` choices one acknowledging a
    session the other doesn't (or '*') is more permissive.
    """

    if _ACKNOWLEDGE_ALL_SESSIONS in requested["acknowledge_sessions"]:
        return False
    order = {"block": 0, "wait": 0, "proceed": 1}
    mode = kept.get("mode")
    if mode not in order:
        return True
    if order[mode] != order[requested["mode"]]:
        return order[mode] > order[requested["mode"]]
    if mode != "proceed":
        return False
    sessions = kept.get("acknowledge_sessions")
    if not isinstance(sessions, list):
        return True
    return not set(sessions) <= set(requested["acknowledge_sessions"])


def _deployment_idempotency_key(
    *,
    application_id: str,
    version: str,
    revision: str,
    acknowledge_breaking: Sequence[int] = (),
    session_choice: dict[str, Any] | None = None,
    candidate: dict[str, Any] | None = None,
    acknowledge_dropped: Sequence[str] = (),
) -> str:
    # Presence is authority: explicit default wait overrides source consent, whereas
    # omission allows Cloud to consult it. Every supplied choice belongs in the key.
    identity = json.dumps(
        [application_id, version, revision]
        + ([sorted(set(acknowledge_breaking))] if acknowledge_breaking else [])
        + ([{"session_policy": session_choice}] if session_choice is not None else [])
        + ([{"candidate": candidate}] if candidate is not None else [])
        + (
            [{"acknowledge_dropped_changes": sorted(set(acknowledge_dropped))}]
            if acknowledge_dropped
            else []
        ),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return "deploy:" + hashlib.sha256(identity).hexdigest()


def _validated_source_upload(
    payload: dict[str, Any],
    *,
    content_digest: str,
    size_bytes: int,
) -> tuple[str, str, str]:
    repository = payload.get("repository")
    revision = payload.get("revision")
    upload_url = payload.get("upload_url")
    if (
        payload.get("content_digest") != content_digest
        or payload.get("size_bytes") != size_bytes
        or not isinstance(repository, str)
        or repository
        != ("cayu-cloud://source-bundles/sha256/" + content_digest.removeprefix("sha256:"))
        or not isinstance(revision, str)
        or revision != content_digest.removeprefix("sha256:")[:40]
        or not isinstance(upload_url, str)
        or not upload_url
    ):
        raise CloudApiError(
            "api_response_invalid",
            "Cayu Cloud returned an invalid local source upload.",
        )
    return repository, revision, upload_url


def _resolve_application(
    client: CloudApiClient,
    *,
    reference: str,
    name: str,
) -> dict[str, Any]:
    reference = _application_slug(reference)
    applications = client.request("GET", "/v1/applications").get("items", [])
    if not isinstance(applications, list):
        raise CloudApiError("api_response_invalid", "Application list is invalid.")
    matches = [
        application
        for application in applications
        if isinstance(application, dict) and application.get("id") == reference
    ]
    if len(matches) > 1:
        raise CloudApiError("application_ambiguous", "Application reference is ambiguous.")
    if matches:
        return matches[0]
    return client.request(
        "PUT",
        f"/v1/applications/{reference}",
        payload={"name": name},
    )


def _add_environment_scope(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scope",
        choices=("agent", "eval"),
        default="agent",
        help=(
            "agent (default): the variables the Agent's service runs with; a change restarts "
            "it. eval: values only the Agent's isolated eval runs get, never its service; a "
            "change restarts nothing."
        ),
    )


def _environment(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
) -> dict[str, Any]:
    if getattr(arguments, "scope", "agent") == "eval":
        return _evaluation_environment(arguments, client=client)
    if arguments.environment_command == "list":
        application_id = _application_id(client, arguments.application)
        return {
            "operation": "env.list",
            "result": client.request("GET", f"/v1/applications/{application_id}/environment"),
        }
    if arguments.environment_command == "unset":
        names = _distinct_environment_names([_environment_name(name) for name in arguments.names])
        application_id = _application_id(client, arguments.application)
        base = f"/v1/applications/{application_id}/environment"
        if len(names) == 1:
            result = client.request("DELETE", f"{base}/{names[0]}")
        else:
            result = _change_environment(client, base, {"unset": names})
        return {"operation": "env.unset", "result": result}
    # Every value, secret files included, is read before Cloud is asked to change anything.
    variables = _environment_assignments(
        [str(assignment) for assignment in arguments.assignments],
        secret=bool(arguments.secret),
        value_files=list(arguments.value_file or ()),
    )
    application_id = _application_id(client, arguments.application)
    base = f"/v1/applications/{application_id}/environment"
    if len(variables) == 1:
        ((name, payload),) = variables.items()
        result = client.request("PUT", f"{base}/{name}", payload=payload)
    else:
        result = _change_environment(client, base, {"set": variables})
    return {"operation": "env.set", "result": result}


def _evaluation_environment(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
) -> dict[str, Any]:
    """`env ... --scope eval`: the Agent's eval-only variables, which Cloud keeps apart from its
    own. Each is set or unset on its own, in the order given, and no service restarts."""

    command = arguments.environment_command
    if command == "list":
        application_id = _application_id(client, arguments.application)
        return {
            "operation": "env.list",
            "result": client.request(
                "GET", f"/v1/applications/{application_id}/evaluation-environment"
            ),
        }
    if command == "unset":
        names = _distinct_environment_names([_environment_name(name) for name in arguments.names])
        application_id = _application_id(client, arguments.application)
        base = f"/v1/applications/{application_id}/evaluation-environment"
        removed = [client.request("DELETE", f"{base}/{name}") for name in names]
        return {
            "operation": "env.unset",
            "result": {
                "scope": "eval",
                "unset": names,
                "removed": [r.get("removed") for r in removed],
            },
        }
    variables = _environment_assignments(
        [str(assignment) for assignment in arguments.assignments],
        secret=bool(arguments.secret),
        value_files=list(arguments.value_file or ()),
    )
    application_id = _application_id(client, arguments.application)
    base = f"/v1/applications/{application_id}/evaluation-environment"
    configuration: list[Any] = []
    for name, payload in variables.items():
        try:
            answer = client.request("PUT", f"{base}/{name}", payload=payload)
        except CloudApiError as exc:
            if not configuration:
                raise
            # Each variable is its own request: say which ones before it were stored.
            stored = ", ".join(str(item.get("name")) for item in configuration if item)
            raise CloudCommandError(
                exc.category,
                f"{exc} {name} and the variables after it were not set; {stored} "
                "already were (`env unset --scope eval NAME` removes one).",
            ) from exc
        configuration.append(answer.get("configuration"))
    return {"operation": "env.set", "result": {"scope": "eval", "configuration": configuration}}


def _environment_assignments(
    assignments: list[str], *, secret: bool, value_files: list[Path]
) -> dict[str, dict[str, object]]:
    """Each variable's name and Cloud payload: NAME=value is plain, a bare NAME a secret.

    Secret NAMEs take the --value-file at the same position, so no secret is ever in argv.
    """

    secret_names = [assignment for assignment in assignments if "=" not in assignment]
    if secret and not secret_names:
        raise CloudCommandError(
            "secret_value_source_required",
            "Secret values must use NAME --secret --value-file PATH; never put them in argv.",
        )
    if value_files and not secret:
        raise CloudCommandError(
            "environment_assignment_invalid",
            "Plain values must use NAME=value; --value-file is reserved for secrets.",
        )
    if secret_names and not secret:
        raise CloudCommandError(
            "environment_assignment_invalid",
            "Plain values must use NAME=value; a secret uses NAME --secret --value-file PATH.",
        )
    if len(value_files) != len(secret_names):
        raise CloudCommandError(
            "secret_value_source_required",
            "Give each secret NAME its own --value-file PATH, in the same order as the NAMEs; "
            "never put secret values in argv.",
        )
    if sum(1 for path in value_files if str(path) == "-") > 1:
        raise CloudCommandError(
            "secret_value_source_invalid",
            "Only one secret can be read from standard input (--value-file -).",
        )
    names = [_environment_name(assignment.partition("=")[0]) for assignment in assignments]
    _distinct_environment_names(names)
    # Files are read in order, and only once every name has passed.
    files = iter(value_files)
    return {
        name: (
            {"secret": False, "value": assignment.partition("=")[2]}
            if "=" in assignment
            else {"secret": True, "value": _read_secret_value(next(files))}
        )
        for name, assignment in zip(names, assignments, strict=True)
    }


def _distinct_environment_names(names: list[str]) -> list[str]:
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise CloudCommandError(
            "environment_name_repeated",
            f"Name each variable once; named more than once: {', '.join(repeated)}.",
        )
    return names


def _change_environment(
    client: CloudApiClient, base: str, change: dict[str, object]
) -> dict[str, Any]:
    """Send several variables as one change: Cloud applies all or none, with one restart.

    A Cloud without the batch route changes nothing, so the command stops there rather than
    falling back to one request per variable, which would restart the Agent for each and
    could leave only some of them applied.
    """

    return _unsupported_when_missing(
        lambda: client.request("PATCH", base, payload=change),
        "environment_change_unsupported",
        "This Cayu Cloud can't change several environment variables in one call yet; "
        "nothing changed. Change them one per call (each restarts the Agent) until Cloud "
        "is upgraded.",
    )


def _environment_name(value: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value) is None:
        raise CloudCommandError(
            "environment_name_invalid",
            "Environment variable names must use letters, numbers, and underscores.",
        )
    return value


def _read_secret_value(path: Path) -> str:
    try:
        value = sys.stdin.read() if str(path) == "-" else path.expanduser().read_text()
    except OSError as exc:
        raise CloudCommandError(
            "secret_value_unavailable",
            "Could not read the secret value file.",
        ) from exc
    if value.endswith("\r\n"):
        value = value[:-2]
    elif value.endswith("\n"):
        value = value[:-1]
    if not value:
        raise CloudCommandError("secret_value_empty", "Secret values cannot be empty.")
    # The longest environment string Linux starts a process with; Cloud also counts the name.
    if len(value) > 131_072:
        raise CloudCommandError("secret_value_too_large", "Secret values are limited to 128 KiB.")
    return value


def _validated_deployment_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    result = dict(result)
    failure = result.get("failure")
    if isinstance(failure, dict) and "schema_version" in failure:
        result["failure"] = parse_build_failure(failure)
        if result["failure"] is None:
            result["diagnostic_status"] = "unavailable_or_unsupported"
    if "diagnostics" in result:
        candidates = result["diagnostics"]
        if not isinstance(candidates, list) or len(candidates) > 100:
            candidates = []
            result["diagnostic_status"] = "unavailable_or_unsupported"
        diagnostics = [parse_build_failure(candidate) for candidate in candidates]
        if any(diagnostic is None for diagnostic in diagnostics):
            result["diagnostic_status"] = "unavailable_or_unsupported"
        result["diagnostics"] = [item for item in diagnostics if item is not None]
        offset = result.get("next_diagnostic_offset")
        if offset is not None and (type(offset) is not int or offset < 0):
            result["next_diagnostic_offset"] = None
    return result


def _diagnostic_offset(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("diagnostic offset must be nonnegative")
    return number


def _diagnostic_limit(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 100:
        raise argparse.ArgumentTypeError("diagnostic limit must be between 1 and 100")
    return number


def _add_control_acknowledgement(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--acknowledge-unverified",
        action="store_true",
        help=(
            "Accept the risk that this Release could bypass mandatory review. "
            "Inspect the target change first. Requires a signed-in person."
        ),
    )


def _control_consent(
    client: CloudApiClient, path: str, arguments: argparse.Namespace
) -> dict[str, Any]:
    """Only acknowledge the saved comparison of the Release being selected."""
    target = client.request("GET", path)
    candidate = target.get("candidate")
    fingerprint = candidate.get("unverified_controls") if isinstance(candidate, dict) else None
    if fingerprint is None:
        return {}
    retry = getattr(arguments, "deployment_command", None) == "retry"
    # A build retry stages another attempt. A matching selection already
    # has a decision and can be published again.
    if retry and (
        target.get("status") not in _DEPLOYMENT_READY
        or target.get("selection_acknowledged") is True
    ):
        return {}
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise CloudCommandError(
            "invalid_control_evidence",
            "Cloud returned an invalid review fingerprint. Reload the Release before proceeding.",
        )
    print(
        "Warning: this Release could change or bypass mandatory review. "
        "The registration comparison could not establish who must review its actions.",
        file=sys.stderr,
    )
    if retry and target.get("selection_acknowledged") is False:
        raise CloudCommandError(
            "unverified_release_consent_required",
            "The selected Release has no matching decision. Sign in as a person and inspect "
            "it. If you accept the risk, select it again with rollback --acknowledge-unverified "
            "before retrying publication.",
        )
    if not getattr(arguments, "acknowledge_unverified", False):
        raise CloudCommandError(
            "unverified_release_consent_required",
            "Sign in as a person and inspect the target change. If you accept the risk, "
            "repeat this command with --acknowledge-unverified.",
        )
    return {"acknowledge_unverified": True, "control_approval": fingerprint}


def _deployment(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    if arguments.deployment_command == "list":
        return {
            "operation": "deployment.list",
            "result": list_releases(
                client, _application_id(client, arguments.application), limit=arguments.limit
            ),
        }
    if arguments.deployment_command == "wait":
        _validate_wait(arguments.poll_seconds, arguments.wait_seconds)
    if arguments.application is not None:
        application_id = _application_id(client, arguments.application)
    elif _cloud_deployment_id(arguments.deployment_id) is not None:
        application_id = release_application_id(client, arguments.deployment_id)
    else:
        raise CloudCommandError(
            "invalid_input",
            f"{arguments.deployment_id} is not a release id (dep_...); pass --application.",
        )
    if arguments.deployment_command == "source":
        return {
            "operation": "deployment.source",
            "result": download_release_source(
                client,
                application_id=application_id,
                deployment_id=arguments.deployment_id,
                output=arguments.output,
                archive=arguments.archive,
            ),
        }
    if arguments.deployment_command == "sbom":
        return {
            "operation": "deployment.sbom",
            "result": download_release_sbom(
                client,
                application_id=application_id,
                deployment_id=arguments.deployment_id,
                output=arguments.output,
            ),
        }
    base = f"/v1/applications/{application_id}/deployments/{arguments.deployment_id}"
    if arguments.deployment_command == "status":
        result = client.request("GET", base)
        _deployment_status(result)
        warnings = [
            *_tool_guard_warnings(result),
            *_release_handoff_warnings(client, application_id=application_id, release=result),
        ]
        if warnings:
            return {"operation": "deployment.status", "result": result, "warnings": warnings}
    elif arguments.deployment_command == "discard":
        release = client.request("GET", base)
        if not isinstance(release.get("candidate"), dict):
            raise CloudCommandError(
                "not_a_candidate",
                f"Release {arguments.deployment_id} is not a candidate release; only a "
                "candidate (`deploy --no-promote`) can be discarded.",
            )
        # Cancelling a candidate retires its runtime, so it can never be published.
        result = client.request("POST", base + "/cancel")
    elif arguments.deployment_command in {"logs", "timeline"}:
        query: dict[str, str] = {}
        if arguments.deployment_command == "logs":
            for name in ("diagnostic_offset", "diagnostic_limit"):
                value = getattr(arguments, name, None)
                if value is not None:
                    query[name] = str(value)
        result = client.request(
            "GET", f"{base}/{arguments.deployment_command}", query=query or None
        )
        result = _validated_deployment_diagnostics(result)

    elif arguments.deployment_command == "retry":
        acknowledged = _acknowledged_revisions(arguments)
        payload = {
            **(_acknowledgement_payload(acknowledged) or {}),
            **(_session_choice_payload(arguments) or {}),
            **_control_consent(client, base, arguments),
        } or None
        try:
            result = client.request(
                "POST",
                base + "/retry",
                idempotency_key=arguments.idempotency_key or _correlation_id("deployment-retry"),
                **({} if payload is None else {"payload": payload}),
            )
        except CloudApiError as exc:
            if exc.status_code != 409 or exc.detail is None:
                raise
            raise CloudApiError(
                exc.category,
                f"Cayu Cloud API returned HTTP 409: {exc.detail}",
                status_code=409,
                detail=exc.detail,
            ) from exc
        # A retry of a publication waiting for sessions takes only the session choice, and
        # one that finds an attempt already running takes neither.
        not_applied = _report_not_applied(
            _not_applied(
                result,
                session_choice=_session_choice(arguments),
                acknowledge_breaking=acknowledged,
            ),
            application_id=application_id,
            deployment_id=arguments.deployment_id,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            # A promoted Release was selected before this retry; one still in progress
            # publishes under the choice it keeps.
            already_selected=_deployment_status(result) == "promoted",
        )
        follow = _retry_follow(
            result,
            application_id=application_id,
            recovery_arguments=_cloud_recovery_arguments(arguments),
        )
        return {
            **({} if not_applied is None else {"not_applied": not_applied}),
            **follow,
            "operation": "deployment.retry",
            "result": result,
        }
    elif arguments.deployment_command == "wait":
        result = _wait_for_deployment(
            client,
            application_id=application_id,
            deployment_id=arguments.deployment_id,
            include_failure_diagnostics=True,
            poll_seconds=arguments.poll_seconds,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            wait_seconds=arguments.wait_seconds,
            sleep=sleep,
            monotonic=monotonic,
        )
        # A ready Release whose service publication failed (for example a refused
        # breaking storage migration) waits for a retry, not for more time.
        publication_error = _deployment_publication_error(result)
        if publication_error is not None:
            raise _CloudServicePublicationError(
                publication_error,
                application_id=application_id,
                deployment_id=arguments.deployment_id,
                recovery_arguments=_cloud_recovery_arguments(arguments),
                release=result,
            )
        if arguments.live:
            # A release without processes has no service, so it is live once it is ready,
            # as `deploy` treats it.
            service = (
                None
                if _release_runs_no_service(result)
                else _wait_until_serving(
                    client,
                    application_id=application_id,
                    deployment_id=arguments.deployment_id,
                    release=result,
                    poll_seconds=arguments.poll_seconds,
                    recovery_arguments=_cloud_recovery_arguments(arguments),
                    wait_seconds=arguments.wait_seconds,
                    sleep=sleep,
                    monotonic=monotonic,
                )
            )
            return {
                "operation": "deployment.wait",
                # The Release as Cloud records it once its service runs it, selected.
                "result": client.request("GET", base),
                "service": service,
            }
    else:
        consent = _control_consent(client, base, arguments)
        application = client.request("GET", f"/v1/applications/{application_id}")
        result = client.request(
            "POST",
            base + "/promote",
            payload={
                "expected_application_revision": application["revision"],
                **consent,
                # Cloud checks the serving release's sessions before it publishes this one.
                **(_session_choice_payload(arguments) or {}),
            },
        )
    return {
        "operation": f"deployment.{arguments.deployment_command}",
        "result": result,
    }


def _retry_follow(
    release: dict[str, Any], *, application_id: str, recovery_arguments: Sequence[str]
) -> dict[str, Any]:
    """Say that a retry Cloud accepted returns before it finishes, and how to follow it.

    Cloud finishes the retry on its own. A built Release keeps its status (`promoted` says
    it passed its release gate) while Cloud checks the serving release's sessions, prepares
    and selects it, and a failed Release's retry is a new attempt with its own id. So the
    command follows the Release Cloud answered with until the Agent's service runs it. A
    staged Release still being built is published only once someone promotes it, as
    `_wait_until_serving` refuses it, so that one is followed until it is built.
    """

    app = _cloud_application_id(application_id)
    deployment = _cloud_deployment_id(str(release.get("id")))
    if app is None or deployment is None:
        return {}
    status = _deployment_status(release)
    command = ["cayu", "cloud", *recovery_arguments, "deployment"]
    suffix = [deployment, "--application", app]
    staged = release.get("stage_only") is True or isinstance(release.get("candidate"), dict)
    if staged and status not in _DEPLOYMENT_READY:
        commands = {
            "promote": shlex.join([*command, "promote", *suffix]),
            "wait": shlex.join([*command, "wait", *suffix]),
        }
        message = (
            f"Cayu Cloud queued the retry and builds Release {deployment} on its own; it is "
            "staged, so Cloud publishes it only once someone promotes it. Wait for the build "
            f"with `{commands['wait']}`, then promote it with `{commands['promote']}`."
        )
    else:
        commands = {"wait": shlex.join([*command, "wait", *suffix, "--live"])}
        message = (
            f"Cayu Cloud queued the retry and finishes Release {deployment} on its own; its "
            f"`{status}` status doesn't mean the Agent's service runs it yet. Follow it until "
            f"it serves with `{commands['wait']}`."
        )
    print(f"cayu cloud: {message}", file=sys.stderr)
    return {"commands": commands, "message": message}


def _publication_not_queued(
    client: CloudApiClient, *, application_id: str, deployment: dict[str, Any]
) -> bool:
    """Whether a selected Release the service doesn't run has no publication under way.

    A deploy that selected it may have stopped before Cloud queued its publication. Cloud
    also selects a Release before its own publication finishes, and holds one for the
    serving release's unfinished sessions; a second `PUT /service` there would restart
    the processes and publish outside that hold. So only a Release read afresh that has
    passed its session check and isn't held counts.
    """

    release = client.request(
        "GET", f"/v1/applications/{application_id}/deployments/{deployment['id']}"
    )
    return (
        _deployment_publication_error(release) is None
        and _waiting_session_preflight(release) is None
        and _passed_session_check(release)
    )


def _select_release(
    client: CloudApiClient,
    *,
    application_id: str,
    deployment_id: str,
    revision: object,
    session_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    """Select a promoted Release again at the Agent's ``revision``; Cloud's answer, the Agent.

    Cloud refuses it with HTTP 409 when the Agent changed since it was read, or when it no
    longer keeps the Release's runtime. The caller publishes the selection (`PUT /service`).
    """

    return client.request(
        "POST",
        f"/v1/applications/{application_id}/deployments/{deployment_id}/rollback",
        payload={
            "expected_application_revision": revision,
            # Cloud checks the serving release's sessions before it publishes this one.
            **(session_payload or {}),
        },
    )


def _run_built_release(
    client: CloudApiClient,
    *,
    application_id: str,
    deployment: dict[str, Any],
    acknowledged: Sequence[int],
    session_choice: dict[str, Any] | None,
    session_payload: dict[str, Any] | None,
    recovery_arguments: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Run a promoted Release, built before from the deployed source, that isn't selected.

    The Agent and the Release are read afresh, since a selection made since the deploy
    began is the one this changes. Returns the Agent, the Release to follow, the retry
    submitted (a publication Cloud refused before and can retry) and the selection made
    (one it didn't), as `rollback` makes it; neither when the Agent selects it already.
    """

    application = client.request("GET", f"/v1/applications/{application_id}")
    deployment_id = str(deployment["id"])
    previous = application.get("current_deployment_id")
    if previous == deployment_id:
        return application, deployment, None, None
    path = f"/v1/applications/{application_id}/deployments/{deployment_id}"
    release = client.request("GET", path)
    publication_error = _deployment_publication_error(release)
    if publication_error is not None:
        retried, retry = _retry_refused_publication(
            client,
            application_id=application_id,
            release=release,
            publication_error=publication_error,
            acknowledged=acknowledged,
            session_choice=session_choice,
            session_payload=session_payload,
            recovery_arguments=recovery_arguments,
        )
        return application, retried, retry, None
    try:
        application = _select_release(
            client,
            application_id=application_id,
            deployment_id=deployment_id,
            revision=application["revision"],
            session_payload=session_payload,
        )
    except CloudApiError as exc:
        if exc.status_code != 409:
            raise
        raise _CloudReleaseNotSelectedError(
            application_id=application_id,
            deployment_id=deployment_id,
            current_deployment_id=previous,
            recovery_arguments=recovery_arguments,
            reason=exc.detail or str(exc),
        ) from exc
    print(
        f"cayu cloud: This source is already Release {deployment_id}; Cayu Cloud selected it "
        "again and is publishing it.",
        file=sys.stderr,
    )
    selection = {"deployment_id": deployment_id, "previous_deployment_id": previous}
    # The Release as Cloud records it now, with the session choice the selection carried.
    return application, client.request("GET", path), None, selection


def _retry_refused_publication(
    client: CloudApiClient,
    *,
    application_id: str,
    release: dict[str, Any],
    publication_error: dict[str, Any],
    acknowledged: Sequence[int],
    session_choice: dict[str, Any] | None,
    session_payload: dict[str, Any] | None,
    recovery_arguments: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retry a publication Cloud refused, built before from the deployed source.

    As `deployment retry` does: Cloud publishes it again and selects it once its checks
    pass. Stops with Cloud's refusal when no retry can pass, or when one needs an
    acknowledgement this command didn't give; the refusal names the flags that give it.
    Returns the Release to follow and the retry, as `deploy` reports it.
    """

    deployment_id = str(release["id"])
    if (
        publication_error.get("retryable") is False
        or not set(_required_breaking(publication_error)) <= set(acknowledged)
        or (publication_error.get("acknowledge_sessions") and session_choice is None)
    ):
        raise _CloudServicePublicationError(
            publication_error,
            application_id=application_id,
            deployment_id=deployment_id,
            recovery_arguments=recovery_arguments,
            release=release,
        )
    payload = {**(_acknowledgement_payload(acknowledged) or {}), **(session_payload or {})}
    retried = client.request(
        "POST",
        f"/v1/applications/{application_id}/deployments/{deployment_id}/retry",
        # Each deploy is a new retry; Cloud refuses one the Release isn't awaiting.
        idempotency_key=_correlation_id("deploy-retry"),
        # Omitted when empty, as `deployment retry` omits it.
        **({"payload": payload} if payload else {}),
    )
    print(
        f"cayu cloud: This source is already Release {deployment_id}, whose publication "
        "Cayu Cloud refused before; it is publishing it again and selects it once its "
        "checks pass.",
        file=sys.stderr,
    )
    return retried, {
        "deployment_id": str(retried["id"]),
        "failure_code": publication_error["code"],
        "previous_deployment_id": deployment_id,
        "reason": publication_error["message"],
    }


def _rollback(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    application_id = _application_id(client, arguments.application)
    application = client.request("GET", f"/v1/applications/{application_id}")
    path = f"/v1/applications/{application_id}/deployments/{arguments.deployment_id}"
    selected = _select_release(
        client,
        application_id=application_id,
        deployment_id=arguments.deployment_id,
        revision=application["revision"],
        session_payload={
            **(_session_choice_payload(arguments) or {}),
            **_control_consent(client, path, arguments),
        },
    )
    service = client.request(
        "PUT",
        f"/v1/applications/{application_id}/service",
    )
    if getattr(arguments, "wait", False):
        # Cloud publishes the selected release asynchronously and may refuse it, for
        # example when the database was migrated past what its Cayu supports.
        service = _wait_for_service(
            client,
            application_id=application_id,
            initial=None,
            expected_deployment_id=arguments.deployment_id,
            poll_seconds=arguments.poll_seconds,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            wait_seconds=arguments.wait_seconds,
            sleep=sleep,
            monotonic=monotonic,
        )
    return {
        "operation": "rollback",
        "result": {"application": selected, "service": service},
    }


def _runtimes(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
) -> dict[str, Any]:
    application_id = _application_id(client, arguments.application)
    action = arguments.runtime_command
    collection = f"/v1/applications/{quote(application_id, safe='')}/runtime-artifacts"
    if action == "list":
        result = client.request("GET", collection)
    else:
        artifact = arguments.artifact_id
        if not artifact.strip():
            # An empty variable in a script must never send an empty id.
            raise CloudCommandError("invalid_input", "The runtime artifact id must not be empty.")
        path = f"{collection}/{quote(artifact, safe='')}"
        if action == "status":
            result = client.request("GET", path)
        elif action == "hold":
            if not arguments.reason.strip():
                raise CloudCommandError("invalid_input", "--reason must not be empty.")
            result = client.request("POST", f"{path}/hold", payload={"reason": arguments.reason})
        else:
            result = client.request("POST", f"{path}/{action}")
    return {
        "operation": f"runtimes.{action}",
        "result": result,
    }


def _service(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    action = arguments.service_command
    if action == "destroy":
        _validate_wait(arguments.poll_seconds, arguments.wait_seconds)
    application_id = _application_id(client, arguments.application)
    path = f"/v1/applications/{application_id}/service"

    def change(
        method: str, target: str, payload: dict[str, object] | None = None
    ) -> dict[str, Any]:
        return send_when_not_switching(
            lambda: client.request(method, target, payload=payload),
            wait=arguments.wait,
            application_id=application_id,
            poll_seconds=arguments.poll_seconds,
            wait_seconds=arguments.wait_seconds,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            sleep=sleep,
            monotonic=monotonic,
        )

    if action == "status":
        try:
            result = client.request("GET", path)
        except CloudApiError as exc:
            _raise_paused_without_service(exc, arguments, application_id)
            raise
        _service_status(result)
        from cayu.cli._cloud_email_status import email_warnings, with_email_message
        from cayu.cli._cloud_gateway_agent_models import unapproved_model_warnings
        from cayu.cli._cloud_worker_handoff import (
            drain_warnings,
            worker_exits_report,
            worker_run_warnings,
        )

        result = {
            **with_last_request_at(with_email_message(result)),
            "worker_exits": worker_exits_report(
                lambda: client.request("GET", f"/v1/applications/{application_id}/worker-exits")
            ),
        }

        warnings = [
            *drain_warnings(result),
            *worker_run_warnings(result),
            *email_warnings(result),
            *(
                warning
                for warning in (
                    _quarantine_warning(result, arguments, application_id),
                    fenced_tasks_warning(
                        result,
                        application_id,
                        organization=arguments._cloud_organization,
                        context=arguments.context,
                    ),
                )
                if warning is not None
            ),
            *unapproved_model_warnings(
                client,
                application_id=application_id,
                service=result,
                suggestion=_suggestion_prefix(arguments),
            ),
        ]
        if warnings:
            return {"operation": "service.status", "result": result, "warnings": warnings}
    elif action in {"restart", "sleep", "wake"}:
        result = change("POST", f"{path}/{action}")
        if action == "restart":
            from cayu.cli._cloud_worker_handoff import worker_run_warnings

            if warnings := worker_run_warnings(result, restarted=True):
                return {"operation": "service.restart", "result": result, "warnings": warnings}
    elif action == "redeploy":
        return _redeploy(arguments, client=client, application_id=application_id)
    elif action in {"pause", "resume"}:
        reason = getattr(arguments, "reason", None)
        try:
            result = _unsupported_when_missing(
                # Without a reason the pause sends no body, as Clouds before reasons expect.
                lambda: change(
                    "POST", f"{path}/{action}", None if reason is None else {"reason": reason}
                ),
                "service_pause_unsupported",
                "This Cayu Cloud can't pause Agents yet.",
            )
        except CloudApiError as exc:
            if reason is not None:
                _raise_refused_pause_reason(exc)
            raise
        if reason is not None and "paused_by" not in result:
            print(
                "cayu cloud: this Cayu Cloud paused the Agent but didn't record who paused it "
                "or the --reason; a newer Cayu Cloud does.",
                file=sys.stderr,
            )
    elif action == "quarantine":
        return _quarantine(arguments, client=client, application_id=application_id)
    elif action == "logs":
        return service_logs(
            arguments,
            client=client,
            application_id=application_id,
            sleep=sleep,
            monotonic=monotonic,
        )
    elif action == "check":
        return service_check(
            arguments,
            client=client,
            application_id=application_id,
            sleep=sleep,
            monotonic=monotonic,
        )
    elif action == "credentials":
        result = _operator_credentials(client, application_id=application_id)
    elif action == "database":
        return service_database(arguments, client=client, application_id=application_id)
    elif action == "health":
        return service_health(arguments, client=client, application_id=application_id)
    else:
        result = _until_service_deleted(
            client,
            change("DELETE", path),
            application_id=application_id,
            poll_seconds=arguments.poll_seconds,
            wait_seconds=arguments.wait_seconds,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            sleep=sleep,
            monotonic=monotonic,
        )
    return {"operation": f"service.{action}", "result": result}


def _until_service_deleted(
    client: CloudApiClient,
    result: dict[str, Any],
    *,
    application_id: str,
    poll_seconds: float,
    wait_seconds: float,
    recovery_arguments: Sequence[str],
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> dict[str, Any]:
    """Cloud's answer to a service delete, read again while the service is `deleting`."""

    path = f"/v1/applications/{application_id}/service"
    result_status = None if not result else _service_status(result)
    if result_status == "deleting":
        _validate_wait(poll_seconds, wait_seconds)
        deadline = monotonic() + wait_seconds
        while result_status == "deleting":
            if monotonic() >= deadline:
                raise _CloudServiceStillRunningError(
                    application_id=application_id,
                    deleting=True,
                    recovery_arguments=recovery_arguments,
                    status=result_status,
                )
            sleep(poll_seconds)
            result = client.request("GET", path)
            result_status = _service_status(result)
    return result


def _database(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    http: httpx.Client | None = None,
) -> dict[str, Any]:
    """`cayu cloud database`, with `service destroy` and a publication of the selected Release
    to stop and start the Agent around `restore --stop`."""

    application_id = _application_id(client, arguments.application)
    recovery_arguments = _cloud_recovery_arguments(arguments)
    service = f"/v1/applications/{application_id}/service"

    def stop() -> dict[str, Any]:
        deleted = send_when_not_switching(
            lambda: client.request("DELETE", service),
            wait=True,
            application_id=application_id,
            poll_seconds=arguments.poll_seconds,
            wait_seconds=arguments.wait_seconds,
            recovery_arguments=recovery_arguments,
            sleep=sleep,
            monotonic=monotonic,
        )
        return _until_service_deleted(
            client,
            deleted,
            application_id=application_id,
            poll_seconds=arguments.poll_seconds,
            wait_seconds=arguments.wait_seconds,
            recovery_arguments=recovery_arguments,
            sleep=sleep,
            monotonic=monotonic,
        )

    def start() -> dict[str, Any]:
        selected = client.request("GET", f"/v1/applications/{application_id}").get(
            "current_deployment_id"
        )
        client.request("PUT", service)
        return _wait_for_service(
            client,
            application_id=application_id,
            initial=None,
            expected_deployment_id=selected if isinstance(selected, str) else None,
            poll_seconds=arguments.poll_seconds,
            recovery_arguments=recovery_arguments,
            wait_seconds=arguments.wait_seconds,
            sleep=sleep,
            monotonic=monotonic,
        )

    return database_command(
        arguments,
        client=client,
        application_id=application_id,
        stop_service=stop,
        start_service=start,
        validate_wait=_validate_wait,
        transient=_transient_api_error,
        recovery_arguments=recovery_arguments,
        sleep=sleep,
        monotonic=monotonic,
        http=http,
    )


def _resume_command(arguments: argparse.Namespace, application_id: str) -> str:
    """`service resume` for the Agent, naming the context and Organization this command used,
    so a copied one acts where this one did."""

    return shlex.join(
        [
            "cayu",
            "cloud",
            *_cloud_recovery_arguments(arguments),
            "service",
            "resume",
            "--application",
            application_id,
        ]
    )


def _lift_command(arguments: argparse.Namespace, application_id: str) -> str:
    """`service quarantine lift` for the Agent, naming the context and Organization this command
    used, so a copied one acts where this one did. Never its API key file: only a person signed
    in lifts a quarantine, and an explicit key would take precedence over their login."""

    recovery = list(_cloud_recovery_arguments(arguments))
    if "--api-key-file" in recovery:
        index = recovery.index("--api-key-file")
        del recovery[index : index + 2]
    return shlex.join(
        [
            "cayu",
            "cloud",
            *recovery,
            "service",
            "quarantine",
            "lift",
            "--application",
            application_id,
        ]
    )


def _quarantine_warning(
    service: dict[str, Any], arguments: argparse.Namespace, application_id: str
) -> str | None:
    """What `service status` says of a quarantine in force: Cloud's own message, which names who
    set it, why and who can lift it, and the lift for this context; None without one."""

    quarantine = service.get("quarantine")
    if not isinstance(quarantine, dict):
        return None
    message = quarantine.get("message")
    said = message if isinstance(message, str) and message else "The Agent is quarantined."
    return f"{said} Lift it with `{_lift_command(arguments, application_id)}`."


def _quarantine(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    """Quarantine the Agent (`--reason` required), or lift its quarantine (`lift`).

    A quarantine Cloud recorded but couldn't finish applying, because a deploy held the Agent's
    service, answers `complete: false`: every gate refuses the Agent already, and the same
    command again finishes stopping its processes, which the warning says."""

    path = f"/v1/applications/{application_id}/service/quarantine"
    lift = arguments.step == "lift"
    if lift and arguments.reason is not None:
        raise CloudCommandError(
            "invalid_input", "--reason is for a quarantine; `quarantine lift` takes none."
        )
    if not lift and (arguments.reason is None or not arguments.reason.strip()):
        raise CloudCommandError(
            "invalid_input",
            "--reason is required: Cayu Cloud records why the Agent is quarantined, and every "
            "refusal while it holds repeats it.",
        )
    try:
        result = _unsupported_when_missing(
            lambda: client.request(
                "POST",
                f"{path}/lift" if lift else path,
                payload=None if lift else {"reason": arguments.reason},
            ),
            "service_quarantine_unsupported",
            "This Cayu Cloud can't quarantine Agents yet.",
        )
    except CloudApiError as exc:
        if not lift:
            _raise_refused_pause_reason(exc)
        raise
    operation = "service.quarantine.lift" if lift else "service.quarantine"
    if lift:
        return {"operation": operation, "result": result}
    result = {**result, "lift_command": _lift_command(arguments, application_id)}
    if result.get("complete") is False:
        again = shlex.join(
            [
                "cayu",
                "cloud",
                *_cloud_recovery_arguments(arguments),
                "service",
                "quarantine",
                "--application",
                application_id,
                "--reason",
                arguments.reason,
            ]
        )
        return {
            "operation": operation,
            "result": result,
            "warnings": [
                "The quarantine is recorded and Cayu Cloud refuses the Agent's connections, "
                "Gateway key, reach and sandboxes, but its service was busy with another change, "
                f"so its processes may still run. Run `{again}` again to finish stopping them."
            ],
        }
    return {"operation": operation, "result": result}


def _raise_refused_pause_reason(exc: CloudApiError) -> None:
    """Show Cloud's own words when its validation refused the pause's ``--reason`` (blank, or
    longer than Cloud keeps); otherwise return, leaving ``exc`` to the caller."""

    if exc.status_code != 422 or not exc.validation_messages:
        return
    raise _reworded(
        exc, f"Cayu Cloud refused the --reason: {'; '.join(exc.validation_messages)}"
    ) from None


def _raise_paused_without_service(
    exc: CloudApiError, arguments: argparse.Namespace, application_id: str
) -> None:
    """Say so when the service status read found no service but a pause recorded for the
    Agent's next deploy (`service pause` of an Agent that isn't deployed, or `deploy
    --paused`); otherwise return, leaving ``exc`` to the caller."""

    body = exc.body or {}
    if exc.code == "service_not_deployed" and isinstance(body.get("quarantine"), dict):
        raise CloudCommandError(
            "service_not_deployed",
            "The Agent's service is not deployed. "
            + str(_quarantine_warning(body, arguments, application_id)),
        ) from None
    if exc.code != "service_not_deployed" or body.get("paused") is not True:
        return
    since = body.get("paused_at")
    by = paused_by_text(body)
    shown = isinstance(since, str) and _TIMESTAMP.fullmatch(since) is not None
    raise CloudCommandError(
        "service_not_deployed",
        "The Agent's service is not deployed. Its worker and schedules are paused"
        + (f" (since {since})" if shown else "")
        + ": the next deploy starts its web process and keeps them paused until "
        f"`{_resume_command(arguments, application_id)}`."
        + ("" if by is None else f" Paused {by}."),
    ) from None


def _redeploy(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    """Queue a new publication of the Agent's selected Release (`PUT /service?force=true`).

    Cloud answers at once with the service as `deploying`; its deployment worker publishes
    the Release later, with the bindings Cloud gives Agents now, as a deploy does. Cloud
    reports nothing that marks one publication done, so this returns Cloud's answer and
    names `service status` to follow it, as the portal's Redeploy service does.
    """

    path = f"/v1/applications/{application_id}/service"
    try:
        queued = client.request("PUT", path, query={"force": "true"})
    except CloudApiError as exc:
        if exc.status_code != 404 or exc.code is not None:
            raise
        # Cloud answers 404 both for an Agent without a selected Release and for one that
        # is gone; the Agent's own read tells them apart.
        if _read_or_none(client, f"/v1/applications/{application_id}") is None:
            raise CloudCommandError(
                "application_not_found", "Cayu Cloud no longer has this Agent."
            ) from None
        raise CloudCommandError(
            "no_selected_release",
            "The Agent has no selected Release to publish; deploy one with `cayu cloud deploy`.",
        ) from None
    deployment_id = queued.get("deployment_id")
    release_id = _cloud_deployment_id(deployment_id) if isinstance(deployment_id, str) else None
    status_command = shlex.join(
        [
            "cayu",
            "cloud",
            *_cloud_recovery_arguments(arguments),
            "service",
            "status",
            "--application",
            application_id,
        ]
    )
    release_name = "the selected Release" if release_id is None else f"Release {release_id}"
    message = (
        f"Cayu Cloud queued a new publication of {release_name} to the Agent's service; its "
        f"deployment worker publishes it shortly. Run `{status_command}` to see the service "
        "running."
    )
    print(f"cayu cloud: {message}", file=sys.stderr)
    result: dict[str, Any] = {
        "commands": {"status": status_command},
        "message": message,
        "operation": "service.redeploy",
        "result": queued,
        "status": "queued",
    }
    release = None
    if release_id is not None:
        # Cloud already took the request; the warning below is only a courtesy, so no refusal
        # of this read changes the outcome.
        with contextlib.suppress(CloudApiError):
            release = _read_or_none(
                client, f"/v1/applications/{application_id}/deployments/{release_id}"
            )
    if release is not None and _release_runs_no_service(release):
        result["warnings"] = [
            "The selected Release runs no web process, worker or schedule, so nothing will "
            "run; its publication only retires any service left running."
        ]
    return result


def _unsupported_when_missing(
    request: Callable[[], dict[str, Any]], category: str, message: str
) -> dict[str, Any]:
    """Answer ``request``, naming a route the selected Cloud doesn't serve yet.

    The Agent was just resolved, so a 404 without one of Cloud's codes, or a 405, means the
    route itself is missing.
    """

    try:
        return request()
    except CloudApiError as exc:
        if exc.status_code == 405 or (exc.status_code == 404 and exc.code is None):
            raise CloudCommandError(category, message) from None
        raise


def _schedule(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    application_id = _application_id(client, arguments.application)
    if arguments.schedule_command == "list":
        return {"operation": "schedule.list", "result": _schedules(client, application_id)}
    if arguments.schedule_command == "runs":
        return schedule_runs_command(client, application_id, arguments.name)
    name = quote(arguments.name, safe="")
    payload = None if arguments.input is None else {"input": arguments.input}
    result = _unsupported_when_missing(
        lambda: send_when_not_switching(
            lambda: client.request(
                "POST", f"/v1/applications/{application_id}/schedules/{name}/run", payload=payload
            ),
            wait=arguments.wait,
            application_id=application_id,
            poll_seconds=arguments.poll_seconds,
            wait_seconds=arguments.wait_seconds,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            sleep=sleep,
            monotonic=monotonic,
        ),
        "schedule_run_unsupported",
        "This Cayu Cloud can't run a schedule on demand yet.",
    )
    wait_for = getattr(arguments, "wait_for", None)
    if wait_for is not None:
        result = {
            **result,
            "run_state": wait_for_schedule_run(
                client,
                application_id=application_id,
                schedule=arguments.name,
                run=str(result["run"]),
                until=wait_for,
                poll_seconds=arguments.poll_seconds,
                wait_seconds=arguments.wait_seconds,
                sleep=sleep,
                monotonic=monotonic,
            ),
        }
    return {"operation": "schedule.run", "result": result}


def _schedules(client: CloudApiClient, application_id: str) -> dict[str, Any]:
    """The selected release's schedules, as its manifest declares them."""

    path = f"/v1/applications/{quote(application_id, safe='')}"
    selected = client.request("GET", path).get("current_deployment_id")
    if not isinstance(selected, str) or not selected:
        return {"application": application_id, "release": None, "items": []}
    release = client.request("GET", f"{path}/deployments/{quote(selected, safe='')}")
    manifest = release.get("manifest")
    runtime = manifest.get("runtime") if isinstance(manifest, dict) else None
    declared = runtime.get("schedules") if isinstance(runtime, dict) else None
    items = [
        {
            "name": item.get("name"),
            "expression": item.get("expression"),
            # A Cloud that predates schedule time zones runs every schedule in UTC.
            "timezone": item.get("timezone") or DEFAULT_SCHEDULE_TIMEZONE,
            "command": item.get("command"),
            **({} if item.get("input") is None else {"input": item["input"]}),
        }
        for item in (declared if isinstance(declared, list) else [])
        if isinstance(item, dict)
    ]
    return {"application": application_id, "release": selected, "items": items}


def _schedule_input(value: str) -> object:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"must be JSON: {exc.msg}") from None
    try:
        schedule_input_json(parsed)
    except CloudApiError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return parsed


def cloud_client(*, context: Path | None = None, timeout_seconds: float = 30.0) -> CloudApiClient:
    """A Cayu Cloud API client signed in as `cayu cloud` is, for other CLI commands.

    ``context`` stands for `cayu cloud --context`; without it the client uses
    ``CAYU_CLOUD_API_KEY``, ``CAYU_CLOUD_CONTEXT``, the selected context or the saved login.
    It acts in the Organization the running command's ``--organization`` names, else
    ``CAYU_CLOUD_ORGANIZATION``, as `cayu cloud` does.
    """

    arguments = argparse.Namespace(
        api_key_file=None,
        context=context,
        intended_organization=named_organization(),
        timeout_seconds=timeout_seconds,
    )
    organization = _chosen_organization(arguments)
    selected = _selected_context_path(context)
    selected_context = _read_context(selected) if selected is not None else {}
    client = _cloud_client(
        arguments, context=selected_context, context_path=selected, organization=organization
    )
    if organization is not None:
        # An Organization API key acts only in its own, whatever the variable names.
        require_intended_organization(organization, _acting_organization(client))
    return client


def resolve_application_id(client: CloudApiClient, reference: str) -> str:
    """The id of the Agent that ``reference`` (its slug or name) names exactly once."""

    return _application_id(client, reference)


def operator_credentials(client: CloudApiClient, *, application_id: str) -> dict[str, Any]:
    """The Agent's Developer dashboard login (`cayu cloud service credentials`)."""

    return _operator_credentials(client, application_id=application_id)


def _operator_credentials(client: CloudApiClient, *, application_id: str) -> dict[str, Any]:
    """The Agent's per-Agent `/cayu/` login; printed to stdout only, never recorded."""

    try:
        response = client.request("GET", f"/v1/applications/{application_id}/operator-credentials")
    except CloudApiError as exc:
        # The Agent was just resolved, so a 404 here means a Cloud without this endpoint.
        if exc.status_code == 404:
            raise CloudCommandError(
                "operator_credentials_unsupported",
                "This Cayu Cloud does not support per-Agent Developer dashboard credentials yet.",
            ) from None
        raise
    username = response.get("username")
    password = response.get("password")
    environment = response.get("env")
    if (
        not isinstance(username, str)
        or not username
        or not isinstance(password, str)
        or not password
        or not isinstance(environment, dict)
        or not isinstance(environment.get("username"), str)
        or not isinstance(environment.get("password"), str)
    ):
        raise CloudApiError(
            "api_response_invalid", "Developer dashboard credentials response is invalid."
        )
    return {
        "env": {"password": environment["password"], "username": environment["username"]},
        "password": password,
        "username": username,
    }


def _applications(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    action = arguments.application_command
    if action == "list":
        listed = client.request(
            "GET",
            "/v1/applications",
            # The server lists active Agents by default; send only a different filter.
            query=None if arguments.lifecycle == "active" else {"lifecycle": arguments.lifecycle},
        )
        items = listed.get("items")
        if isinstance(items, list):
            listed = {
                **listed,
                "items": [
                    with_last_request_at(item) if isinstance(item, dict) else item for item in items
                ],
            }
        return {"operation": "applications.list", "result": listed}
    if action == "show":
        return {
            "operation": "applications.show",
            "result": show_application(
                client, _application_id(client, _shown_application(arguments))
            ),
        }
    if action in DATA_TRANSFER_COMMANDS:
        return data_transfer_command(
            arguments,
            client=client,
            validate_wait=_validate_wait,
            transient=_transient_api_error,
            recovery_arguments=_cloud_recovery_arguments(arguments),
            sleep=sleep,
            monotonic=monotonic,
        )
    application_id = arguments.application
    path = f"/v1/applications/{application_id}"
    if action == "archive-status":
        return {
            "operation": "applications.archive-status",
            "result": {
                "application": client.request("GET", path),
                "archive": _read_or_none(client, f"{path}/archive"),
            },
        }
    if not arguments.no_wait:
        _validate_wait(arguments.poll_seconds, arguments.wait_seconds)
    revision = arguments.expected_revision
    if revision is None:
        revision = _confirm_archive(client.request("GET", path), application_id)
    # One decision, one key: retrying the same revision replays the same archive.
    idempotency_key = arguments.idempotency_key or f"archive:{application_id}:{revision}"
    operation = client.request(
        "POST",
        f"{path}/archive",
        payload={"expected_application_revision": revision},
        idempotency_key=idempotency_key,
    )
    if not arguments.no_wait:
        deadline = monotonic() + arguments.wait_seconds
        transient_failures = 0
        while _archive_status(operation) != "completed":
            if monotonic() >= deadline:
                raise _CloudArchiveStillRunningError(
                    application_id=application_id,
                    operation=operation,
                    recovery_arguments=_cloud_recovery_arguments(arguments),
                )
            sleep(arguments.poll_seconds)
            try:
                operation = client.request("GET", f"{path}/archive")
                transient_failures = 0
            except CloudApiError as exc:
                # Archive keeps running in Cayu Cloud: a brief API outage is not a failure.
                if (
                    not _transient_api_error(exc)
                    or transient_failures >= _SERVICE_POLL_TRANSIENT_LIMIT
                ):
                    raise
                transient_failures += 1
    return {"operation": "applications.archive", "result": operation}


def _confirm_archive(application: dict[str, Any], application_id: str) -> int:
    """Show what archiving the Agent does and have the person type its slug, on standard
    error; the revision read here is the one the decision is made on. Without a terminal
    to answer, it refuses rather than guess."""

    revision = application.get("revision")
    lifecycle = application.get("lifecycle")
    if lifecycle != "active":
        raise CloudCommandError(
            "invalid_input",
            f"The Agent is {lifecycle}, not active; read its archive with "
            f"`cayu cloud applications archive-status {application_id}`.",
        )
    if not isinstance(revision, int) or isinstance(revision, bool):
        raise CloudCommandError("invalid_response", "Cayu Cloud returned no Agent revision.")
    if not sys.stdin.isatty():
        raise CloudCommandError(
            "confirmation_required",
            "Archiving needs a decision: run it at a terminal, or pass --expected-revision "
            f"{revision} (from `cayu cloud applications archive-status {application_id}`). "
            "Nothing was archived.",
        )
    print(
        f"Archive Agent {application_id} (revision {revision})?\n"
        "Its service, schedules and ingress stop for good, and it can't be deployed again. "
        "Cayu Cloud keeps its Releases, configuration, database, /data files and logs; "
        "there is no undo. To keep a copy of its data elsewhere, run "
        f"`cayu cloud applications export {application_id}` first.",
        file=sys.stderr,
    )
    print(f"Type {application_id} to archive it: ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip() != application_id:
        raise CloudCommandError("confirmation_refused", "Nothing was archived.")
    return revision


def _shown_application(arguments: argparse.Namespace) -> str:
    """`applications show` takes the Agent as --application, or positionally as it always has."""

    positional, option = arguments.application_positional, arguments.application
    if positional is not None and option is not None and positional != option:
        raise CloudCommandError(
            "invalid_input",
            f"Name the Agent once: the argument {positional!r} and --application {option!r} "
            "differ.",
        )
    reference = option if option is not None else positional
    if reference is None:
        raise CloudCommandError("invalid_input", "Name the Agent with --application.")
    return reference


def _archive_status(operation: dict[str, Any]) -> str:
    status = operation.get("status")
    if status not in {"requested", "in_progress", "blocked", "completed"}:
        raise CloudApiError("api_response_invalid", "Archive status is invalid.")
    return str(status)


def _application_id(client: CloudApiClient, reference: str) -> str:
    return _matching_application(_listed_agents(client), reference)


def _application_ids(client: CloudApiClient, references: Sequence[str]) -> list[str]:
    """Each reference's Agent id, from one read of the Organization's Agents."""

    candidates = _listed_agents(client)
    return [_matching_application(candidates, reference) for reference in references]


def _listed_agents(client: CloudApiClient) -> list[dict[str, Any]]:
    # Archived Agents stay readable (status, logs, history), so resolve across lifecycles.
    applications = client.request("GET", "/v1/applications", query={"lifecycle": "all"}).get(
        "items", []
    )
    if not isinstance(applications, list):
        raise CloudApiError("api_response_invalid", "Application list is invalid.")
    return [application for application in applications if isinstance(application, dict)]


def _matching_application(candidates: list[dict[str, Any]], reference: str) -> str:
    # An exact slug always names its Agent: an archived Agent's reserved display name must
    # never make an active Agent's own slug ambiguous.
    matches = [application for application in candidates if application.get("id") == reference]
    if not matches:
        matches = [
            application
            for application in candidates
            if application.get("name") == reference
            or _slug(str(application.get("name", ""))) == reference
        ]
    if len(matches) != 1:
        raise CloudApiError(
            "application_not_found" if not matches else "application_ambiguous",
            f"Application reference did not resolve exactly once: {reference}",
        )
    return str(matches[0]["id"])


def _wait_for_deployment(
    client: CloudApiClient,
    *,
    application_id: str,
    deployment_id: str,
    include_failure_diagnostics: bool = False,
    poll_seconds: float,
    recovery_arguments: Sequence[str] = (),
    wait_seconds: float,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
    until_built: bool = False,
    until_promoted: bool = False,
    candidate: bool = False,
) -> dict[str, Any]:
    """Wait until the Release is ready, or only until it is built with `until_built`.

    With `until_promoted`, a promoted Release is returned even while Cloud holds its
    publication for unfinished sessions. A `candidate` discarded or expired meanwhile is
    reported as such, not as a failure.
    """

    _validate_wait(poll_seconds, wait_seconds)
    started = monotonic()
    deadline = started + wait_seconds
    path = f"/v1/applications/{application_id}/deployments/{deployment_id}"
    hold = _SessionHoldWatch(wait_seconds=wait_seconds, monotonic=monotonic)
    reads = _ReleaseReads(monotonic)
    progress = _WaitProgress()
    target = "built" if until_built else "promoted" if until_promoted else "ready"
    while True:
        deployment = reads.read(client, path, deadline=deadline)
        if deployment is None:
            sleep(poll_seconds)
            continue
        status = _deployment_status(deployment)
        _raise_if_superseded(
            deployment,
            application_id=application_id,
            deployment_id=deployment_id,
            recovery_arguments=recovery_arguments,
            client=client,
        )
        # A built Release whose publication waits for the serving release's sessions is
        # not ready yet: Cloud selects and publishes it, or refuses it, once they settle.
        deadline = hold.observe(deployment, deadline)
        if status in _DEPLOYMENT_READY and (
            hold.waiting is None or until_built or (until_promoted and status == "promoted")
        ):
            return deployment
        if status in _DEPLOYMENT_FAILURES:
            if candidate and _candidate_discarded(client, path=path, status=status):
                raise _discarded_candidate_error(deployment_id)
            _raise_terminal_deployment(
                application_id=application_id,
                deployment_id=deployment_id,
                status=status,
                recovery_arguments=recovery_arguments,
                failure=_deployment_failure(client, path=path)
                if include_failure_diagnostics
                else None,
            )
        now = monotonic()
        if now >= deadline:
            raise _CloudDeploymentStillRunningError(
                application_id=application_id,
                deployment_id=deployment_id,
                recovery_arguments=recovery_arguments,
                status=status,
                last_issue=hold.waiting,
                waited_seconds=now - started,
            )
        if hold.waiting is None:
            # A held publication reports its own wait.
            named = _cloud_deployment_id(deployment_id)
            progress.report(
                f"Waiting up to {wait_seconds:.0f}s for "
                f"{'the Release' if named is None else f'Release {named}'} to be {target}; "
                f"Cayu Cloud reports it as `{status}`."
            )
        sleep(poll_seconds)


class _WaitProgress:
    """Say on standard error what a wait is waiting for: before it first sleeps, and again
    only when that changes, so a long wait is never silent and a steady one isn't noisy."""

    def __init__(self) -> None:
        self._reported: str | None = None

    def report(self, message: str) -> None:
        if message != self._reported:
            self._reported = message
            print(f"cayu cloud: {message}", file=sys.stderr)


class _ReleaseReads:
    """One wait loop's reads of a Release, riding out a short run of transient failures.

    The Release keeps building, smoke testing or publishing in Cayu Cloud while the CLI
    polls it, so a brief outage between the CLI and Cloud is not the Release failing.
    """

    def __init__(self, monotonic: Callable[[], float]) -> None:
        self.failures = 0
        self.monotonic = monotonic

    def read(self, client: CloudApiClient, path: str, *, deadline: float) -> dict[str, Any] | None:
        """The Release, or `None` after a transient failure the loop should wait out.

        The clock is read only after a failure, so a healthy loop reads its clock
        exactly as before.
        """

        try:
            release = client.request("GET", path)
        except CloudApiError as exc:
            if (
                not _transient_api_error(exc)
                or self.failures >= _SERVICE_POLL_TRANSIENT_LIMIT
                or self.monotonic() >= deadline
            ):
                raise
            self.failures += 1
            return None
        self.failures = 0
        return release


class _SessionHoldWatch:
    """Follow a Release's publication while Cloud holds it for unfinished sessions.

    Cloud keeps the Release's status while its `session_preflight` waits, until the
    preflight's `deadline_at`. Each new waiting preflight is reported on standard error
    and extends the local wait to that deadline plus the command's own wait, so the
    publication that follows has its usual time.
    """

    def __init__(self, *, wait_seconds: float, monotonic: Callable[[], float]) -> None:
        self.wait_seconds = wait_seconds
        self.monotonic = monotonic
        self.waiting: str | None = None
        self._seen: tuple[object, ...] | None = None
        self._reported: tuple[object, ...] | None = None
        self._overdue_reported: tuple[object, ...] | None = None

    def observe(self, deployment: dict[str, Any], deadline: float) -> float:
        preflight = _waiting_session_preflight(deployment)
        if preflight is None:
            self.waiting = None
            return deadline
        self.waiting = preflight["message"]
        report = (preflight["message"], preflight["waiting_for"], preflight["deadline_at"])
        if report != self._reported:
            self._reported = report
            until = (
                f" Cayu Cloud decides by {preflight['deadline_at']}."
                if preflight["deadline_at"] is not None
                else ""
            )
            print(f"cayu cloud: {preflight['message']}{until}", file=sys.stderr)
        # Cloud checked at or after its own decision time and still holds the Release: say
        # so, since nothing else is reported while the hold lasts.
        status = deployment.get("status")
        if not isinstance(status, str) or status not in _DEPLOYMENT_STATUSES:
            status = "unknown"
        overdue = (preflight["deadline_at"], status)
        if (
            preflight["remaining_seconds"] == 0.0
            and preflight["checked_at"] is not None
            and overdue != self._overdue_reported
        ):
            self._overdue_reported = overdue
            print(
                f"cayu cloud: Cayu Cloud's decision time {preflight['deadline_at']} has passed, "
                f"but at {preflight['checked_at']} it still held the Release "
                f"(`{status}`, waiting for "
                f"{preflight['waiting_for'] or 'its sessions'}); still waiting.",
                file=sys.stderr,
            )
        # Only a new check extends the wait, so a preflight that stops changing can't
        # hold the command forever.
        seen = (preflight["checked_at"], *report)
        if seen == self._seen or preflight["remaining_seconds"] is None:
            return deadline
        self._seen = seen
        return max(deadline, self.monotonic() + preflight["remaining_seconds"] + self.wait_seconds)


def _waiting_session_preflight(deployment: dict[str, Any]) -> dict[str, Any] | None:
    """The Release's validated session preflight while it holds publication, else None.

    Unknown fields are ignored. A missing or invalid deadline still reports the wait but
    does not extend it.
    """

    candidate = deployment.get("session_preflight")
    if not isinstance(candidate, dict) or candidate.get("state") != "waiting":
        return None
    message = _deployment_failure_string(candidate.get("message"), max_bytes=4096)
    if message is None or safe_text(message, 4096) is None:
        message = "Cayu Cloud is waiting for the serving release's unfinished sessions."
    waiting_for = candidate.get("waiting_for")
    if not isinstance(waiting_for, str) or _SESSION_WAITING_FOR.fullmatch(waiting_for) is None:
        waiting_for = None
    deadline = _cloud_timestamp(candidate.get("deadline_at"))
    checked = _cloud_timestamp(candidate.get("checked_at"))
    remaining = None
    if deadline is not None:
        # Measured on Cloud's clock when it checked, so local clock skew doesn't matter.
        reference = checked if checked is not None else datetime.now(UTC)
        remaining = min(
            max((deadline - reference).total_seconds(), 0.0), float(_MAX_SESSION_WAIT_SECONDS)
        )
    return {
        "checked_at": None if checked is None else candidate["checked_at"],
        "deadline_at": None if deadline is None else candidate["deadline_at"],
        "message": message,
        "remaining_seconds": remaining,
        "waiting_for": waiting_for,
    }


def _raise_if_superseded(
    deployment: dict[str, Any],
    *,
    application_id: str,
    deployment_id: str,
    recovery_arguments: Sequence[str],
    client: CloudApiClient | None = None,
) -> None:
    """Stop following a Release Cloud won't publish.

    Cloud marks a held Release `superseded` when another one is selected while it waits
    for unfinished sessions. A Release that was never selected stays `smoke_tested`
    without a publication error, and Cloud refuses to retry it. One a promote selected
    before the hold stays `promoted`; with `client`, it is superseded only while the
    Agent has selected another Release, since a later rollback can select it again.
    """

    candidate = deployment.get("session_preflight")
    status = deployment.get("status")
    if (
        status not in _DEPLOYMENT_READY
        or not isinstance(candidate, dict)
        or candidate.get("state") != "superseded"
    ):
        return
    if status == "promoted":
        if client is None:
            return
        application = client.request("GET", f"/v1/applications/{application_id}")
        selected = application.get("current_deployment_id")
        if not isinstance(selected, str) or selected == deployment_id:
            return
    message = _deployment_failure_string(candidate.get("message"), max_bytes=4096)
    if message is None or safe_text(message, 4096) is None:
        message = (
            "Cayu Cloud selected another Release while this one waited for the serving "
            "release's unfinished sessions, so this one was not published."
        )
    raise _CloudReleaseSupersededError(
        message,
        application_id=application_id,
        deployment_id=deployment_id,
        recovery_arguments=recovery_arguments,
        status=str(status),
    )


def _cloud_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or len(value) > 64:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _promote_release(
    client: CloudApiClient,
    *,
    application: dict[str, Any],
    deployment_id: str,
    wait: bool,
    poll_seconds: float,
    recovery_arguments: Sequence[str],
    wait_seconds: float,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
    session_payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Promote a smoke-tested release, tolerating Cloud promoting it concurrently.

    Cloud's deployment worker promotes every smoke-tested release itself, reading the
    Agent's revision fresh. The CLI's promote carries the revision it read before the
    upload, so it loses that race whenever another release (often the previous one,
    still finishing) was promoted in between: Cloud answers 409 and then promotes this
    release anyway. A conflict is therefore only a failure when the release never
    becomes the promoted one.

    `session_payload` is a session choice the Release doesn't have yet. Cloud stores it
    once the promote selects the Release, so its publication uses it; a conflict leaves
    the Release's choice as it was.
    """

    application_id = str(application["id"])
    path = f"/v1/applications/{application_id}/deployments/{deployment_id}"
    try:
        promoted = client.request(
            "POST",
            f"{path}/promote",
            payload={
                "expected_application_revision": application["revision"],
                **(session_payload or {}),
            },
        )
    except CloudApiError as exc:
        if exc.status_code != 409 or exc.code == "unverified_release_consent_required":
            raise
        conflict = exc
    else:
        return promoted, client.request("GET", path)
    deadline = monotonic() + wait_seconds
    hold = _SessionHoldWatch(wait_seconds=wait_seconds, monotonic=monotonic)
    reads = _ReleaseReads(monotonic)
    while True:
        deployment = reads.read(client, path, deadline=deadline)
        if deployment is None:
            sleep(poll_seconds)
            continue
        status = _deployment_status(deployment)
        if status == "promoted":
            return client.request("GET", f"/v1/applications/{application_id}"), deployment
        # Cloud won't promote a Release another one superseded while it waited.
        _raise_if_superseded(
            deployment,
            application_id=application_id,
            deployment_id=deployment_id,
            recovery_arguments=recovery_arguments,
        )
        publication_error = _deployment_publication_error(deployment)
        if status == "smoke_tested" and publication_error is not None:
            # Cloud refused to publish it (for example for unfinished sessions), so it
            # won't promote it on its own.
            raise _CloudServicePublicationError(
                publication_error,
                application_id=application_id,
                deployment_id=deployment_id,
                recovery_arguments=recovery_arguments,
                release=deployment,
            )
        if wait:
            deadline = hold.observe(deployment, deadline)
        if status in _DEPLOYMENT_FAILURES:
            _raise_terminal_deployment(
                application_id=application_id,
                deployment_id=deployment_id,
                status=status,
                recovery_arguments=recovery_arguments,
                failure=_deployment_failure(client, path=path),
            )
        if status != "smoke_tested" or not wait or monotonic() >= deadline:
            raise _CloudPromotionConflictError(
                conflict,
                application_id=application_id,
                deployment_id=deployment_id,
                recovery_arguments=recovery_arguments,
                status=status,
            )
        sleep(poll_seconds)


def _raise_terminal_deployment(
    *,
    application_id: str,
    deployment_id: str,
    status: str,
    recovery_arguments: Sequence[str],
    failure: _CloudDeploymentFailure | None,
    replayed: bool = False,
    retry_rejection: str | None = None,
) -> Never:
    details: dict[str, object] = {"status": status}
    app = _cloud_application_id(application_id)
    deployment = _cloud_deployment_id(deployment_id)
    if app is not None:
        details["application"] = app
    if deployment is not None:
        details["deployment_id"] = deployment
    if replayed:
        details["replayed"] = True
    if app is not None and deployment is not None:
        details["commands"] = {
            action: shlex.join(
                [
                    "cayu",
                    "cloud",
                    *recovery_arguments,
                    "deployment",
                    action,
                    deployment,
                    "--application",
                    app,
                ]
            )
            for action in (
                ("logs", "timeline", "retry")
                if retry_rejection is None and (failure is None or failure["automatic_retryable"])
                else ("logs", "timeline")
            )
        }
    if failure is not None and retry_rejection is not None:
        raise _CloudDeploymentFailureError(
            "deployment_retry_rejected", retry_rejection, failure=failure, details=details
        )
    if failure is not None:
        hint = (
            " Change the source and deploy again."
            if replayed and not failure["automatic_retryable"]
            else ""
        )
        raise _CloudDeploymentFailureError(
            "deployment_failed" if replayed else failure["code"],
            failure["message"] + hint,
            failure=failure,
            details=details,
        )
    details["diagnostic_status"] = "unavailable_or_unsupported"
    raise _CloudDeploymentDiagnosticUnavailableError(details)


def _deployment_failure(
    client: CloudApiClient,
    *,
    path: str,
) -> _CloudDeploymentFailure | None:
    try:
        timeline = client.request("GET", f"{path}/timeline")
    except CloudApiError:
        return None
    candidate = timeline.get("failure")
    if not isinstance(candidate, dict):
        return None
    if "schema_version" in candidate:
        parsed = parse_build_failure(candidate)
        if parsed is not None and _application_health_failure(parsed["code"], parsed["detail"]):
            parsed["automatic_retryable"] = False
        return parsed
    code = _deployment_failure_string(candidate.get("code"), max_bytes=64)
    phase = _deployment_failure_string(candidate.get("phase"), max_bytes=64)
    detail = _deployment_failure_string(candidate.get("detail"), max_bytes=4096)
    hint = _deployment_failure_string(candidate.get("hint"), max_bytes=1024)
    message = _deployment_failure_string(candidate.get("message"), max_bytes=512)
    if code is None or phase is None or detail is None or hint is None or message is None:
        return None
    automatic_retryable = candidate.get("automatic_retryable")
    if (
        code == "source_build_failed"
        and "schema_version" not in candidate
        and detail
        not in {
            "The Agent dependency set could not be resolved.",
            "The Agent Docker build context is invalid.",
            "The Agent package discovery configuration is ambiguous.",
            "The Agent Python project or lockfile is incomplete.",
            "The Agent source or a required package failed to compile.",
        }
    ):
        return None
    if (
        type(automatic_retryable) is not bool
        or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code) is None
        or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", phase) is None
        or any(
            safe_text(candidate.get(key), limit) is None
            for key, limit in (("message", 512), ("detail", 4096), ("hint", 1024))
        )
    ):
        return None
    if _application_health_failure(code, detail):
        automatic_retryable = False
    return {
        "automatic_retryable": automatic_retryable,
        "code": code,
        "detail": detail,
        "hint": hint,
        "message": message,
        "phase": phase,
    }


def _application_health_failure(code: str, detail: str) -> bool:
    """Whether a smoke failure was the Agent's own health probe, on any smoke provider.

    Cloud reports it as "application process health check failed inside the release
    sandbox"; the E2B and Lambda MicroVM providers' raw wording ("... probe failed
    inside E2B" / "... inside the MicroVM") carries the same phrase.
    """

    return code == "release_smoke_failed" and "application process health" in detail.lower()


_RETRY_FAMILY_VERSION = re.compile(r"(.+?)(?:-retry-[0-9]+)*")


def _retry_family_root(version: str) -> str:
    """Version shared by an original Release and its retries, including nested ones."""

    match = _RETRY_FAMILY_VERSION.fullmatch(version)
    return (version if match is None else match.group(1))[:110]


def _latest_source_retry(
    client: CloudApiClient, application_id: str, original: dict[str, Any]
) -> dict[str, Any]:
    """Follow the immutable retry family before deciding whether to submit work.

    Members are the original's direct `-retry-N` children and, for deployments made
    by earlier clients and servers, nested `-retry-N-retry-M` versions.
    """

    version = original.get("version")
    digest = original.get("manifest_digest")
    if not isinstance(version, str) or not isinstance(digest, str):
        return original
    root = _retry_family_root(version)
    cursor = None
    seen = set()
    latest = original
    for _page in range(100):
        query = {"limit": "100"}
        if cursor is not None:
            query["cursor"] = cursor
        page = client.request("GET", f"/v1/applications/{application_id}/deployments", query=query)
        items = page.get("items")
        if not isinstance(items, list):
            raise CloudApiError(
                "api_response_invalid", "Cayu Cloud returned an invalid deployment list."
            )
        for item in items:
            if not isinstance(item, dict):
                continue
            candidate_version = item.get("version", "")
            if (
                isinstance(candidate_version, str)
                and item.get("id") != original.get("id")
                and _retry_family_root(candidate_version) == root
                and item.get("manifest_digest") == digest
                and item.get("policy_version") == original.get("policy_version")
                and isinstance(item.get("created_at"), str)
                and (
                    latest is original
                    or (item["created_at"], str(item.get("id")))
                    > (latest["created_at"], str(latest.get("id")))
                )
            ):
                _deployment_status(item)
                latest = item
        cursor = page.get("next_cursor")
        if cursor is None:
            return latest
        if not isinstance(cursor, str) or cursor in seen:
            break
        seen.add(cursor)
    raise CloudApiError(
        "api_response_invalid", "Cayu Cloud retry history pagination did not converge."
    )


def _deployment_failure_string(value: object, *, max_bytes: int) -> str | None:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or not value.isprintable()
        or len(value.encode("utf-8")) > max_bytes
    ):
        return None
    return value


def _deployment_status(deployment: dict[str, Any]) -> str:
    status = deployment.get("status")
    if not isinstance(status, str) or status not in _DEPLOYMENT_STATUSES:
        raise CloudApiError(
            "api_response_invalid",
            "Cayu Cloud returned an invalid deployment status.",
        )
    return status


def _read_or_none(client: CloudApiClient, path: str) -> dict[str, Any] | None:
    """GET a resource that may not exist yet, such as a pending service or an archive."""

    try:
        return client.request("GET", path)
    except CloudApiError as exc:
        if exc.status_code == 404:
            return None
        raise


def _deployment_publication_error(deployment: dict[str, Any]) -> dict[str, Any] | None:
    candidate = deployment.get("publication_error")
    if not isinstance(candidate, dict):
        return None
    error: dict[str, Any] = {}
    for key, max_bytes in (("code", 64), ("message", 512), ("detail", 4096), ("hint", 1024)):
        value = _deployment_failure_string(candidate.get(key), max_bytes=max_bytes)
        if value is not None:
            error[key] = value
    if not {"code", "message", "hint"} <= set(error):
        return None
    sessions = _publication_session_acknowledgements(candidate.get("acknowledge_sessions"))
    if sessions:
        error["acknowledge_sessions"] = sessions
    breaking = candidate.get("acknowledge_breaking")
    if (
        isinstance(breaking, list)
        and 0 < len(breaking) <= _MAX_STORAGE_ACKNOWLEDGEMENTS
        and all(type(item) is int and 0 < item <= _MAX_STORAGE_REVISION for item in breaking)
    ):
        # The breaking revisions a retry must acknowledge.
        error["acknowledge_breaking"] = sorted(set(breaking))
    if candidate.get("retryable") is False:
        error["retryable"] = False
    return error


def _publication_session_acknowledgements(value: object) -> list[str]:
    """The sessions a refusal asks a `proceed` retry to name; empty unless all are valid."""

    if not isinstance(value, list) or len(value) > _MAX_SESSION_ACKNOWLEDGEMENTS:
        return []
    sessions: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not _valid_session_id(item):
            return []
        sessions.add(item)
    if _ACKNOWLEDGE_ALL_SESSIONS in sessions:
        return [_ACKNOWLEDGE_ALL_SESSIONS]
    return sorted(sessions)


def _transient_api_error(exc: CloudApiError) -> bool:
    # `agent_starting`: a read of Compass or Compound that got no answer while Cloud held it to
    # wake the product (`CloudApiClient.request`), which the next poll may find up.
    if exc.category == "agent_starting":
        return True
    return exc.category == "api_unavailable" or exc.status_code in _TRANSIENT_HTTP_STATUSES


def _web_not_ready_message(service: dict[str, Any]) -> str | None:
    for issue in _service_issues(service):
        if issue.get("code") == "web_not_ready":
            return _deployment_failure_string(issue.get("message"), max_bytes=512)
    return None


def _wait_for_service(
    client: CloudApiClient,
    *,
    application_id: str,
    initial: dict[str, Any] | None,
    expected_deployment_id: str | None = None,
    allow_sleeping: bool = False,
    poll_seconds: float,
    recovery_arguments: Sequence[str] = (),
    wait_seconds: float,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> dict[str, Any]:
    _validate_wait(poll_seconds, wait_seconds)
    started = monotonic()
    deadline = started + wait_seconds
    path = f"/v1/applications/{application_id}/service"
    service = initial
    transient_failures = 0
    last_issue: str | None = None
    hold = _SessionHoldWatch(wait_seconds=wait_seconds, monotonic=monotonic)
    progress = _WaitProgress()
    while True:
        pending = service is None or (
            expected_deployment_id is not None
            and service.get("deployment_id") != expected_deployment_id
        )
        if service is not None and service.get("status") == "archived":
            # Archive retires the service for good, even mid-deploy: never wait it out.
            raise archived_agent_error()
        status = "starting" if pending or service is None else _service_status(service)
        if pending and expected_deployment_id is not None:
            # A publication failure after promotion leaves the old or no service, and so
            # does a publication Cloud holds for the serving release's sessions.
            try:
                expected = client.request(
                    "GET",
                    f"/v1/applications/{application_id}/deployments/{expected_deployment_id}",
                )
            except CloudApiError as exc:
                if not _transient_api_error(exc):
                    raise
                expected = None
            publication_error = None
            if expected is not None:
                _raise_if_superseded(
                    expected,
                    application_id=application_id,
                    deployment_id=expected_deployment_id,
                    recovery_arguments=recovery_arguments,
                    client=client,
                )
                publication_error = _deployment_publication_error(expected)
                deadline = hold.observe(expected, deadline)
                last_issue = hold.waiting or last_issue
            if publication_error is not None:
                raise _CloudServicePublicationError(
                    publication_error,
                    application_id=application_id,
                    deployment_id=expected_deployment_id,
                    recovery_arguments=recovery_arguments,
                    release=expected,
                )
        elif service is not None:
            last_issue = _web_not_ready_message(service) or last_issue
        # Reusing a selected Release does not wake an idle service. The pending
        # check above still requires the service to belong to the expected Release.
        if status in _SERVICE_READY or (allow_sleeping and status == "sleeping"):
            assert service is not None
            return service
        if status in _SERVICE_FAILURES:
            assert service is not None
            issues = _service_issues(service)
            raise _CloudServiceHealthError(
                "service_degraded" if status == "degraded" else "service_failed",
                _service_failure_message(issues, status=str(status)),
                issues=issues,
            )
        now = monotonic()
        waiting_for = _service_wait_target(
            service, pending=pending, expected_deployment_id=expected_deployment_id
        )
        if now >= deadline:
            raise _CloudServiceStillRunningError(
                application_id=application_id,
                deleting=False,
                recovery_arguments=recovery_arguments,
                status=status,
                waited_seconds=now - started,
                last_issue=last_issue,
                waiting_for=waiting_for,
            )
        if hold.waiting is None:
            # A held publication reports its own wait.
            progress.report(f"Waiting up to {wait_seconds:.0f}s for {waiting_for}.")
        sleep(poll_seconds)
        try:
            service = _read_or_none(client, path)
        except CloudApiError as exc:
            # A brief API outage while the service starts is not a failed deploy.
            if not _transient_api_error(exc) or transient_failures >= _SERVICE_POLL_TRANSIENT_LIMIT:
                raise
            transient_failures += 1
            continue
        transient_failures = 0


def _service_wait_target(
    service: dict[str, Any] | None, *, pending: bool, expected_deployment_id: str | None
) -> str:
    """What a service wait is waiting for, and where the service stands, in plain words."""

    expected = (
        None if expected_deployment_id is None else _cloud_deployment_id(expected_deployment_id)
    )
    release = "" if expected is None else f" Release {expected}"
    if service is None:
        return f"the Agent's service to run{release or ' its Release'}; no service runs yet"
    if expected_deployment_id is not None and pending:
        serving = service.get("deployment_id")
        current = _cloud_deployment_id(serving) if isinstance(serving, str) else None
        return (
            f"the Agent's service to run{release or ' the Release'}; it still runs "
            f"{'another Release' if current is None else f'Release {current}'}"
        )
    status = service.get("status")
    shown = status if isinstance(status, str) and status in _SERVICE_STATUSES else "starting"
    return (
        f"the Agent's service{'' if expected is None else f' on{release}'} to be running; "
        f"Cayu Cloud reports it as `{shown}`"
    )


def _wait_until_serving(
    client: CloudApiClient,
    *,
    application_id: str,
    deployment_id: str,
    release: dict[str, Any],
    poll_seconds: float,
    recovery_arguments: Sequence[str],
    wait_seconds: float,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> dict[str, Any]:
    """Wait until the Agent's service runs ``release``, a Release that is ready.

    Cloud selects and publishes a smoke-tested Release itself, unless it is staged and waits
    for someone to promote it; a promoted Release runs only while the Agent selects it.
    Neither of those is waited for. A Release the service already runs counts while its web
    process sleeps, as for a deploy that reuses one. Those decisions need the service as it
    is, so a throttled or unavailable read is retried first, as the service wait retries it.
    """

    path = f"/v1/applications/{application_id}/service"
    deadline = monotonic() + wait_seconds
    failures = 0
    while True:
        try:
            service = _read_or_none(client, path)
        except CloudApiError as exc:
            if (
                not _transient_api_error(exc)
                or failures >= _SERVICE_POLL_TRANSIENT_LIMIT
                or monotonic() >= deadline
            ):
                raise
            failures += 1
            sleep(poll_seconds)
            continue
        break
    serving = service is not None and service.get("deployment_id") == deployment_id
    status = _deployment_status(release)
    if (
        not serving
        and status == "smoke_tested"
        and (release.get("stage_only") is True or isinstance(release.get("candidate"), dict))
        and not _selection_in_progress(client, application_id, deployment_id)
    ):
        named = _cloud_deployment_id(deployment_id)
        raise CloudCommandError(
            "release_not_promoted",
            f"{'The Release' if named is None else f'Release {named}'} is staged, so Cayu "
            "Cloud publishes it only once someone promotes it with `cayu cloud deployment "
            "promote`.",
        )
    if (
        not serving
        and status == "promoted"
        and not _selection_in_progress(client, application_id, deployment_id)
    ):
        application = client.request("GET", f"/v1/applications/{application_id}")
        if (
            "current_deployment_id" in application
            and application["current_deployment_id"] != deployment_id
        ):
            raise _CloudReleaseNotSelectedError(
                application_id=application_id,
                deployment_id=deployment_id,
                current_deployment_id=application["current_deployment_id"],
                recovery_arguments=recovery_arguments,
            )
    return _wait_for_service(
        client,
        application_id=application_id,
        initial=service,
        expected_deployment_id=deployment_id,
        allow_sleeping=True,
        poll_seconds=poll_seconds,
        recovery_arguments=recovery_arguments,
        wait_seconds=wait_seconds,
        sleep=sleep,
        monotonic=monotonic,
    )


def _release_runs_no_service(release: dict[str, Any]) -> bool:
    """Whether Cloud recorded the Release's manifest as declaring no web, worker or schedule.

    Cloud's canonical manifest omits an absent runtime.
    """

    manifest = release.get("manifest")
    return isinstance(manifest, dict) and manifest.get("runtime") is None


def _selection_in_progress(client: CloudApiClient, application_id: str, deployment_id: str) -> bool:
    """Whether Cloud is selecting the Release now, as its timeline's selection step says.

    A staged candidate someone promoted is prepared before it is selected, and a held
    publication waits for sessions; both show the step as active. An unreadable timeline
    counts as in progress, so a wait never refuses on a guess.
    """

    try:
        timeline = client.request(
            "GET", f"/v1/applications/{application_id}/deployments/{deployment_id}/timeline"
        )
    except CloudApiError:
        return True
    items = timeline.get("items")
    return not isinstance(items, list) or any(
        isinstance(item, dict)
        and item.get("key") == "release_selected"
        and item.get("state") == "active"
        for item in items
    )


def _service_status(service: dict[str, Any]) -> str:
    status = service.get("status")
    if not isinstance(status, str) or status not in _SERVICE_STATUSES:
        raise CloudApiError(
            "api_response_invalid",
            "Cayu Cloud returned an invalid Agent service status.",
        )
    return status


def _service_issues(service: dict[str, Any]) -> list[dict[str, Any]]:
    issues = service.get("issues")
    if not isinstance(issues, list):
        return []
    return [dict(issue) for issue in issues if isinstance(issue, dict)]


def _service_failure_message(issues: Sequence[dict[str, Any]], *, status: str) -> str:
    diagnostics: list[str] = []
    for issue in issues:
        message = issue.get("message")
        hint = issue.get("hint")
        parts = [value for value in (message, hint) if isinstance(value, str) and value]
        if parts:
            diagnostics.append(" ".join(parts))
    if diagnostics:
        return " ".join(diagnostics)
    return f"Agent service reached terminal status: {status}"


def _read_context(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise CloudCommandError("context_invalid", "Could not read Cayu Cloud context.") from exc
    # It signs in with an API-key file or with the saved login `login --api-url` made.
    keys = (
        [key for key in ("api_key_file", "login_file") if key in payload]
        if isinstance(payload, dict)
        else []
    )
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 1
        or payload.get("status") != "ready"
        or not isinstance(payload.get("api_url"), str)
        or not payload["api_url"]
        or len(keys) != 1
        or not isinstance(payload[keys[0]], str)
        or not payload[keys[0]]
    ):
        raise CloudCommandError("context_invalid", "Cayu Cloud context is invalid.")
    return payload


def _read_api_key_file(path: Path) -> str:
    try:
        api_key = path.expanduser().read_text().strip()
    except OSError as exc:
        raise CloudCommandError(
            "api_key_unavailable",
            "Could not read the Cayu Cloud API key file.",
        ) from exc
    if not api_key or any(character.isspace() for character in api_key):
        raise CloudCommandError(
            "api_key_unavailable",
            "Cayu Cloud API key must be a non-empty canonical value.",
        )
    return api_key


def _context_file_path(context_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return context_path.expanduser().resolve().parent / path


def _selected_context_path(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit.expanduser()
    configured = os.environ.get("CAYU_CLOUD_CONTEXT")
    if configured:
        return Path(configured).expanduser()
    return _persisted_context_path()


def _persisted_context_path() -> Path | None:
    """The context `cayu cloud context use` selected, or None when none is selected."""

    config_path = _active_config_path()
    try:
        payload = json.loads(config_path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise CloudCommandError(
            "context_not_selected",
            "No valid Cayu Cloud context is selected.",
        ) from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 1
        or set(payload) != {"active_context", "schema_version"}
        or not isinstance(payload.get("active_context"), str)
    ):
        raise CloudCommandError(
            "context_not_selected",
            "No valid Cayu Cloud context is selected.",
        )
    selected = Path(payload["active_context"])
    if not selected.is_absolute():
        raise CloudCommandError(
            "context_not_selected",
            "The active Cayu Cloud context reference is not absolute.",
        )
    return selected


def _selected_context(explicit: Path | None) -> tuple[Path, dict[str, Any]]:
    selected = _selected_context_path(explicit)
    if selected is None:
        raise CloudCommandError(
            "context_not_selected",
            "Select a Cayu Cloud context with `cayu cloud context use PATH`.",
        )
    return selected, _read_context(selected)


def _context_source(explicit: Path | None) -> str:
    if explicit is not None:
        return "explicit"
    if os.environ.get("CAYU_CLOUD_CONTEXT"):
        return "environment"
    return "persisted"


def _configured_cloud_api_url(
    arguments: argparse.Namespace,
    *,
    context: dict[str, Any] | None,
    context_path: Path | None,
) -> str | None:
    def context_url() -> str | None:
        if context_path is None:
            return None
        selected_context = context if context is not None else _read_context(context_path)
        return _context_api_url(selected_context)

    if context_path is not None and _context_source(arguments.context) != "persisted":
        return context_url()
    environment_url = os.environ.get("CAYU_CLOUD_API_URL")
    if environment_url:
        # The same spelling as a context's, so only another Cloud is a mismatch.
        try:
            return _normalized_api_url(environment_url)
        except ValueError as exc:
            # The URL check's own reason, never the variable's value.
            raise CloudCommandError("invalid_input", str(exc)) from None
    return context_url()


def _cloud_login_authority_fingerprint(credentials: CloudAuthCredentials) -> str:
    authority = {
        "api_url": credentials.api_url,
        "organization_id": credentials.organization_id,
        "user_id": credentials.user_id,
        "workos_api_hostname": credentials.workos_api_hostname,
        "workos_client_id": credentials.workos_client_id,
    }
    payload = json.dumps(authority, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(b"cayu.cloud-login-authority.v1\0" + payload).hexdigest()


def _cloud_client(
    arguments: argparse.Namespace,
    *,
    context: dict[str, Any] | None = None,
    context_path: Path | None = None,
    organization: str | None = None,
    sign_in: _SignIn | None = None,
) -> CloudApiClient:
    """The client a command acts with. ``organization`` makes a login act in that one of the
    person's Organizations for this command; an API key can't, and acts in its own.
    ``sign_in`` is the command's own `_cloud_sign_in`, when it has read it already."""

    if sign_in is None:
        sign_in = _cloud_sign_in(arguments, context=context, context_path=context_path)
    if sign_in.cli_session is not None:
        assert sign_in.cli_sessions is not None
        return _cli_session_client(
            arguments,
            sign_in.cli_sessions,
            sign_in.cli_session,
            api_url=sign_in.api_url,
            organization=organization,
        )
    if sign_in.login is not None:
        return _login_client(
            arguments, sign_in.login, api_url=sign_in.api_url, organization=organization
        )
    if sign_in.api_key_file is not None:
        return CloudApiClient.from_key_file(
            api_url=sign_in.api_url,
            api_key_file=sign_in.api_key_file,
            timeout_seconds=arguments.timeout_seconds,
            wake_read_timeout_seconds=_wake_read_timeout(arguments),
        )
    assert sign_in.api_key is not None
    return CloudApiClient(
        api_url=sign_in.api_url,
        api_key=sign_in.api_key,
        timeout_seconds=arguments.timeout_seconds,
        wake_read_timeout_seconds=_wake_read_timeout(arguments),
    )


@dataclasses.dataclass(frozen=True)
class _SignIn:
    """What a command signs in with, read from this computer alone: `CAYU_CLOUD_API_KEY`, an
    API-key file, a CLI sign-in through the portal, or a saved login, for the Cloud at
    ``api_url``."""

    api_url: str
    api_key: str | None = dataclasses.field(default=None, repr=False)
    api_key_file: Path | None = None
    cli_sessions: CliSessionStore | None = None
    cli_session: CliSession | None = None
    login: CloudAuthStore | None = None


def _cloud_sign_in(
    arguments: argparse.Namespace,
    *,
    context: dict[str, Any] | None = None,
    context_path: Path | None = None,
) -> _SignIn:
    """What `_cloud_client` signs in with. Nothing is renewed and Cloud is not asked."""

    context = context or {}
    context_is_selected = context_path is not None
    configured_api_url = _configured_cloud_api_url(
        arguments,
        context=context,
        context_path=context_path,
    )
    environment_key_file = os.environ.get("CAYU_CLOUD_API_KEY_FILE") or None
    key_file_value = arguments.api_key_file or environment_key_file
    environment_key = os.environ.get("CAYU_CLOUD_API_KEY")
    if environment_key:
        api_url = configured_api_url or _PRODUCTION_API_URL
        return _SignIn(api_url=str(api_url).rstrip("/"), api_key=environment_key)
    if context_is_selected and key_file_value is None:
        context_api_url = _context_api_url(context)
        if configured_api_url != context_api_url:
            raise CloudAuthError(
                "context_api_mismatch",
                "CAYU_CLOUD_API_URL differs from the persisted context; provide "
                "an explicit API key for that Cayu Cloud or select a matching context.",
            )
        assert context_path is not None
        sessions = _context_cli_session(context_path, context)
        if sessions is not None and (session := sessions.load()) is not None:
            return _SignIn(api_url=context_api_url, cli_sessions=sessions, cli_session=session)
        install_login = _context_login(context_path, context)
        if install_login is not None:
            return _SignIn(api_url=context_api_url, login=install_login)
    if key_file_value is not None or context_is_selected:
        api_url = configured_api_url or _PRODUCTION_API_URL
        selected_key_file = key_file_value or context.get("api_key_file")
        if not selected_key_file:
            raise CloudApiError(
                "api_key_unavailable",
                "CAYU_CLOUD_API_KEY or a private API-key file is required.",
            )
        key_file_path = Path(selected_key_file).expanduser()
        if (
            arguments.api_key_file is None
            and environment_key_file is None
            and context_path is not None
        ):
            key_file_path = _context_file_path(context_path, str(selected_key_file))
        return _SignIn(api_url=str(api_url), api_key_file=key_file_path)

    auth_store = CloudAuthStore()
    saved = auth_store.load()
    if saved is not None:
        # The saved login without a context is for the default Cloud URL: one made for another
        # Cloud is refused first, so the address refusal below names the Cloud it is really for.
        _require_login_for(saved, api_url=_PRODUCTION_API_URL)
        _require_default_cloud_address(configured_api_url)
        return _SignIn(api_url=_PRODUCTION_API_URL, login=auth_store)

    raise CloudAuthError(
        "login_required",
        "Sign in with `cayu cloud login`, select a private context, or provide an API key.",
    )


def _signed_in_as(sign_in: _SignIn, *, organization: str | None) -> SignedIn:
    """Who a client made from ``sign_in`` acts as, from this computer alone: the person and the
    Organization of its CLI sign-in or saved login (``organization`` when it names another of
    the login's), and neither for an API key. A saved login is not renewed, so this answers
    while the authentication service or Cloud can't."""

    if sign_in.cli_session is not None:
        session = _require_cli_session_organization(sign_in.cli_session, organization)
        return SignedIn(sign_in.api_url, session.organization_id, session.user_id)
    if sign_in.login is not None:
        saved = _require_login_for(sign_in.login.load(), api_url=sign_in.api_url)
        return SignedIn(sign_in.api_url, organization or saved.organization_id, saved.user_id)
    return SignedIn(sign_in.api_url, None, None)


def member_client(*, timeout_seconds: float) -> CloudApiClient | None:
    """The client a `cayu cloud` command given no options acts with: `CAYU_CLOUD_API_KEY`, the
    selected context or the saved login, in the Organization `CAYU_CLOUD_ORGANIZATION` names; None
    when none of them signs in. A local process's connector tools read their catalog and run with
    it (`cayu.connections.tools`)."""

    try:
        return cloud_client(timeout_seconds=timeout_seconds)
    except CloudAuthError as exc:
        if exc.category == "login_required":
            return None
        raise


def _cli_session_client(
    arguments: argparse.Namespace,
    sessions: CliSessionStore,
    session: CliSession,
    *,
    api_url: str,
    organization: str | None,
) -> CloudApiClient:
    """A client signed in with the CLI sign-in ``session``, which acts in its one Organization."""

    _require_cli_session_for(session, api_url=api_url)
    _require_cli_session_organization(session, organization)

    def ended(error: CloudApiError) -> Exception:
        # Cloud ended the sign-in (revoked, idle, or refused by the identity provider). It can't
        # be renewed, so its file goes, unless another login has replaced it meanwhile, and the
        # next command says to sign in.
        with contextlib.suppress(CloudAuthError):
            if sessions.holds(session):
                sessions.delete()
        reason = "" if error.detail is None else f" {error.detail}"
        code = "" if error.code is None else f" ({error.code})"
        return CloudAuthError(
            "login_required",
            f"Cayu Cloud ended this CLI sign-in{code}.{reason} Sign in again with "
            f"`{_login_command(api_url)}`.",
        )

    return CloudApiClient(
        api_url=api_url,
        api_key=session.access_token,
        timeout_seconds=arguments.timeout_seconds,
        wake_read_timeout_seconds=_wake_read_timeout(arguments),
        ended_credential=ended,
    )


def _require_cli_session_organization(session: CliSession, organization: str | None) -> CliSession:
    """The CLI sign-in ``session``, which acts in its one Organization: ``organization`` is
    refused when it names another."""

    if organization not in {None, session.organization_id}:
        raise CloudAuthError(
            "organization_unavailable",
            f"This sign-in acts in Organization {terminal_safe(session.organization_id)} only, "
            f"not {terminal_safe(str(organization))}.",
        )
    return session


def _login_client(
    arguments: argparse.Namespace,
    auth_store: CloudAuthStore,
    *,
    api_url: str,
    organization: str | None = None,
) -> CloudApiClient:
    """A client signed in with ``auth_store``'s login, which must be made for ``api_url``.

    With ``organization``, it acts in that one of the person's Organizations, with a token of
    its own (`cloud_credentials_in_organization`); the saved login keeps acting in its own.
    Its WorkOS authority (Cloud, WorkOS client, Organization and user) is fixed for the whole
    command: a refreshed login made for anything else is refused before it is sent.
    """

    saved = _require_login_for(auth_store.load(), api_url=api_url)
    if organization is not None and organization != saved.organization_id:
        _require_membership(arguments, auth_store, api_url=api_url, organization=organization)

    def credentials_now(rejected: str | None = None) -> CloudAuthCredentials:
        if organization is None:
            current = fresh_cloud_credentials(
                auth_store,
                timeout_seconds=arguments.timeout_seconds,
                rejected_access_token=rejected,
            )
        else:
            current = cloud_credentials_in_organization(
                auth_store,
                organization,
                timeout_seconds=arguments.timeout_seconds,
                rejected_access_token=rejected,
            )
        if current is None:
            raise CloudAuthError(
                "cloud_auth_unavailable",
                "Could not read the local Cayu Cloud login.",
            )
        return current

    credentials = credentials_now()
    authority_fingerprint = _cloud_login_authority_fingerprint(
        saved if organization is None else credentials
    )

    def require_same_login_authority(current: CloudAuthCredentials) -> None:
        if _cloud_login_authority_fingerprint(current) != authority_fingerprint:
            raise CloudAuthError(
                "login_authority_changed",
                f"The Cayu Cloud login authority changed; run `{_login_command(api_url)}` again.",
            )

    def current_access_token(rejected: str | None = None) -> str:
        current = credentials_now(rejected)
        require_same_login_authority(current)
        return current.access_token

    require_same_login_authority(credentials)
    return CloudApiClient(
        api_url=api_url,
        api_key=credentials.access_token,
        timeout_seconds=arguments.timeout_seconds,
        wake_read_timeout_seconds=_wake_read_timeout(arguments),
        api_key_provider=current_access_token,
        # A long deploy wait can outlive a token Cloud rejects before the local
        # clock says it expires; refresh it once instead of failing the wait.
        rejected_api_key_provider=current_access_token,
        login=CloudLogin(
            path=auth_store.path,
            user_id=credentials.user_id,
            organization_id=credentials.organization_id,
        ),
    )


def _require_membership(
    arguments: argparse.Namespace,
    auth_store: CloudAuthStore,
    *,
    api_url: str,
    organization: str,
) -> None:
    """Refuse, before a refresh token is spent, an Organization the login isn't a member of,
    naming the ones it can act in. When Cloud can't list them, WorkOS's refusal of the
    exchange (`organization_unavailable`) still stops the command."""

    current = fresh_cloud_credentials(auth_store, timeout_seconds=arguments.timeout_seconds)
    if current is None:
        raise CloudAuthError("cloud_auth_unavailable", "Could not read the local Cayu Cloud login.")
    try:
        listing = CloudApiClient(
            api_url=api_url,
            api_key=current.access_token,
            timeout_seconds=arguments.timeout_seconds,
        ).request("GET", "/v1/me/organizations")
    except CloudApiError:
        return
    items = listing.get("items")
    if not isinstance(items, list):
        return
    members = [item for item in items if isinstance(item, dict) and isinstance(item.get("id"), str)]
    if any(item["id"] == organization for item in members):
        return
    named = [
        Organization(
            api_url=api_url,
            id=terminal_safe(item["id"]),
            name=(
                item["name"]
                if isinstance(item.get("name"), str)
                and item["name"].strip()
                and item["name"].isprintable()
                else None
            ),
        )
        for item in members
    ]
    can = ", ".join(
        organization_.id
        if organization_.name is None
        else f"{organization_.name} ({organization_.id})"
        for organization_ in named
    )
    raise AgentOrganizationError(
        "organization_unavailable",
        f"This login isn't a member of Organization {terminal_safe(organization)} on {api_url}, "
        "so it can't act there. "
        + (f"It can act in: {can}." if can else "It isn't a member of any Organization there."),
        details={
            "intended_organization_id": organization,
            "member_organizations": [organization_.public() for organization_ in named],
        },
    )


def _evidence_directory(arguments: argparse.Namespace) -> Path:
    if arguments.evidence_dir is not None:
        return arguments.evidence_dir.expanduser().resolve()
    configured = os.environ.get("CAYU_CLOUD_EVIDENCE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path.home() / ".local" / "state" / "cayu-cloud" / "evidence"


def _cloud_recovery_arguments(arguments: argparse.Namespace) -> tuple[str, ...]:
    result: list[str] = []
    for flag, value in (
        ("--context", getattr(arguments, "context", None)),
        ("--api-key-file", getattr(arguments, "api_key_file", None)),
        # A command that named its Organization (by flag or CAYU_CLOUD_ORGANIZATION) prints
        # follow-ups that name it too, so a copied one acts where this one did.
        (
            "--organization",
            getattr(arguments, "_cloud_organization", None)
            or getattr(arguments, "intended_organization", None),
        ),
    ):
        if value is not None:
            result.extend((flag, str(value)))
    return tuple(result)


def _suggestion_prefix(arguments: argparse.Namespace) -> tuple[tuple[str, ...], list[str]]:
    """`cayu cloud` and the options that make a suggested command act where this one did,
    whatever selected it: the Organization it acted in, and a context or API key file chosen
    through the environment, each by its flag. A key file is named by its path, never read.
    Also the names of the variables a suggestion still relies on, which no flag repeats (an
    API URL, or an API key given by value, which is never repeated); never their values."""

    words = list(_cloud_recovery_arguments(arguments))
    context = os.environ.get("CAYU_CLOUD_CONTEXT")
    if getattr(arguments, "context", None) is None and context:
        words[:0] = ["--context", context]
    key_file = os.environ.get("CAYU_CLOUD_API_KEY_FILE")
    if getattr(arguments, "api_key_file", None) is None and key_file:
        words[:0] = ["--api-key-file", key_file]
    relied_on = [
        name for name in ("CAYU_CLOUD_API_URL", "CAYU_CLOUD_API_KEY") if os.environ.get(name)
    ]
    return ("cayu", "cloud", *words), relied_on


def _deploy_command(
    arguments: argparse.Namespace, prefix: Sequence[str] = ("cayu", "cloud")
) -> tuple[str, ...]:
    """This deploy again, for a next step that repeats it, rebuilt from its parsed options:
    only `deploy`'s own options and Cloud options, never the words as typed. Timing options
    left at their defaults are left out."""

    def option(flag: str, value: object) -> list[str]:
        # A value that could be read as an option is joined to its flag.
        text = str(value)
        return [f"{flag}={text}"] if text.startswith("-") else [flag, text]

    def given(flag: str, value: object) -> list[str]:
        return [] if value is None else option(flag, value)

    def each(flag: str, values: Sequence[object] | None) -> list[str]:
        return [item for value in values or () for item in option(flag, value)]

    switches = {
        "--no-wait": "no_wait",
        "--no-wait-live": "no_wait_live",
        "--no-promote": "no_promote",
        "--skip-deploy-check": "skip_deploy_check",
        "--paused": "paused",
        "--no-git-provenance": "no_git_provenance",
    }
    source = str(getattr(arguments, "source", "."))
    receipts = [
        f"{receipt_id}={fingerprint}"
        for receipt_id, fingerprint in getattr(arguments, "receipt", None) or ()
    ]
    return (
        *prefix,
        "deploy",
        *given("--manifest-path", getattr(arguments, "manifest", None)),
        *given("--ref", getattr(arguments, "ref", None)),
        *given("--revision", getattr(arguments, "revision", None)),
        *given("--connection", getattr(arguments, "connection", None)),
        *given("--application", getattr(arguments, "application", None)),
        *(flag for flag, name in switches.items() if getattr(arguments, name, False)),
        *([] if getattr(arguments, "retry_failed", True) else ["--no-retry-failed"]),
        *given("--evaluated-against", getattr(arguments, "evaluated_against", None)),
        *given("--expires-in-seconds", getattr(arguments, "expires_in_seconds", None)),
        *given("--snapshot-root", getattr(arguments, "snapshot_root", None)),
        *given("--brief", getattr(arguments, "brief", None)),
        *each("--requirement", getattr(arguments, "requirement", None)),
        *each("--receipt", receipts),
        *each("--acknowledge-breaking", _acknowledged_revisions(arguments)),
        *given("--session-policy", getattr(arguments, "session_policy", None)),
        *given("--session-wait-seconds", getattr(arguments, "session_wait_seconds", None)),
        *each("--acknowledge-session", getattr(arguments, "acknowledge_session", None)),
        *each("--acknowledge-dropped-change", acknowledged_changes(arguments)),
        *(
            given("--poll-seconds", arguments.poll_seconds)
            if getattr(arguments, "poll_seconds", 5.0) != 5.0
            else []
        ),
        *(
            given("--wait-seconds", arguments.wait_seconds)
            if getattr(arguments, "wait_seconds", 1800.0) != 1800.0
            else []
        ),
        # Last, after `--` when it could be read as an option.
        *(["--"] if source.startswith("-") else []),
        source,
    )


def _pull_options(
    arguments: argparse.Namespace, project: ResolvedCloudProject | RepositoryPreview
) -> tuple[str, ...]:
    """What `compound changes pull` needs to find the project directory a change's paths are
    relative to: the local directory this deploy uploads, or, for a repository, the manifest's
    directory in a checkout of it (Cloud builds that subdirectory); none for `.` or a
    repository's root."""

    if isinstance(project, RepositoryPreview):
        directory = Path(project.source.manifest_path).parent.as_posix()
    elif project.root is None:
        directory = project.manifest_path.parent.as_posix()
    else:
        directory = str(getattr(arguments, "source", "."))
    if directory == ".":
        return ()
    return ("--path", directory) if not directory.startswith("-") else (f"--path={directory}",)


def _correlation_id(operation: str) -> str:
    return f"{operation}:{secrets.token_hex(12)}"


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


# One line per `cayu cloud service` command for its --help listing; descriptions say more.
_SERVICE_HELP = {
    "check": "Run the Agent's own post-deploy check.",
    "database": "Show where the Agent's database time goes.",
    "credentials": "Show the Agent's Developer dashboard login.",
    "destroy": "Remove the Agent's services and schedules, keeping its releases.",
    "health": "Show the Agent's task, inbox and service health.",
    "logs": "Read the Agent's process output.",
    "pause": "Stop the worker and schedules; the web process keeps serving.",
    "redeploy": "Publish the selected Release again with current bindings.",
    "restart": "Restart the service on its selected Release.",
    "quarantine": "Cut the Agent off at once and keep it for review, or lift that.",
    "resume": "Start a paused worker and schedules again.",
    "sleep": "Scale the web service to zero.",
    "status": "Show the web, worker, schedule and endpoint state.",
    "wake": "Start the web service.",
}


def _application_slug(value: str) -> str:
    if not is_application_slug(value):
        raise CloudCommandError(
            "invalid_input",
            "Application must be an 8-63 character lowercase Cayu Cloud slug "
            "containing only letters, numbers, and interior hyphens.",
        )
    return value


def _validate_wait(poll_seconds: float, wait_seconds: float) -> None:
    if (
        not math.isfinite(poll_seconds)
        or not math.isfinite(wait_seconds)
        or poll_seconds <= 0
        or wait_seconds <= 0
        or poll_seconds > wait_seconds
    ):
        raise CloudApiError(
            "invalid_wait",
            "poll-seconds and wait-seconds must be positive and ordered.",
        )


def _preflight_wait(arguments: argparse.Namespace) -> None:
    _validate_wait(arguments.poll_seconds, arguments.wait_seconds)


def _preflight_deploy_wait(arguments: argparse.Namespace) -> None:
    _acknowledged_revisions(arguments)
    acknowledged_changes(arguments)
    _session_choice(arguments)
    if _requested_candidate(arguments) is not None and getattr(arguments, "paused", False):
        raise CloudCommandError(
            "invalid_input",
            "--paused pauses the Agent for the release this deploy publishes, and a "
            "--no-promote candidate publishes nothing. Pause the Agent with `cayu cloud "
            "service pause` before promoting the candidate.",
        )
    if not arguments.no_wait:
        _validate_wait(arguments.poll_seconds, arguments.wait_seconds)


def _preflight_acknowledgements(arguments: argparse.Namespace) -> None:
    _acknowledged_revisions(arguments)
    _session_choice(arguments)


def _preflight_rollback_wait(arguments: argparse.Namespace) -> None:
    _session_choice(arguments)
    if arguments.wait:
        _validate_wait(arguments.poll_seconds, arguments.wait_seconds)


def _preflight_switch_wait(arguments: argparse.Namespace) -> None:
    if arguments.wait or getattr(arguments, "wait_for", None) is not None:
        _validate_wait(arguments.poll_seconds, arguments.wait_seconds)


class _TimeoutSecondsGiven(argparse.Action):
    """`--timeout-seconds`, noting that the person chose it (`_wake_read_timeout`)."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        namespace.timeout_seconds_given = True


def _wake_read_timeout(arguments: argparse.Namespace) -> float | None:
    """How long a read Cloud may hold while it wakes Compass or Compound waits: Cloud's limit
    for that hold, or None when the person chose `--timeout-seconds`, which then bounds it."""

    if getattr(arguments, "timeout_seconds_given", False):
        return None
    return CLOUD_READ_HOLD_LIMIT_SECONDS


def _positive_finite_seconds(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite positive number") from exc
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return result


def _active_config_path() -> Path:
    configured = os.environ.get("CAYU_CLOUD_CONFIG")
    if configured:
        return Path(configured).expanduser().resolve()
    config_home = os.environ.get("XDG_CONFIG_HOME")
    root = Path(config_home).expanduser() if config_home else Path.home() / ".config"
    return root / "cayu-cloud" / "config.json"
