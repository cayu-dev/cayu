"""Authenticated client for the versioned Cayu Cloud customer API."""

from __future__ import annotations

import dataclasses
import hashlib
import ipaddress
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlencode, urlsplit

import httpx

from cayu._signed_links import signed
from cayu.cli._cloud_diagnostics import safe_text

_SAFE_OBJECT_STORE_ERROR_CODES = frozenset(
    {
        "AccessDenied",
        "AuthenticationFailed",
        "AuthorizationQueryParametersError",
        "ExpiredToken",
        "InvalidArgument",
        "InvalidRequest",
        "RequestExpired",
        "SignatureDoesNotMatch",
    }
)
# The same refusal can appear on the review or arrive while recording the decision.
CHANGE_REVIEW_REFUSALS = {
    "change_diff_binary": "The change contains binary data. Submit a text change or reject it.",
    "change_diff_encoding": "Convert the file to UTF-8 before resubmitting or reject the change.",
    "change_diff_python_encoding": (
        "Save the Python file as UTF-8 and fix its coding line before resubmitting."
    ),
    "change_diff_rendered_file_limit": (
        "The displayed file is too large. Split it into smaller changes or reject it."
    ),
    "change_diff_rendered_change_limit": (
        "The displayed change is too large. Split the files across smaller changes or reject it."
    ),
    "change_diff_too_large": "The diff exceeds the review limit. Split the change or reject it.",
    "control_approval_required": (
        "The current review fingerprint is required. Run changes show again and review "
        "the current rules before approving."
    ),
    "control_approval_stale": (
        "The rules changed after approval. Reject this change and review a fresh candidate."
    ),
    "unverified_controls_consent_required": (
        "Review the current change with changes show. If the rules are unverified, a person "
        "must review the diff with changes approve --acknowledge-unverified or in the portal."
    ),
    "full_validation_pending": "Validation is still running. Wait for it and review the change again.",
    "full_validation_refused": "Validation refused this change. Reject it and request a new one.",
    "unverified_repository_change": (
        "A repository-built Agent needs verifiable review rules. Reject this change and request "
        "one with verifiable rules."
    ),
}
_SAFE_API_ERROR_DETAILS = {
    **{(409, code): message for code, message in CHANGE_REVIEW_REFUSALS.items()},
    (403, "unverified_release_consent_required"): (
        "An API key cannot accept the risk of bypassing mandatory review. Sign in with "
        "`cayu cloud login`, inspect the target and use --acknowledge-unverified if you agree."
    ),
    (409, "unverified_release_consent_required"): (
        "The target Release could bypass mandatory review. Inspect it, then use "
        "--acknowledge-unverified on deployment promote, rollback or deployment retry if you agree. "
        "For an already selected Release, confirm it with rollback before retrying."
    ),
    (422, "agent_slug_invalid"): (
        "Agent application slugs must be 8-63 lowercase letters, digits, or interior hyphens."
    ),
    (422, "manifest_invalid"): "Cayu Cloud rejected the manifest resources.",
    (422, "invalid_cursor"): (
        "The cursor isn't one this listing returned; list again without --cursor."
    ),
    (422, "invalid_time_range"): (
        "Cayu Cloud refused the time range: give --since as a duration such as 7d or a time "
        "with its offset, such as 2026-11-19T09:00:00Z."
    ),
    (403, "organization_admin_required"): (
        "A signed-in organization administrator is required; run `cayu cloud login` "
        "(`--api-url URL` for an install other than production). An Organization API key "
        "can't act as an administrator."
    ),
    (409, "application_archived"): "The Agent is archived; it can't be deployed or changed.",
    (409, "application_revision_stale"): (
        "The Agent changed; read its revision again before archiving."
    ),
    (409, "idempotency_conflict"): (
        "The idempotency key was already used for a different request."
    ),
    (409, "operator_credentials_not_provisioned"): (
        "The Agent has no Developer dashboard credentials yet. Cayu Cloud creates them "
        "when it next publishes the Agent; deploy it again with `cayu cloud deploy`."
    ),
    (503, "organization_directory_unavailable"): (
        "Administrator access can't be confirmed right now; nothing changed. Run the same "
        "command again."
    ),
}


# Cayu Cloud's inbox refusals (`/v1/applications/{id}/inbox/...`), including the Agent's own
# conflicts it passes on with the item's current state.
_INBOX_REFUSALS = frozenset(
    {
        (403, "agent_not_yours"),
        (403, "agent_refused"),
        (403, "grant_forbidden"),
        (403, "inbox_decision_forbidden"),
        (403, "person_required"),
        (403, "preauthorization_forbidden"),
        (403, "review_refused"),
        (404, "grant_not_found"),
        (404, "item_not_found"),
        (404, "preauthorization_not_found"),
        (409, "agent_not_serving"),
        (409, "agent_sign_in_required"),
        (409, "already_settled"),
        (409, "conflict"),
        (409, "evidence_rejected"),
        (409, "expired"),
        (409, "grant_refused"),
        (409, "grants_not_served"),
        (409, "identity_refused"),
        (409, "not_settleable"),
        (409, "notice_decisions_off"),
        (409, "preauthorization_refused"),
        (409, "preauthorizations_not_served"),
        (409, "profile_changed"),
        (409, "operator_login_missing"),
        (409, "outcome_still_unknown"),
        (409, "not_reviewable"),
        (409, "review_not_served"),
        (409, "review_stale"),
        (409, "superseded"),
        (409, "unavailable"),
        (422, "decision_refused"),
        (422, "invalid_decision"),
        (422, "recover_unsupported"),
        (502, "decision_outcome_unknown"),
        (503, "agent_sign_in_unavailable"),
        (503, "agent_starting"),
        (503, "inbox_unavailable"),
        (503, "service_status_unavailable"),
        (503, "timeout"),
        (503, "unreachable"),
    }
)

# What a refusal means and how it ends, for when Cloud's own message, which says the same,
# can't be shown: a paused Compass's, and an Agent whose Cayu can't recover an inbox item.
_REFUSAL_FALLBACKS = {
    (409, "compass_paused"): (
        "This Organization turned continuous improvement off, so its Compass and every Agent's "
        "enrollment in it are paused, and an Agent can't be enrolled now; nothing about an "
        "enrollment is lost. An Organization admin brings them back as they were with "
        "`cayu cloud features enable improvement` (with `--organization` for an Organization "
        "other than the saved login's)."
    ),
    (409, "reach_paused"): (
        "The calling Agent is a built-in Agent paused with its feature, so its grants are "
        "paused too; nothing about them is lost. Each works again, as it was, once an "
        "Organization admin turns the feature on again in that Organization "
        "(`cayu cloud features enable FEATURE --organization ORGANIZATION`)."
    ),
    (422, "recover_unsupported"): (
        "The Agent refused to recover this item: its Cayu may not recover tool calls from the "
        "inbox yet. Nothing was decided; upgrade the Agent's Cayu, or dismiss the item."
    ),
}

# Cloud's documented refusals of a candidate release, whose own message names the releases.
CANDIDATE_REFUSAL_CODES = frozenset({"candidate_baseline_changed", "candidate_expired"})

# Cloud's documented refusals whose code and own message the CLI reports, filtered like a
# conflict's reason, since the message says what to fix: Compass's (`cayu cloud compass`),
# Compound's (`cayu cloud compound`),
# a schedule run's (`cayu cloud schedule run`), a settings change's (`cayu cloud
# settings`), an environment change's (`cayu cloud env set|unset` with several names), a
# source or SBOM download's (`cayu cloud deployment source|sbom`) and an inbox decision's
# (`cayu inbox` and `cayu cloud inbox`), whose structured fields (such as a refused settle's
# `item`) those commands read from `CloudApiError.body`. A registered code is a stable contract:
# it is set as `CloudApiError.code`. Any other well-formed refusal still shows its code and
# message, in the error's text only (`_unregistered_code`).
_REPORTED_API_REFUSALS = frozenset(
    {
        *_INBOX_REFUSALS,
        # An Agent sign-in for a person's own client (`cayu cloud agent call`).
        (429, "agent_sign_in_rate_limited"),
        (403, "compass_disabled"),
        (403, "developer_required"),
        (403, "key_scope_required"),
        (404, "agent_not_watched"),
        (404, "not_enrolled"),
        (404, "release_not_found"),
        (404, "schedule_not_found"),
        (409, "agent_inactive"),
        (409, "agent_not_enrollable"),
        (409, "agents_required"),
        (409, "disabled"),
        (409, "enrollment_incomplete"),
        (409, "fork_controller_conflict"),
        # `cayu cloud reach rotate`: no grant on the Agent, one whose token Cloud doesn't make,
        # an install that can't make one, or a grant that changed while it was being rotated.
        (404, "reach_not_granted"),
        (409, "fork_controller_changed"),
        (409, "reach_not_derived"),
        (409, "reach_unavailable"),
        (409, "idempotency_key_reused"),
        (409, "no_schedule"),
        (409, "no_selected_release"),
        # `cayu cloud compass enroll`: an enrollment that would let Compass run the model, or
        # a mission budget above the Organization's ceiling, whose message names the ceiling
        # and who can raise it.
        (422, "model_runs_need_a_person"),
        (422, "over_organization_ceiling"),
        # `cayu cloud organizations limits set`: an amount that isn't a ceiling.
        (422, "invalid_ceiling"),
        # `cayu cloud organizations telemetry enable` where the install runs no collector; the
        # message names the install's setting.
        (409, "telemetry_not_offered"),
        # `cayu cloud organizations tool-guards`: a guard the install's operator requires, which
        # its message names, and an exemption that isn't there.
        (409, "tool_guard_required_by_install"),
        (404, "exemption_not_found"),
        # `cayu cloud compass grants`: why Compass proposes no grant, or a decision found the
        # proposal in another status (its `proposal` is the proposal as it is now).
        (409, "compass_revision_unsupported"),
        (409, "finding_not_accepted"),
        (409, "mandatory_control"),
        (409, "no_objectives"),
        (409, "not_a_grant"),
        (409, "proposal_changed"),
        (409, "release_source_unreadable"),
        (409, "service_busy"),
        # `cayu cloud compass model-runs` and `compass probe`: an Agent not enrolled in
        # Compass, caps Cloud doesn't take, no allowance on, an agent Compass can't fork, a
        # probe request Cloud or Compass refuses, an enrollment watching several agents with
        # none named, or a Compass too old to serve probes (`_cloud_compass_probes`); a
        # disabled enrollment and a request Compass can't run are registered above.
        (409, "compass_not_enrolled"),
        (409, "cost_budget_unpriced"),
        (409, "model_runs_not_allowed"),
        (409, "model_unpriced"),
        (409, "not_forkable"),
        (409, "probes_unsupported"),
        (422, "agent_required"),
        (422, "fork_budget_above_total"),
        (422, "invalid_probe_request"),
        # `cayu cloud compass`: Compass's own refusal, which Cloud passes on with its own
        # message (`compass_refused` when Compass gave no code), Compass's answer Cloud can't
        # read, an --idempotency-key Cloud doesn't take, or an Agent that sets only one of its
        # two alias keyring values.
        (409, "compass_refused"),
        (409, "no_alias_keyring"),
        (422, "compass_refused"),
        (422, "idempotency_key_required"),
        (502, "invalid_compass_record"),
        # `cayu cloud deploy`: a source that would drop a promoted Compound change, whose
        # `changes` name each one (an API key acknowledging one gets `person_required`, above).
        (409, "drops_kept_change"),
        # `cayu cloud schedule runs`: an install whose platform can't list schedule runs.
        (501, "schedule_runs_unsupported"),
        # `cayu cloud eval run`: an evaluation service without isolated corpus runs, or an eval
        # database, on this installation.
        (409, "database_unsupported"),
        # ... or a run spend cap (--max-run-cost) it can't hold.
        (409, "run_cost_unsupported"),
        (422, "suite_kind_unsupported"),
        (503, "evaluations_unavailable"),
        # `cayu cloud service check`: why Cloud couldn't run the Agent's operator check.
        (409, "agent_not_active"),
        (409, "no_web_service"),
        (409, "operator_check_not_declared"),
        (409, "service_not_running"),
        (502, "agent_unreachable"),
        (503, "operator_credentials_unavailable"),
        # `cayu cloud cases`: why Cloud couldn't read or turn an Agent's case review on or off;
        # each message says what to do (`reach_unavailable` and `builtin_agent` are above).
        (409, "agent_quarantined"),
        (409, "case_review_changing"),
        (409, "case_review_no_release"),
        (409, "case_review_not_enabled"),
        (409, "case_review_paused"),
        (409, "case_review_refused"),
        (409, "case_review_setting_up"),
        (409, "case_review_source_too_large"),
        (409, "case_review_source_unreadable"),
        (409, "case_review_source_unsupported"),
        (422, "case_review_refused"),
        (502, "case_review_outcome_unknown"),
        (504, "case_review_outcome_unknown"),
        (503, "case_review_incompatible"),
        (503, "case_review_unavailable"),
        (503, "case_review_unconfigured"),
        # `cayu cloud cases list|show|confirm|discard`: an Agent the case service has no
        # binding for, a decision the case service or Cloud refused, a membership that no
        # longer permits review, or a proposal no longer there.
        (403, "case_review_refused"),
        (404, "case_review_not_set_up"),
        (404, "case_review_refused"),
        (422, "invalid_case_review"),
        # `cayu cloud cases write|writes`: why Compass can't write the Agent's cases now; each
        # message says what to do. `case_writes_cost_changed` carries the new `estimate`.
        (404, "compass_record_not_found"),
        (409, "case_proposals_not_granted"),
        (409, "case_review_off"),
        (409, "case_writes_admission_unavailable"),
        (409, "case_writes_cost_changed"),
        (409, "case_writes_enrollment_changed"),
        (409, "case_writes_recovery_unresolved"),
        (409, "case_writes_target_mismatch"),
        (409, "case_writes_unpriced"),
        (409, "case_writes_unsupported"),
        (409, "compass_not_watching"),
        (409, "forks_used_up"),
        (409, "model_runs_used_up"),
        (422, "invalid_case_window"),
        (503, "case_writes_running_unknown"),
        (503, "case_writes_unconfigured"),
        # `cayu cloud cases retry-writers`: the Organization's Compass serves no retry of case
        # writers yet; the message names what it serves, what is needed and who upgrades it.
        (409, "case_writer_retry_unsupported"),
        # `cayu cloud cases check-output`: the Organization's Compass predates it.
        (409, "output_cases_unsupported"),
        (504, "operator_check_timeout"),
        # `cayu cloud service status`: an Agent with no service whose next deploy starts with
        # its worker paused (`paused`, `paused_at`).
        (404, "service_not_deployed"),
        # `cayu cloud service database`: why Cloud has no database health for the Agent.
        (404, "agent_database_not_found"),
        (503, "agent_database_health_unavailable"),
        # `cayu cloud applications export|import`: why Cloud refused an export or import.
        (403, "admin_required"),
        (404, "application_not_found"),
        (404, "export_not_found"),
        (404, "import_not_found"),
        (409, "agent_data_transfer_in_progress"),
        (409, "agent_not_deployed"),
        (409, "export_not_ready"),
        (409, "target_not_stopped"),
        (503, "agent_data_transfers_unavailable"),
        # `cayu cloud database`: why Cloud refused a snapshot, its download or deletion, a
        # restore or a statement; a statement's refusal also names its `statement_id` and
        # PostgreSQL's `sqlstate`.
        (400, "read_only"),
        (400, "statement_failed"),
        (400, "statement_invalid"),
        (400, "statement_not_supported"),
        (400, "statement_timeout"),
        (409, "builtin_agent"),
        (409, "export_in_use"),
        (409, "export_not_finished"),
        (503, "agent_database_queries_unavailable"),
        (503, "agent_database_unavailable"),
        (503, "statement_not_recorded"),
        (504, "statement_timeout"),
        # `cayu cloud team set-agent-people|people`: someone chosen who isn't in the
        # Organization, or its people can't be read right now.
        (422, "person_unknown"),
        (503, "organization_people_unavailable"),
        # `cayu cloud api-keys create`: a key Cloud refused (its message says why), or an
        # --expires-at the installation doesn't set yet.
        (422, "api_key_expiry_held"),
        (422, "api_key_invalid"),
        # `cayu cloud gateway providers`: why Cloud refused a change to an own account.
        (404, "provider_not_found"),
        (409, "model_connection_exists"),
        (409, "removal_in_progress"),
        (422, "provider_not_addable"),
        (422, "provider_not_removable"),
        (422, "return_port_invalid"),
        # `cayu cloud connections`: why Cloud refused a connection or a binding.
        (404, "agent_not_found"),
        (404, "connection_not_found"),
        (404, "slot_unbound"),
        (409, "checked_by_gateway"),
        (409, "connection_bound"),
        (409, "connection_exists"),
        (422, "agent_unknown"),
        (422, "agents_required"),
        (422, "connection_unavailable"),
        (422, "connector_not_connectable"),
        (422, "connector_unavailable"),
        (422, "credential_invalid"),
        (422, "invalid_name"),
        (422, "scope_not_allowed"),
        (422, "scope_required"),
        (422, "too_many_agents"),
        # `connections add --binding`, `binding`, `requests`, `approve` and `decline`: why Cloud
        # refused who may bind a connection, or a decision on a binding that waits.
        (403, "binding_free_admin_only"),
        (404, "binding_request_not_found"),
        (409, "binding_request_changed"),
        (409, "binding_request_decided"),
        (422, "binding_not_applicable"),
        # `connections repositories` and a GitHub App's `bind --repository`: why Cloud couldn't
        # list or bind the App's repositories (or a pending connection's); each message names
        # them or the wait.
        (409, "connection_not_ready"),
        (422, "repositories_not_allowed"),
        (422, "repositories_not_installed"),
        (422, "repositories_required"),
        (422, "repositories_unavailable"),
        (422, "repository_invalid"),
        (429, "too_many_calls"),
        (502, "upstream_failed"),
        # `connections github-events enable`: why Cloud couldn't set the GitHub App's webhook;
        # each message names the address it goes to now, or GitHub's answer and the next step.
        (409, "github_webhook_in_use"),
        (422, "github_events_unavailable"),
        (422, "github_webhook_config_failed"),
        (502, "github_webhook_config_failed"),
        # `bind --resource` and `approve`: why Cloud refused a binding's resources by kind, or
        # a Slack binding's channel claims; each message names the kind, channel or Agent.
        (409, "channel_changed_since_request"),
        (409, "channel_claimed"),
        (409, "channels_unchecked"),
        (409, "resource_changed_since_request"),
        (422, "channel_archived"),
        (422, "channel_invalid"),
        (422, "channel_not_found"),
        (422, "channel_not_joined"),
        (422, "channel_private_shared"),
        (422, "channel_private_unchecked"),
        (422, "channel_refused_by_slack"),
        (422, "channel_requests_held"),
        (422, "channels_not_allowed"),
        (422, "channels_too_many"),
        (422, "channels_unavailable"),
        (422, "connection_not_ready"),
        (422, "connection_scopes"),
        (422, "private_channels_held"),
        (422, "resource_kind_unknown"),
        (422, "resources_conflict"),
        (502, "slack_unavailable"),
        # `connectors tools` and `connections run-tool`: why Cloud refused a connector package's
        # catalog or one of its tools; each message names the toolset, tool or slot.
        (404, "connection_unbound"),
        (404, "connector_unavailable"),
        (404, "tool_unavailable"),
        (409, "connector_mismatch"),
        (409, "tool_changed"),
        (502, "tool_failed"),
        (502, "tool_timed_out"),
        # `connections add|authorize`: why a sign-in that came back to the command didn't connect.
        (403, "sign_in_not_yours"),
        (404, "connection_removed"),
        (404, "sign_in_unavailable"),
        (404, "state_unknown"),
        (409, "access_denied"),
        (409, "account_changed"),
        (409, "exchange_failed"),
        (409, "state_expired"),
        (409, "state_reused"),
        (422, "invalid_request"),
        (422, "return_port_invalid"),
        # `connections connect|list|authorize|activity|remove --own`, `bind --asker` and
        # `connectors personal`: why Cloud refused a person's own connection, or a slot bound to
        # the asking person's own (also `run-tool` on one, asked by the person running it).
        (403, "asker_expired"),
        (403, "asker_invalid"),
        (403, "asker_not_member"),
        (403, "asker_required"),
        (403, "connector_personal_off"),
        (403, "own_connection_missing"),
        (403, "person_required"),
        (404, "own_connection_missing"),
        (409, "own_connection_exists"),
        (422, "connector_not_personal"),
        # `cayu cloud gateway models list|use|reset`: why Cloud refused an Agent's model.
        (409, "model_not_approved"),
        (409, "models_unavailable"),
        (422, "invalid_model"),
        (503, "models_unavailable"),
        (503, "models_unreadable"),
        # `cayu cloud features`: a feature or level Cloud doesn't have, a change made since
        # the revision read (its `revision` is the feature's now), no such Organization, a
        # feature this Cloud can't run, or Compass or Compound work the change would strand.
        (404, "builtin_feature_unknown"),
        (404, "organization_unknown"),
        (409, "builtin_feature_conflict"),
        (409, "builtin_feature_unavailable"),
        (409, "compass_busy"),
        (409, "compass_enrollments_active"),
        # ... or, with continuous improvement turned off after the Organization's own Compass
        # served, a Compass call (enrolling too) while that Compass and its enrollments are
        # paused, or a paused built-in's fetch of a grant's token. Both end when an
        # Organization admin turns the feature on again (`_REFUSAL_FALLBACKS`).
        (409, "compass_paused"),
        (409, "reach_paused"),
        (409, "compound_busy"),
        (409, "compound_missions_active"),
        (503, "compound_missions_unknown"),
        (422, "builtin_feature_level_invalid"),
        (422, "builtin_feature_level_required"),
        # `cayu cloud gateway usage month`: why Cloud has no monthly usage to send.
        (503, "billing_usage_unavailable"),
        # `cayu cloud compound obstacles`: a mission Cloud has no record of, or an Organization's
        # Compound from before it recorded obstacles.
        (404, "compound_record_not_found"),
        (409, "compound_obstacles_unsupported"),
        # `cayu cloud compound`: why Cloud refused to start, read or change a mission.
        (403, "compound_disabled"),
        (403, "unbounded_not_allowed"),
        (404, "mission_not_found"),
        (409, "approval_not_required"),
        (409, "approval_refused"),
        (409, "candidate_busy"),
        (409, "candidate_conflict"),
        (409, "change_approved"),
        (409, "change_base_mismatch"),
        (409, "change_busy"),
        (409, "change_invalid_source"),
        (409, "change_rejected"),
        (409, "change_stale"),
        (409, "command_conflict"),
        (409, "compound_refused"),
        (409, "console_busy"),
        (409, "console_diverged"),
        (409, "delivery_by_pull_request"),
        (409, "evaluation_settings_conflict"),
        (409, "mission_conflict"),
        (409, "mission_not_sealed"),
        (409, "mission_not_stoppable"),
        (409, "plan_mismatch"),
        (409, "pre_spend_approval_unavailable"),
        (409, "review_not_approving"),
        (409, "start_conflict"),
        (409, "start_outcome_unknown"),
        (409, "start_in_progress"),
        # ... a start the Organization's own Compound can't take yet (still setting up, no
        # Gateway, no evaluation grants or no run settings), a Release whose sealed eval
        # cohort is spent, or as many open missions as the host allows; or a start or plan
        # approval the Organization's Compound has no sandboxes for, because it may hold fewer
        # than a mission needs or because other missions are open on it. Cloud's message says
        # which, and the CLI words it itself only when that message can't be shown
        # (`_sandbox_limit_detail`).
        (409, "compound_setting_up"),
        (409, "sandbox_limit_below_mission"),
        (409, "sealed_cohort_spent"),
        (409, "confirmed_cases_unavailable"),
        (409, "confirmed_cases_expired"),
        (409, "confirmed_case_count_changed"),
        (422, "confirmed_cases_required"),
        (422, "confirmed_case_budget_required"),
        (422, "confirmed_case_limit_unavailable"),
        (503, "confirmed_case_capacity_unknown"),
        (503, "confirmed_cases_unavailable"),
        (409, "portable_allowance_required"),
        (503, "portable_allowance_unavailable"),
        (409, "too_many_open_missions"),
        (503, "compound_gateway_required"),
        (503, "compound_grants_required"),
        (503, "compound_run_settings_unavailable"),
        # ... or Compound's own refusal, which Cloud passes on with its own message: a request
        # Compound couldn't take as sent (`compound_refused` when Compound gave no code), or a
        # change too large to read; or a mission record Cloud itself can't take.
        (422, "change_too_large"),
        (422, "compound_refused"),
        (422, "invalid_compound_record"),
        (422, "budget_unbounded"),
        (422, "candidate_invalid"),
        (422, "cayu_runtime_unsealable"),
        (422, "dimension_not_declared"),
        (422, "evaluation_model_unreachable"),
        (422, "invalid_brief"),
        (422, "invalid_budget"),
        (422, "invalid_command"),
        (422, "invalid_cursor"),
        (422, "invalid_dimension"),
        (422, "invalid_evaluation"),
        (422, "invalid_plan"),
        (422, "invalid_reason"),
        (422, "invalid_status"),
        (422, "mission_budget_required"),
        (422, "mission_budget_too_large"),
        # ... a Release whose eval target lacks what sealing a hosted mission reads.
        (422, "mission_unsealable"),
        (422, "no_improvement_evals"),
        (502, "invalid_compound_record"),
        (503, "compound_agent_unavailable"),
        (503, "compound_unavailable"),
        (503, "gateway_key_busy"),
        (503, "gateway_key_pending"),
        (503, "gateway_key_unavailable"),
        (503, "staging_unavailable"),
        (504, "compound_outcome_unknown"),
        # `cayu cloud inbox`: why Cloud couldn't list, read or carry a decision, beyond the
        # inbox refusals above.
        (409, "agent_start_failed"),
        (422, "invalid_filter"),
        (503, "not_sent"),
        # `cayu cloud email`: why Cloud refused an address, a display name, the senders
        # list, a proposed sender or the Organization's daily cap.
        (404, "sender_proposal_not_found"),
        # ... or held mail or a message: one that isn't there, one whose sender nothing
        # proves, or one being sent at that moment.
        (404, "held_mail_not_found"),
        (404, "mail_message_not_found"),
        (409, "mail_message_sending"),
        (409, "sender_not_proven"),
        (409, "address_taken"),
        (409, "daily_cap_over_ceiling"),
        (409, "mail_not_declared"),
        (409, "mail_off"),
        (409, "senders_in_code"),
        (422, "address_invalid"),
        (422, "address_reserved"),
        (422, "display_name_invalid"),
        (422, "invalid_daily_cap"),
        (503, "agent_service_unavailable"),
        # `cayu cloud notifications emails`: a person no longer in the Organization, or an
        # install that sends no notification email or can't leave one person out of it.
        (403, "organization_membership_required"),
        (409, "notification_email_choice_unavailable"),
        (409, "notification_email_not_configured"),
        (503, "notifications_not_configured"),
        # `cayu cloud notifications groups|destinations`: why Cloud refused a group, an address
        # or a Slack channel, or couldn't reach what sends to it.
        (404, "notification_destination_not_found"),
        (404, "notification_group_not_found"),
        (409, "notification_address_invalid"),
        (409, "notification_address_suppressed"),
        (409, "notification_channel_archived"),
        (409, "notification_channel_not_found"),
        (409, "notification_channel_not_joined"),
        (409, "notification_channel_private"),
        (409, "notification_connection_not_found"),
        (409, "notification_connection_not_ready"),
        (409, "notification_connection_scopes"),
        (409, "notification_destination_changed"),
        (409, "notification_destination_exists"),
        (409, "notification_destination_for_people"),
        (409, "notification_destination_not_slack"),
        (409, "notification_destinations_full"),
        (409, "notification_group_has_destinations"),
        (409, "notification_group_name_invalid"),
        (409, "notification_groups_full"),
        (409, "notification_groups_required"),
        (409, "notification_kinds_invalid"),
        (409, "notification_refused_by_slack"),
        (409, "notification_slack_not_configured"),
        (503, "notification_slack_unavailable"),
        (503, "notifications_unavailable"),
        # A settings change's (`cayu cloud settings`): an archived Agent, or settings that
        # changed since they were read; and a source download's (`cayu cloud deployment source`).
        (409, "agent_archived"),
        (409, "settings_revision_conflict"),
        (409, "source_not_uploaded"),
        (410, "source_bundle_expired"),
        # `cayu cloud deployment sbom`: why Cloud has no SBOM to send.
        (404, "release_sbom_not_found"),
        (410, "release_sbom_removed"),
        (503, "release_sboms_unavailable"),
        (422, "environment_change_invalid"),
        (422, "invalid_setting"),
        (422, "invalid_settings"),
        (422, "log_query_invalid"),
        (422, "no_objectives"),
        (422, "release_too_large"),
        (503, "agent_domain_unknown"),
        (503, "compass_unavailable"),
        (503, "release_source_unavailable"),
        (503, "source_bundles_unavailable"),
        (504, "compass_outcome_unknown"),
        # `cayu cloud deploy OWNER/NAME`: why Cloud couldn't build the Agent from the repository;
        # the command adds the next step to each.
        (409, "application_mismatch"),
        (409, "release_exists"),
        (413, "source_too_large"),
        (422, "connection_ambiguous"),
        (422, "connection_not_available"),
        (422, "connection_required"),
        (422, "connector_not_buildable"),
        (422, "repository_not_installed"),
        (422, "source_not_found"),
        (429, "too_many_previews"),
        (504, "source_fetch_timeout"),
        # `cayu cloud console`: why Cloud refused a project's turn or deploy, or delivering it
        # as a pull request (a connection it needs again, access GitHub withdrew, a branch
        # someone else changed, a pull request not yet merged).
        (403, "credential_invalid"),
        (403, "repository_not_installed"),
        (403, "revoked"),
        (403, "scope_not_allowed"),
        (404, "revision_not_found"),
        (409, "agent_slug_unavailable"),
        (409, "agent_unlinked"),
        (409, "base_changed"),
        (409, "branch_diverged"),
        (409, "branch_not_allowed"),
        (409, "branch_protected"),
        (409, "cayu_ai_limit_reached"),
        (409, "connection_not_available"),
        (409, "connection_not_found"),
        (409, "connection_required"),
        (409, "connector_not_buildable"),
        (409, "connector_unavailable"),
        (409, "delivery_conflict"),
        (409, "no_changes"),
        (409, "no_delivery"),
        (409, "not_repository_backed"),
        (409, "project_deleted_after_publish"),
        (409, "pull_request_not_merged"),
        (409, "repository_mismatch"),
        (409, "revision_already_delivered"),
        (409, "revision_unreadable"),
        (409, "single_organization_install"),
        (413, "changes_too_large"),
        (504, "changes_timeout"),
        # `cayu cloud gateway`: the Gateway's management refusals, in its own `error` envelope;
        # each message says what to do (`_cloud_gateway`).
        (400, "lifetime_limit_required"),
        (400, "unsupported_request"),
        (401, "invalid_key"),
        (401, "unauthenticated"),
        (403, "cayu_models_not_in_plan"),
        (403, "forbidden"),
        (403, "model_not_allowed"),
        (403, "personal_key_limit"),
        (403, "personal_keys_unavailable"),
        (409, "alert_conflict"),
        (409, "delegation_conflict"),
        (409, "key_conflict"),
        (409, "key_publication_unknown"),
        (409, "no_models"),
        (409, "outcome_unknown"),
        (422, "invalid_input"),
        (503, "gateway_unavailable"),
        (503, "not_enrolled"),
        (503, "unavailable"),
        # `cayu cloud activity reader`: the reader changed since it was read, or the
        # Agent's Runtime couldn't be checked.
        (409, "activity_reader_changed"),
        (503, "reader_not_prepared"),
        (503, "runtime_contract_incompatible"),
        (503, "runtime_contract_unavailable"),
        (503, "runtime_unavailable"),
    }
)

# Cloud's answer while a sleeping Compass or Compound starts: `503` with one of these codes and
# a `Retry-After`. The call that found it starting reached nothing, and Cloud's writes to these
# products finish what an earlier attempt began when the same request comes again under the
# same idempotency key. The same `503` without `Retry-After` means the product isn't available,
# which waiting won't change.
_STARTING_PRODUCTS = {"compass_unavailable": "Compass", "compound_unavailable": "Compound"}
_STARTING_CODES = {product: code for code, product in _STARTING_PRODUCTS.items()}
# Methods that only read, so sending one again can change nothing.
_READ_METHODS = frozenset({"GET", "HEAD"})
# How long `CloudApiClient.request` keeps sending a request again while the Agent it needs
# starts, from its first send, and the longest it waits between two sends whatever
# `Retry-After` says.
DEFAULT_AGENT_START_WAIT_SECONDS = 120.0
_MAX_STARTING_WAIT_SECONDS = 30.0
# The shortest wait between two sends, whatever `Retry-After` says.
_MIN_STARTING_WAIT_SECONDS = 1
# The routes whose reads Cloud may hold while it wakes the Compass or Compound behind them,
# by the product each needs. Cloud holds a write for 10 seconds and the same last exchange,
# under the default `timeout_seconds`, which it sizes that hold by.
_WAKING_ROUTES = {"/v1/compass": "Compass", "/v1/compound": "Compound"}
# How long a read of one of `_WAKING_ROUTES` waits for Cloud's answer. Cloud holds such a
# read for its wait for the wake (40 seconds after a GET arrives) plus its timeout on the
# last exchange with the product (15 seconds), both set in its Agent router answers module,
# and keeps that sum under this: the idle timeout of a load balancer in front of its API that
# sets no longer one (an AWS ALB's default), so a client that waits this long gets Cloud's own
# answer, the read's or "starting", rather than the load balancer's. Cloud doesn't publish the
# hold, so this mirrors it.
CLOUD_READ_HOLD_LIMIT_SECONDS = 60.0
# How a read of one of `_WAKING_ROUTES` can fail before Cloud answers while it holds the read:
# the CLI's own read timeout, or something in between dropping the waiting connection.
_NO_ANSWER_WHILE_WAKING = frozenset({"read_timeout", "connection_closed", "read_failed"})

# A binary download is written in parts of this size; a refusal is read up to the limit.
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_ERROR_BODY_LIMIT = 64 * 1024


@dataclass(frozen=True)
class DownloadedFile:
    """What `CloudApiClient.download` wrote: the answer's headers, size and SHA-256."""

    headers: dict[str, str]
    size: int
    sha256: str


# Cloud's stable rejection codes are short lowercase identifiers.
_CLOUD_ERROR_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_CONFLICT_DETAIL_LIMIT = 512


def archived_agent_error() -> CloudApiError:
    """The documented refusal for an archived Agent, raised when the CLI itself sees it."""

    return CloudApiError(
        "api_request_rejected",
        _SAFE_API_ERROR_DETAILS[(409, "application_archived")],
        code="application_archived",
    )


class CloudApiError(RuntimeError):
    """Stable customer-facing API failure."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        status_code: int | None = None,
        detail: str | None = None,
        code: str | None = None,
        rejected_fields: tuple[tuple[str, str], ...] = (),
        body: dict[str, Any] | None = None,
        transport_error: str | None = None,
        request: str | None = None,
        retry_after: int | None = None,
        validation_messages: tuple[str, ...] = (),
        starting: bool = False,
        structured: bool = False,
        reported_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code
        # Cloud's stable rejection code, only when it is one of the documented safe codes.
        self.code = code
        # The server's plain-text rejection reason, when it passes the safe-text filter.
        # Callers opt in to showing it; the default message never includes it.
        self.detail = detail
        # The request fields an HTTP 422 names, as (dotted path, error type) pairs such as
        # ("body.candidate", "extra_forbidden").
        self.rejected_fields = rejected_fields
        # Cloud's structured rejection (FastAPI's `detail` object), only with a documented
        # `code`. Its other fields are Cloud's, so a caller checks each one it reads.
        self.body = body
        # For `api_unavailable`: how the request failed before Cloud answered (a name from
        # `_TRANSPORT_ERRORS`) and which request it was, as "METHOD /path" without the query.
        # Neither carries a credential or the exception's own text.
        self.transport_error = transport_error
        self.request = request
        # For an HTTP 429: the seconds Cloud's `Retry-After` says to wait, when it gives them.
        self.retry_after = retry_after
        # For an HTTP 422 validation rejection: each error's message that passes the safe-text
        # filter, such as "Value error, Give ref or revision, not both.". Callers opt in.
        self.validation_messages = validation_messages
        # Cloud's starting answer (`_STARTING_PRODUCTS`, with its `Retry-After`) was the last one:
        # the product it names is starting, so that call reached nothing behind Cloud.
        self.starting = starting
        # Cloud's answer was a structured refusal with a code of its own, registered or not:
        # a route Cloud serves refused the request, so it never reads as a missing route.
        self.structured = structured
        # The well-formed code Cloud's refusal named when this CLI doesn't register it, which
        # its text shows (`_unregistered_code`); never a stable contract like `code`.
        self.reported_code = reported_code

    @property
    def uncoded(self) -> bool:
        """Whether Cloud's refusal named no code of its own, registered or not: an older
        Cloud's, or a sentence alone such as its sign-in check's. A refusal whose code this CLI
        doesn't register still names one, so it never reads as such a bare refusal."""

        return self.code is None and self.reported_code is None


# Most specific first: httpx's timeouts are transport errors too.
_TRANSPORT_ERRORS: tuple[tuple[type[httpx.RequestError], str], ...] = (
    (httpx.ConnectTimeout, "connect_timeout"),
    (httpx.ReadTimeout, "read_timeout"),
    (httpx.WriteTimeout, "write_timeout"),
    (httpx.PoolTimeout, "pool_timeout"),
    (httpx.ConnectError, "connect_failed"),
    (httpx.RemoteProtocolError, "connection_closed"),
    (httpx.ReadError, "read_failed"),
    (httpx.WriteError, "write_failed"),
)


def _unavailable(
    exc: httpx.RequestError, request: str, *, kind: type[CloudApiError] = CloudApiError
) -> CloudApiError:
    """Cloud couldn't be reached for ``request``. The exception's own text can carry the full
    URL, so only its kind is kept."""

    transport_error = _transport_error(exc)
    return kind(
        "api_unavailable",
        f"Cayu Cloud API is unavailable ({transport_error.replace('_', ' ')} on {request}).",
        transport_error=transport_error,
        request=request,
    )


class _NoAnswerError(CloudApiError):
    """`_unavailable` for a request that failed before Cloud began its answer."""


def _transport_error(exc: httpx.RequestError) -> str:
    return next(
        (name for kind, name in _TRANSPORT_ERRORS if isinstance(exc, kind)), "request_failed"
    )


@dataclass(frozen=True, slots=True)
class CloudLogin:
    """The saved login a client acts with: its file, the person, and the Organization it acts in
    for this command (``--organization`` included)."""

    path: Path
    user_id: str
    organization_id: str


@dataclass(frozen=True)
class CloudApiClient:
    api_url: str
    api_key: str
    timeout_seconds: float = 30.0
    api_key_provider: Callable[[], str] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    # Given a key Cloud rejected with HTTP 401, return a replacement (for example a
    # refreshed login token), or the same key when none is available.
    rejected_api_key_provider: Callable[[str], str] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    # How long `request` keeps sending a request again while Cloud answers that the Compass or
    # Compound it needs is starting (`_starting_wait`), counted from its first send; 0 never
    # sends it again.
    agent_start_wait_seconds: float = DEFAULT_AGENT_START_WAIT_SECONDS
    # How long a read Cloud may hold while it wakes the Compass or Compound it needs
    # (`_WAKING_ROUTES`) waits for Cloud's answer, when that is longer than `timeout_seconds`;
    # None when the person chose the timeout (`--timeout-seconds`), which then bounds every
    # request.
    wake_read_timeout_seconds: float | None = CLOUD_READ_HOLD_LIMIT_SECONDS
    # The person's saved login, for state kept beside it (an Agent sign-in); None for a key.
    login: CloudLogin | None = field(default=None, repr=False, compare=False)
    # Given Cloud's HTTP 401 for a credential it has ended, the error to raise instead (a CLI
    # sign-in through the portal, which can't be renewed); None raises Cloud's own.
    ended_credential: Callable[[CloudApiError], Exception] | None = field(
        default=None, repr=False, compare=False
    )

    # A sign-in through the portal has no saved CloudLogin. Cloud checks the actual
    # identity again before recording a person's decision.
    portal_session: bool = False

    @property
    def signed_in_person(self) -> bool:
        return self.login is not None or self.portal_session

    def __post_init__(self) -> None:
        _check_api_url(self.api_url)
        if (
            not self.api_key
            or self.api_key != self.api_key.strip()
            or any(character.isspace() for character in self.api_key)
        ):
            raise ValueError("Cayu Cloud API key must be a non-empty canonical value.")
        if self.timeout_seconds <= 0:
            raise ValueError("API timeout must be positive.")
        if not math.isfinite(self.agent_start_wait_seconds) or self.agent_start_wait_seconds < 0:
            raise ValueError("The wait for a starting Agent must be zero or more seconds.")
        if self.wake_read_timeout_seconds is not None and not (
            math.isfinite(self.wake_read_timeout_seconds) and self.wake_read_timeout_seconds > 0
        ):
            raise ValueError("The timeout of a read that may wake an Agent must be positive.")

    def waiting_for_start_at_most(self, seconds: float) -> CloudApiClient:
        """This client, waiting at most ``seconds`` for a starting Compass or Compound: for a
        command with a deadline of its own, so the wait never runs past it."""

        bound = max(0.0, min(self.agent_start_wait_seconds, seconds))
        return dataclasses.replace(self, agent_start_wait_seconds=bound)

    def with_current_key(self) -> CloudApiClient:
        """This client fixed to the key it would send now, never renewing it: for a read abandoned
        at a deadline of its own, so no login refresh runs where nothing waits to save it."""

        return dataclasses.replace(
            self,
            api_key=self._current_api_key(),
            api_key_provider=None,
            rejected_api_key_provider=None,
        )

    @classmethod
    def from_key_file(
        cls,
        *,
        api_url: str,
        api_key_file: Path,
        timeout_seconds: float = 30.0,
        wake_read_timeout_seconds: float | None = CLOUD_READ_HOLD_LIMIT_SECONDS,
    ) -> CloudApiClient:
        try:
            api_key = api_key_file.read_text().strip()
        except OSError as exc:
            raise CloudApiError(
                "api_key_unavailable",
                "Could not read the Cayu Cloud API key file.",
            ) from exc
        return cls(
            api_url=api_url.rstrip("/"),
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            wake_read_timeout_seconds=wake_read_timeout_seconds,
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, object] | None = None,
        idempotency_key: str | None = None,
        query: Mapping[str, str | Sequence[str]] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Send the request, with ``headers`` beside its own, and answer Cloud's JSON object, or
        raise `CloudApiError`.

        While Cloud answers that the Compass or Compound the request needs is starting, the
        request is sent again after the wait Cloud names (`_starting_wait`), saying so once on
        standard error. That happens only for a read, or a write under an idempotency key.

        A read Cloud may hold while it wakes the Compass or Compound it needs waits
        `wake_read_timeout_seconds` for the answer, and one that gets none (`_no_answer_wait`)
        counts as finding the product starting: it is sent again within the same bound, and
        reported as still starting once that ends. A write that gets no answer is never sent
        again, since what it did is unknown.
        """

        started = _monotonic()
        told = False
        waking = self._waking_product(method, path)
        timeout = self.timeout_seconds
        if waking is not None and self.wake_read_timeout_seconds is not None:
            timeout = max(timeout, self.wake_read_timeout_seconds)
        while True:
            try:
                response = self._send_with_login(
                    method,
                    path,
                    payload=payload,
                    idempotency_key=idempotency_key,
                    query=query,
                    headers=headers,
                    timeout=timeout,
                    held=waking is not None,
                )
            except _NoAnswerError as exc:
                if waking is None or exc.transport_error not in _NO_ANSWER_WHILE_WAKING:
                    raise
                product, wait = waking, self._no_answer_wait(elapsed=_monotonic() - started)
                if wait is None:
                    raise self._no_answer_while_waking(
                        exc, waking, timeout=timeout, waited=_monotonic() - started
                    ) from None
            else:
                product, wait = self._starting_wait(
                    method, idempotency_key, response, elapsed=_monotonic() - started
                )
                if wait is None:
                    break
            if not told:
                told = True
                _notice(
                    f"cayu cloud: {product} is starting; sending {method} {path} again once "
                    f"it is up, for up to {self.agent_start_wait_seconds:g} seconds."
                )
            _sleep(wait)
        if not 200 <= response.status_code < 300:
            if told and product is not None:
                raise _still_starting(response, product, _monotonic() - started) from None
            rejection = _rejection(response)
            rejection.starting = product is not None
            raise self._refusal(rejection) from None
        if response.status_code == 204:
            return {}
        try:
            result = response.json()
        except (TypeError, ValueError, json.JSONDecodeError):
            raise CloudApiError(
                "api_response_invalid",
                "Cayu Cloud API returned invalid JSON.",
            ) from None
        if not isinstance(result, dict):
            raise CloudApiError(
                "api_response_invalid",
                "Cayu Cloud API returned an unsupported response.",
            )
        return result

    def _refusal(self, error: CloudApiError) -> Exception:
        """Cloud's refusal ``error``, or for a 401 what `ended_credential` makes of it."""

        if error.status_code == 401 and self.ended_credential is not None:
            return self.ended_credential(error)
        return error

    def _send_with_login(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, object] | None,
        idempotency_key: str | None,
        query: Mapping[str, str | Sequence[str]] | None,
        timeout: float,
        held: bool,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        api_key = self._current_api_key()
        response = self._send(
            method,
            path,
            api_key=api_key,
            payload=payload,
            idempotency_key=idempotency_key,
            query=query,
            headers=headers,
            timeout=timeout,
            held=held,
        )
        if response.status_code == 401 and self.rejected_api_key_provider is not None:
            # Cloud rejected the credential before acting on the request, so sending it
            # once more with a replacement is safe for every method.
            replacement = self._validated_api_key(self.rejected_api_key_provider(api_key))
            if replacement != api_key:
                response = self._send(
                    method,
                    path,
                    api_key=replacement,
                    payload=payload,
                    idempotency_key=idempotency_key,
                    query=query,
                    headers=headers,
                    timeout=timeout,
                    held=held,
                )
        return response

    def _starting_wait(
        self,
        method: str,
        idempotency_key: str | None,
        response: httpx.Response,
        *,
        elapsed: float,
    ) -> tuple[str | None, float | None]:
        """Which product Cloud answered is starting, if it did, and how long to wait before
        sending the request again, or None for no wait.

        Only Cloud's starting answer is sent again (`_STARTING_PRODUCTS`), never another
        ``503``, and only a read or a write under an idempotency key. The call that answered
        reached nothing, but a write's request may make several calls, and Cloud may have
        recorded that the write began; Cloud's Compass and Compound writes finish such a start
        when the same request comes again under the same key. A write without a key (disabling
        Compass, stopping a mission, rejecting a change, setting a mission's evaluation) is
        left to the person to send again. The wait is Cloud's ``Retry-After``, at most
        `_MAX_STARTING_WAIT_SECONDS`; an answer whose ``Retry-After`` isn't whole seconds
        within a day isn't the starting answer. Nothing is sent again once the wait would end
        past `agent_start_wait_seconds` from the first send."""

        if response.status_code != 503:
            return None, None
        structured = _structured_api_error(response)
        product = None if structured is None else _STARTING_PRODUCTS.get(structured[0])
        value = response.headers.get("Retry-After", "").strip()
        if (
            product is None
            or not value.isdigit()
            or not value.isascii()
            or int(value) > _MAX_RETRY_AFTER_SECONDS
        ):
            return None, None
        if method.upper() not in _READ_METHODS and idempotency_key is None:
            return product, None
        wait = float(min(max(int(value), _MIN_STARTING_WAIT_SECONDS), _MAX_STARTING_WAIT_SECONDS))
        if elapsed + wait > self.agent_start_wait_seconds:
            return product, None
        return product, wait

    @staticmethod
    def _waking_product(method: str, path: str) -> str | None:
        """The Compass or Compound a read of ``path`` needs, which Cloud may wake while it holds
        the read (`_WAKING_ROUTES`); None for a write or any other route."""

        if method.upper() not in _READ_METHODS:
            return None
        return next(
            (
                product
                for route, product in _WAKING_ROUTES.items()
                if path == route or path.startswith(route + "/")
            ),
            None,
        )

    def _no_answer_wait(self, *, elapsed: float) -> float | None:
        """How long to wait before sending again a read that got no answer while Cloud held it
        (`_NO_ANSWER_WHILE_WAKING`), or None once that would end past
        `agent_start_wait_seconds`. The read itself already waited for Cloud's hold, so the
        wait is the shortest one a starting answer gets."""

        wait = float(_MIN_STARTING_WAIT_SECONDS)
        return None if elapsed + wait > self.agent_start_wait_seconds else wait

    def _no_answer_while_waking(
        self, error: CloudApiError, product: str, *, timeout: float, waited: float
    ) -> CloudApiError:
        """A read that got no answer while Cloud may have been waking ``product``, reported as
        the product still starting, with Cloud's own code for that and how the read failed."""

        hint = ""
        if timeout < CLOUD_READ_HOLD_LIMIT_SECONDS:
            hint = (
                f", or raise --timeout-seconds to {CLOUD_READ_HOLD_LIMIT_SECONDS:g}, how long "
                f"Cayu Cloud may hold a read while {product} starts"
            )
        return CloudApiError(
            "agent_starting",
            f"{product} is still starting: Cayu Cloud didn't answer {error.request} "
            f"({str(error.transport_error).replace('_', ' ')}) after {math.ceil(waited)} "
            f"seconds of waiting; run the same command again in a minute{hint}.",
            code=_STARTING_CODES[product],
            transport_error=error.transport_error,
            request=error.request,
        )

    def download(
        self,
        path: str,
        destination: BinaryIO,
        *,
        max_bytes: int | None,
        accept: str = "application/gzip",
    ) -> DownloadedFile:
        """Stream a binary answer of at most ``max_bytes`` into ``destination``.

        Cloud's refusals are JSON and raise the same `CloudApiError` as `request`. The body
        is written as it arrives, so a large answer is never held in memory, and its SHA-256
        digest is computed on the way.

        With ``max_bytes`` None the answer may be of any size, and must be as long as its
        `Content-Length` says: Cloud ends one short that it can't finish. It is then asked
        for unencoded, so that the length is the content's.
        """

        api_key = self._current_api_key()
        request = f"GET {path}"
        plain = {"Accept-Encoding": "identity"} if max_bytes is None else {}
        try:
            with httpx.Client(follow_redirects=False, timeout=self.timeout_seconds) as client:
                for attempt in range(2):
                    with client.stream(
                        "GET",
                        self.api_url.rstrip("/") + path,
                        headers={
                            **plain,
                            "Accept": f"{accept}, application/json",
                            "Authorization": f"Bearer {api_key}",
                        },
                    ) as response:
                        if (
                            response.status_code == 401
                            and attempt == 0
                            and self.rejected_api_key_provider is not None
                        ):
                            replacement = self._validated_api_key(
                                self.rejected_api_key_provider(api_key)
                            )
                            if replacement != api_key:
                                api_key = replacement
                                continue
                        if not 200 <= response.status_code < 300:
                            raise self._refusal(
                                _rejection(_bounded_error_response(response))
                            ) from None
                        digest = hashlib.sha256()
                        written = 0
                        for chunk in response.iter_bytes(_DOWNLOAD_CHUNK_BYTES):
                            written += len(chunk)
                            if max_bytes is not None and written > max_bytes:
                                raise CloudApiError(
                                    "api_response_too_large",
                                    f"Cayu Cloud answered {request} with more than "
                                    f"{max_bytes} bytes.",
                                )
                            digest.update(chunk)
                            destination.write(chunk)
                        length = response.headers.get("Content-Length")
                        if max_bytes is None and length != str(written):
                            raise CloudApiError(
                                "api_response_incomplete",
                                f"Cayu Cloud answered {request} with {written} of "
                                f"{length or 'an unknown number of'} bytes; run the "
                                "command again.",
                            )
                        return DownloadedFile(
                            # httpx already gives the names in lowercase.
                            headers=dict(response.headers.items()),
                            size=written,
                            sha256=digest.hexdigest(),
                        )
        except httpx.RequestError as exc:
            raise _unavailable(exc, request) from None
        raise AssertionError("unreachable")  # pragma: no cover

    def _send(
        self,
        method: str,
        path: str,
        *,
        api_key: str,
        payload: dict[str, object] | None,
        idempotency_key: str | None,
        query: Mapping[str, str | Sequence[str]] | None,
        timeout: float,
        held: bool,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Cloud's whole answer. For a ``held`` read (`_WAKING_ROUTES`), a failure before the
        answer began raises `_NoAnswerError`, and one while its body arrived the plain
        `_unavailable`, which every other request raises for both."""

        headers = {
            **(headers or {}),
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        request = f"{method} {path}"
        # A sequence value repeats its name (`label=a=1&label=b=2`).
        url = (
            self.api_url.rstrip("/") + path + (f"?{urlencode(query, doseq=True)}" if query else "")
        )
        try:
            with httpx.Client(
                follow_redirects=False,
                timeout=timeout,
            ) as client:
                if not held:
                    return client.request(method, url, content=body, headers=headers)
                response = client.send(
                    client.build_request(method, url, content=body, headers=headers),
                    stream=True,
                )
                try:
                    response.read()
                except httpx.RequestError as exc:
                    raise _unavailable(exc, request) from None
                finally:
                    response.close()
                return response
        except httpx.RequestError as exc:
            raise _unavailable(
                exc, request, kind=_NoAnswerError if held else CloudApiError
            ) from None

    def _current_api_key(self) -> str:
        return self._validated_api_key(
            self.api_key_provider() if self.api_key_provider is not None else self.api_key
        )

    @staticmethod
    def _validated_api_key(api_key: str) -> str:
        if (
            not api_key
            or api_key != api_key.strip()
            or any(character.isspace() for character in api_key)
        ):
            raise CloudApiError(
                "api_key_unavailable",
                "Could not refresh the Cayu Cloud login.",
            )
        return api_key

    def upload_bytes(
        self,
        upload_url: str,
        content: bytes,
        *,
        content_type: str = "application/gzip",
    ) -> None:
        parsed = urlsplit(upload_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
        ):
            raise CloudApiError("source_upload_invalid", "Source upload URL is invalid.")
        if parsed.scheme == "http" and not _is_loopback(parsed.hostname):
            raise CloudApiError(
                "source_upload_invalid",
                "Source upload URL must use HTTPS outside loopback.",
            )
        response = None
        try:
            with httpx.Client(
                follow_redirects=False,
                timeout=max(self.timeout_seconds, 120.0),
            ) as client:
                request = client.build_request(
                    "PUT",
                    upload_url,
                    content=content,
                    headers={"Content-Type": content_type},
                )
                response = client.send(signed(request))
        except httpx.RequestError:
            pass
        # Raised outside the handler: the error's context would hold the signed request.
        if response is None:
            raise CloudApiError(
                "source_upload_failed",
                "Local source bundle upload failed.",
            )
        if not 200 <= response.status_code < 300:
            detail = _object_store_error(response.content)
            suffix = f": {detail.rstrip('.')}" if detail else ""
            raise CloudApiError(
                "source_upload_rejected",
                f"Local source bundle upload returned HTTP {response.status_code}{suffix}.",
                status_code=response.status_code,
            )


def _check_api_url(api_url: str) -> None:
    parsed = urlsplit(api_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("A canonical HTTP(S) Cayu Cloud API URL is required.")
    if parsed.scheme == "http" and not _is_loopback(parsed.hostname):
        raise ValueError("Cayu Cloud API URL must use HTTPS outside loopback.")


def _rejection(response: httpx.Response) -> CloudApiError:
    """The `CloudApiError` for Cloud's non-2xx answer, keeping only its documented parts."""

    structured = _structured_api_error(response)
    detail = _safe_api_error_detail(response.status_code, structured)
    code = _safe_api_error_code(response.status_code, structured)
    unregistered = _unregistered_code(code, structured)
    if unregistered is not None and structured is not None:
        detail = _reported_message(structured[1].get("message"))
        if detail is not None and _echoes_credential(response, detail):
            detail = None
    if detail is None and structured is None:
        detail = _safe_conflict_detail(response)
    suffix = f": {detail}" if detail is not None else "."
    named = "" if unregistered is None else f" ({unregistered})"
    return CloudApiError(
        "api_request_rejected",
        f"Cayu Cloud API returned HTTP {response.status_code}{named}{suffix}",
        status_code=response.status_code,
        # A documented candidate refusal's own message is its plain-text reason.
        detail=detail if code in CANDIDATE_REFUSAL_CODES else _plain_api_error_detail(response),
        code=code,
        rejected_fields=_rejected_fields(response),
        body=None if code is None or structured is None else structured[1],
        retry_after=_retry_after(response),
        validation_messages=_validation_messages(response),
        structured=structured is not None,
        reported_code=unregistered,
    )


def _still_starting(response: httpx.Response, product: str, waited: float) -> CloudApiError:
    """Cloud's starting answer once the request has been sent again for as long as it may:
    its code and fields as Cloud gave them, with a message saying how long it waited."""

    rejection = _rejection(response)
    return CloudApiError(
        rejection.category,
        f"{product} is still starting after {math.ceil(waited)} seconds of waiting; run the "
        "same command again in a minute.",
        status_code=rejection.status_code,
        detail=rejection.detail,
        code=rejection.code,
        body=rejection.body,
        retry_after=rejection.retry_after,
        starting=True,
        structured=rejection.structured,
        reported_code=rejection.reported_code,
    )


def _notice(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# The clock and the sleep the wait for a starting Agent uses.
_sleep = time.sleep
_monotonic = time.monotonic


def _retry_after(response: httpx.Response) -> int | None:
    """The whole seconds an HTTP 429's `Retry-After` asks to wait, within a day."""

    value = response.headers.get("Retry-After", "") if response.status_code == 429 else ""
    return int(value) if value.isdigit() and 0 < int(value) <= _MAX_RETRY_AFTER_SECONDS else None


_MAX_RETRY_AFTER_SECONDS = 86_400


def _bounded_error_response(response: httpx.Response) -> httpx.Response:
    """A streamed refusal's first bytes as a complete response the error helpers can read."""

    content = bytearray()
    for chunk in response.iter_bytes():
        content.extend(chunk)
        if len(content) >= _ERROR_BODY_LIMIT:
            del content[_ERROR_BODY_LIMIT:]
            break
    content_type = response.headers.get("content-type")
    try:
        request = response.request
    except RuntimeError:
        request = None
    return httpx.Response(
        response.status_code,
        headers={} if content_type is None else {"content-type": content_type},
        content=bytes(content),
        request=request,
    )


def _object_store_error(content: bytes) -> str | None:
    """Return only an allowlisted provider code, never provider-controlled detail."""

    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return None
    code = root.findtext("Code")
    if code is None:
        return None
    normalized = code.strip()
    return normalized if normalized in _SAFE_OBJECT_STORE_ERROR_CODES else None


def _structured_api_error(response: httpx.Response) -> tuple[str, dict[str, Any]] | None:
    """Cloud's structured refusal: FastAPI's `detail` object, or the Gateway's `error` one."""

    try:
        payload = response.json()
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    detail = payload.get("detail")
    if not isinstance(detail, dict):
        detail = payload.get("error")
    if not isinstance(detail, dict):
        return None
    code = detail.get("code")
    return (code, detail) if type(code) is str else None


def _safe_api_error_code(
    status_code: int, structured: tuple[str, dict[str, Any]] | None
) -> str | None:
    """Return Cloud's rejection code only when it is a documented, non-secret code."""

    if structured is None:
        return None
    code = structured[0]
    documented = (
        (status_code, code) in _SAFE_API_ERROR_DETAILS
        or (status_code, code) in _REPORTED_API_REFUSALS
        or (status_code == 409 and code in CANDIDATE_REFUSAL_CODES)
    )
    return code if documented else None


def _safe_api_error_detail(
    status_code: int, structured: tuple[str, dict[str, Any]] | None
) -> str | None:
    """Return only a versioned, non-secret customer API validation message."""

    if structured is None:
        return None
    code, detail = structured
    if status_code == 422 and code == "manifest_invalid":
        pairs = detail.get("valid_pairs")
        if (
            isinstance(pairs, list)
            and 1 <= len(pairs) <= 3
            and all(
                isinstance(pair, dict)
                and set(pair) == {"cpu_millis", "memory_mb"}
                and type(pair["cpu_millis"]) is int
                and type(pair["memory_mb"]) is int
                and pair["cpu_millis"] in {250, 500, 1000, 2000, 4000, 8000, 16000}
                and 512 <= pair["memory_mb"] <= 122880
                for pair in pairs
            )
        ):
            options = "; ".join(
                f"cpu_millis = {pair['cpu_millis']}, memory_mb = {pair['memory_mb']}"
                for pair in pairs
            )
            return "Agent resources exceed supported sizes. Valid manifest pairs: " + options + "."
    if status_code == 409 and code == "sandbox_limit_below_mission":
        return _reported_message(
            detail.get("message"), _ROOM_REFUSAL_LIMIT
        ) or _sandbox_limit_detail(detail.get("refused_by"))
    allowlisted = _SAFE_API_ERROR_DETAILS.get((status_code, code))
    if allowlisted is None and (
        (status_code, code) in _REPORTED_API_REFUSALS
        or (status_code == 409 and code in CANDIDATE_REFUSAL_CODES)
    ):
        return _reported_message(detail.get("message")) or _REFUSAL_FALLBACKS.get(
            (status_code, code)
        )
    return allowlisted


# A limit's name as Cloud gives it in a refusal's `refused_by`: a setting such as `a.b_c`.
_LIMIT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.]{0,63}")


# Cloud's `sandbox_limit_below_mission` message names each mission open on the Compound and
# ends with what to do (wait for one to end, or stop it), so it may run past
# `_CONFLICT_DETAIL_LIMIT`, which would cut exactly that ending.
_ROOM_REFUSAL_LIMIT = 2048


def _sandbox_limit_detail(refused_by: Any) -> str:
    """What `sandbox_limit_below_mission` means and who can lift it, in plain words, for when
    Cloud's own message can't be shown (missing, or refused by the filter).

    Cloud refuses a Compound start (or a plan's approval) its Organization's Compound has no
    sandboxes for: one it may never hold, or one beside the missions open on it. Its message
    says which and what to do; without it the CLI can describe only the first. Its `refused_by`
    names the limit and who changes it: an Organization admin (the Compound Agent's own
    setting) or the install's operator (the Organization's or the install's limit).
    """

    what = (
        "This Organization's Compound may hold fewer sandboxes at once than a mission needs, "
        "so the mission wasn't started. A mission needs at least 2 at once: one its builder "
        "keeps for its whole session, and one for each check or trial the builder waits on."
    )
    limit: str | None = None
    changed_by: object = None
    if isinstance(refused_by, dict):
        name = refused_by.get("limit")
        if isinstance(name, str) and _LIMIT_NAME.fullmatch(name):
            limit = name
        changed_by = refused_by.get("changed_by")
    named = "" if limit is None else f" (`{limit}`)"
    if changed_by == "organization_admin":
        lift = f"An Organization admin can raise the Compound Agent's sandbox limit{named}"
    elif changed_by == "operator":
        lift = f"Ask the install's operator to raise the sandbox limit{named}"
    else:
        lift = (
            "Raise the Organization's or the Compound Agent's sandbox limit, or ask the "
            "install's operator to"
        )
    return f"{what} {lift}, then start the mission again."


def _echoes_credential(response: httpx.Response, text: str) -> bool:
    """Whether ``text`` repeats the credential the refused request was sent with."""

    try:
        authorization = response.request.headers.get("authorization")
    except RuntimeError:
        # A response built without its request (a test's fake answer).
        return False
    credential = (authorization or "").partition(" ")[2].strip()
    return bool(credential) and credential in text


def _unregistered_code(
    code: str | None, structured: tuple[str, dict[str, Any]] | None
) -> str | None:
    """A structured refusal's own code when this CLI doesn't register it, if well formed.

    A newer Cayu Cloud refuses with codes an older CLI doesn't know. Their code and message
    are still shown, as text and filtered like a registered refusal's message, so the
    refusal stays readable; only registered codes are set as `CloudApiError.code`, the stable
    contract scripts and commands read.
    """

    if code is not None or structured is None:
        return None
    candidate = structured[0]
    return candidate if _CLOUD_ERROR_CODE.fullmatch(candidate) else None


def _reported_message(value: object, limit: int = _CONFLICT_DETAIL_LIMIT) -> str | None:
    """A refusal's message, or its first line when the whole message can't be shown.

    An Agent's refusal that Cloud passes on can run to many lines of guidance (an
    execution-profile mismatch lists every difference and next step), which the filter
    refuses as a whole. Its first line says what happened, so it is shown alone, cut back
    to whole sentences that fit, rather than leaving the caller with a bare "HTTP 409".
    """

    whole = safe_text(value, limit)
    if whole is not None or not isinstance(value, str):
        return whole
    first = value.split("\n", 1)[0].strip()
    try:
        while len(first.encode()) > limit and ". " in first:
            first = first.rsplit(". ", 1)[0] + "."
    except UnicodeError:
        return None
    return safe_text(first, limit)


def _safe_conflict_detail(response: httpx.Response) -> str | None:
    """Cloud's reason for a conflict, filtered the way deployment failure text is.

    Cloud explains a 409 (a stale application revision, a release that has not passed
    its gate, a pending lifecycle action, an idempotency or version conflict) in plain
    text. Without it the CLI can only say "HTTP 409", which leaves the caller unable to
    tell a race from a refusal.
    """

    if response.status_code != 409:
        return None
    return _plain_api_error_detail(response)


# A validation rejection names at most this many fields worth reporting.
_REJECTED_FIELD_LIMIT = 32
_REJECTED_FIELD_PART = re.compile(r"[A-Za-z0-9_]{1,64}")
_REJECTED_FIELD_TYPE = re.compile(r"[a-z][a-z_]{0,63}")


def _validation_errors(response: httpx.Response) -> list[dict[str, Any]]:
    """The first errors of an HTTP 422 validation rejection (FastAPI's `detail` list)."""

    if response.status_code != 422:
        return []
    try:
        payload = response.json()
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    errors = payload.get("detail") if isinstance(payload, dict) else None
    if not isinstance(errors, list):
        return []
    return [error for error in errors[:_REJECTED_FIELD_LIMIT] if isinstance(error, dict)]


def _rejected_fields(response: httpx.Response) -> tuple[tuple[str, str], ...]:
    """The request fields an HTTP 422 validation rejection names, with each error's type.

    Only the location and type of each error are kept, never its message or input, and only
    when every part of the location is a plain field name or index.
    """

    errors = _validation_errors(response)
    fields: list[tuple[str, str]] = []
    for error in errors:
        location, kind = error.get("loc"), error.get("type")
        if (
            not isinstance(location, list)
            or not location
            or not isinstance(kind, str)
            or _REJECTED_FIELD_TYPE.fullmatch(kind) is None
        ):
            continue
        parts = [str(part) for part in location if isinstance(part, (str, int))]
        if len(parts) == len(location) and all(
            _REJECTED_FIELD_PART.fullmatch(part) for part in parts
        ):
            fields.append((".".join(parts), kind))
    return tuple(fields)


def _validation_messages(response: httpx.Response) -> tuple[str, ...]:
    """The messages of an HTTP 422 validation rejection's errors, each bounded and filtered."""

    errors = _validation_errors(response)
    messages = (safe_text(error.get("msg"), _VALIDATION_MESSAGE_LIMIT) for error in errors)
    return tuple(message for message in messages if message is not None)


_VALIDATION_MESSAGE_LIMIT = 256


def _plain_api_error_detail(response: httpx.Response) -> str | None:
    """Return a bounded plain-text API rejection reason with no private-looking content."""

    try:
        payload = response.json()
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return safe_text(payload.get("detail"), 512)


def _is_loopback(hostname: str | None) -> bool:
    if hostname is None:
        return False
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False
