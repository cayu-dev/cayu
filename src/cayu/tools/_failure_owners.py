"""Who has to act on each way a tool call can fail: the one table of owners.

`cayu.sessions.tool_failure_owner` reads it. A new code, block or exception is added with its
owner: ``tests/core/test_tool_failure_owner.py`` finds them in the source and fails without one.

- ``platform``: a sandbox, runner, workspace, browser worker or journal under the call failed.
- ``agent``: the call or the Agent's own code has to change: arguments the tool can't accept,
  a target the Agent was never given, a tool that broke or returned something invalid.
- ``unknown``: the evidence doesn't say, or nobody has to fix anything: a rule, a limit or a
  person stopped the call, an outside service refused it, time ran out, or something isn't
  set up and the code doesn't say whose setup it is.
"""

from __future__ import annotations

from typing import Literal, cast

ToolFailureOwner = Literal["platform", "agent", "unknown"]


def _decided(**groups: str) -> dict[str, ToolFailureOwner]:
    return {
        name: cast("ToolFailureOwner", owner)
        for owner, names in groups.items()
        for name in names.split()
    }


#: ``blocked_by`` of a call refused before it ran. A rule that refuses a call did its work,
#: and doesn't say whether the call or the rule is wrong. A call to a tool the request didn't
#: offer is the model's mistake.
BLOCK_OWNERS = _decided(
    agent="tool_exposure",
    unknown="""
        before_tool_call_hook fork_controller_allowance loop_policy mcp_catalogue_authority
        operator_stop policy_evaluation_ambiguous targeted_tool_gateway targeted_tool_native
        tool_policy_failed tool_policy_reauthorization workspace_in_use
    """,
)

#: Why a targeted tool reference was refused, when the reference itself was wrong. An expired,
#: used-up or withdrawn one was right when it was given.
WRONG_REFERENCE_REASONS = frozenset({"malformed", "unknown", "invalid_arguments"})

#: Where a result names its code: most tools use the first, the file and patch tools the others.
CODE_FIELDS = ("error", "reason", "failure_category", "category")

#: The code (see ``CODE_FIELDS``) in the structured result of a tool Cayu ships. An application's
#: tool that returns one of these codes says the same thing with it. A code Cayu also writes for a
#: stop, a limit or missing setup is ``unknown``, however often it is the platform.
CODE_OWNERS = _decided(
    platform="""
        allocation_lost artifact_write_failed cleanup_failed content_transfer_failed
        durable_command_before_manifest_invalid durable_command_journal_invalid
        durable_command_journal_unsettled durable_command_recovery_settlement_failed
        durable_journal_invalid durable_journal_reconciliation_conflict
        durable_journal_unavailable durable_runner_terminal_result_invalid
        durable_runner_terminal_unsettled malformed_browser_result malformed_runner_result
        session_store_unavailable upload_cleanup_failed upload_materialization_failed
        workspace_cleanup_deferred workspace_cleanup_uncertain
    """,
    agent="""
        absolute_path already_exists attachment_requires_single_read basis_required
        cited_entry cited_itself destination_exists evidence_required
        edit_does_not_change_text incompatible_upload_target invalid_arguments
        invalid_create_content invalid_edit_shape invalid_edit_text invalid_edits
        invalid_expected_replacements invalid_operation_shape invalid_path invalid_pattern
        invalid_revision invalid_scroll invalid_url line_exceeds_read_window
        move_chain_or_path_collision not_a_read not_shown operation_not_object overlapping_edits
        path_excluded path_too_large path_traversal protected_path replacement_count_mismatch
        request_too_large search_path_excluded search_path_protected stand_in_raised
        stand_in_result_invalid stand_in_result_too_large tool_not_registered too_many_edits
        too_many_paths unknown_element unknown_operation_fields unknown_operation_type
        unknown_visual_target visual_point_outside_viewport
    """,
    unknown="""
        absence_precondition_unsupported access_blocked access_denied actionability_failed
        aggregate_diff_too_large aggregate_output_too_large aggregate_source_too_large
        answer_too_large artifact_contains_secret artifact_mismatch artifact_missing
        artifact_oversize artifact_range_unsupported artifact_reader_range_unsupported
        artifact_redaction_page_unavailable artifact_refused artifact_size_unsupported
        artifact_store_mismatch artifact_text_encoding_unsupported artifact_unavailable
        authority_expired authorization_denied binary_file browser_crash
        browser_dependencies_unavailable browser_sandbox_unavailable browser_startup_failed
        browser_unavailable cancelled_between_operations cancelled_during_operation
        capability_refused capability_unavailable check_definition_changed
        command_acknowledgement_lost command_approval_required command_denied command_not_dispatched
        concurrent_precondition_conflict connection_failed connection_unbound
        content_type_not_allowed corroboration_refused credential_authority_invalid
        credential_authority_unavailable credential_denied credential_unavailable deadline_too_close
        dependency_inputs_changed dependency_inputs_changed_by_check dependency_inputs_unavailable
        dependency_install_changed_workspace dependency_install_failed dependency_lock_removed
        destination_conflict destination_denied destination_invalid destination_not_creatable
        destination_oversize dns_failure docker_admission_invalid docker_admission_mismatch
        docker_admission_stale docker_admission_unavailable docker_network_admission_missing
        download_failed durable_authority_unavailable durable_command_journal_argument_mismatch
        durable_command_journal_identity_mismatch durable_command_journal_unavailable
        durable_command_terminal_result_invalid durable_command_workspace_identity_mismatch
        durable_identity_contains_secret durable_journal_argument_mismatch
        durable_journal_identity_mismatch
        durable_runner_recovery_authority_unavailable durable_settlement_unavailable
        durable_terminal_unavailable evidence_unknown execution_profile_drift fetch_failed
        file_truncated
        git_command_failed git_filter_config_capture_exhausted git_filter_name_unsupported
        git_repository_outside_workspace git_status_capture_exhausted history_unavailable
        http_status image_region_attachment_too_large image_region_failed image_source_too_large
        image_source_validation_failed incompatible_browser incompatible_profile incompatible_runner
        invalid_adapter_configuration invalid_encoding invalid_tool_output
        knowledge_changed_since_approval knowledge_not_admitted knowledge_write_failed
        line_range_redaction_unavailable mail_over_limit malformed_access_evidence
        malformed_provider_response max_bytes_exhausted missing_artifact_store missing_element
        missing_environment missing_knowledge_store move_settlement_ambiguous navigation_timeout
        no_connection_client
        no_flag_store not_allowed not_current not_found operation_conflict operation_failed
        operation_not_dispatched outcome_ambiguous output_publication_incomplete outside_policy
        oversized_artifact
        oversized_page oversized_provider_response oversized_response oversized_screenshot
        oversized_snapshot overwrite_denied patch_result_bound_exceeded path_not_allowed
        policy_denied profile_checkpoint_failed proposal provider_authentication_failed
        provider_error provider_quota_exhausted provider_request_rejected provider_unavailable
        publication_limit_reached rate_limited read_failed reason_owned_by_check
        recovered_after_worker_loss recovery_authority_unavailable recovery_evidence_invalid
        redirect_denied resource_exhausted resource_scope_denied resource_scope_required
        restoration_required result_file_too_large result_publication_ceiling_exceeded
        result_too_large result_too_wide route_conflict route_failed run_time_exhausted
        runner_execution_failed runner_unavailable sandbox_network_unverified screenshot_failed
        search_cancelled search_capture_exhausted search_entry_too_large search_failed
        search_scope_exhausted search_timed_out search_unavailable secret_exposure_denied
        secret_redaction_scope_unstable secret_redaction_window_unavailable send_unconfirmed
        session_closed session_not_found shown_unknown source_contains_secret source_file_invalid
        source_file_oversize source_not_found source_not_utf8 source_revision_unavailable
        source_too_large sql_error stale_content stale_observation stale_source_revision
        stand_in_capacity stand_in_timed_out statement_timed_out
        structured_command_authority_mismatch text_page_too_small timeout too_many_calls
        too_many_flags tool_failed tool_result_too_large tool_unavailable toolchain_admission_invalid
        toolchain_admission_mismatch toolchain_admission_stale toolchain_admission_unavailable
        toolchain_executable_admission_missing toolchain_executables_unavailable
        toolchain_executables_unverified toolchain_image_drift toolchain_image_unverified
        toolchain_network_admission_missing toolchain_profile_drift transcript_unavailable
        unexpected_workspace_mutation unknown_page unknown_session unsafe_reload
        unstable_visual_observation unsupported_content unsupported_provider_response
        unsupported_semantics unsupported_visual_surface upload_too_large upstream_invalid_response
        upstream_status visual_cross_frame_refused visual_evidence_expired visual_hit_test_mismatch
        visual_mode_disabled visual_page_mismatch visual_publication_denied
        visual_target_not_actionable visual_viewport_mismatch workspace_capability_unsupported
        workspace_file_changed workspace_missing workspace_observation_incomplete
        workspace_observation_unavailable workspace_read_bound_invalid
        workspace_read_bound_unsupported workspace_recovery_capability_unavailable
        workspace_recovery_identity_mismatch workspace_runner_mismatch workspace_unavailable
    """,
)

#: ``isolated_tool_failure_code``, which only Cayu writes. The process around the tool is the
#: platform's; the tool's factory, its arguments, its result and what it prints are the Agent's.
#: A process that ended without an answer may have been stopped by either.
ISOLATED_OWNERS = _decided(
    platform="""
        child_internal_protocol_failure child_payload_secret_check_failed diagnostic_stream_failed
        diagnostic_stream_unsettled dispatch_evidence_conflict dispatch_evidence_lookup_failed
        dispatch_evidence_reconciliation_failed dispatch_settlement_conflict
        dispatch_settlement_reason_invalid dispatch_settlement_reconciliation_failed
        prior_process_cleanup_pending process_boundary_setup_failed process_cleanup_unproven
        request_construction_failed request_size_invalid request_write_failed response_read_failed
        spawn_failed supervisor_failed terminal_stream_unsettled worker_admission_failed
    """,
    agent="""
        adapter_type_invalid arguments_invalid arguments_invalid_or_too_large
        child_factory_construction_failed child_factory_identity_mismatch
        child_factory_import_failed child_factory_invalid child_invalid_result
        request_invalid_or_too_large response_too_large result_invalid result_type_invalid
        stderr_too_large stdout_too_large
    """,
    unknown="""
        child_child_exception child_environment_invalid child_exited_without_terminal_output
        child_payload_contains_secret child_signaled context_projection_invalid
        error_response_invalid hard_process_deadline_exceeded missing_terminal_output
        platform_unsupported prior_dispatch_recorded process_interrupted
        registered_execution_contract_mismatch registered_execution_contract_missing
        registered_schema_missing request_invalid response_invalid response_size_invalid
        response_type_invalid runtime_authority_mismatch runtime_authority_missing
    """,
)

#: Exception types: those of Cayu's runners, sandboxes, workspaces and MCP client, and the
#: Python ones that say a tool's code met a value it can't handle. A type that isn't here says
#: nothing: an outside service being down and a mistake in a tool can raise the same one.
#: ``ValueError`` is ``unknown`` because one that a runner, workspace, store or provider raises
#: after the tool checked its arguments keeps its operational meaning, and the event doesn't say
#: which it was. ``NotImplementedError`` is how a custom store says it lacks an operation.
EXCEPTION_OWNERS = _decided(
    platform="""
        ChildReapObservationError CommandSupervisorLost
        LambdaMicroVMAllocationRecoveryError LambdaMicroVMAllocationTerminated
        LambdaMicroVMBrowserControlError LambdaMicroVMEndpointTransientError LambdaMicroVMError
        LambdaMicroVMOwnershipUnverified LambdaMicroVMProtocolError LocalRevisionDamagedError
        RunnerClosedError SandboxBrokerUnavailableError SandboxHandoverError SandboxLeaseLostError
        SandboxNotReadyError SidecarEndpointTransientError SidecarOwnershipUnverified
        SidecarProtocolError SidecarRunnerError ToolPlaceUnsettledError WorkspaceBranchFencedError
        WorkspaceBranchPublicationError WorkspaceContentTransferError
        WorkspaceGuardOutputTruncatedError
    """,
    agent="""
        AssertionError AttributeError IndexError KeyError NameError RecursionError
        SubprocessLaunchRefused TypeError UnboundLocalError WorkspacePathExcludedError
        WorkspaceReadOffsetError ZeroDivisionError
    """,
    unknown="""
        DockerContainerOwnershipError DockerRuntimeConfigurationError E2BGuestHandoffError
        EnvironmentMaterializationError LambdaMicroVMBrowserWorkloadError
        LambdaMicroVMClientTokenConflict LambdaMicroVMEndpointThrottled
        LambdaMicroVMEndpointUnauthorized LambdaMicroVMLifecycleInProgress
        LambdaMicroVMOwnershipSuperseded LambdaMicroVMStaleOwnerEpoch LambdaMicroVMSubmissionClosed
        LocalBranchExistsError LocalRevisionNotFoundError LocalRevisionRetryError
        LocalRevisionStoreError McpCallDeadlineExceededError McpIdleTimeoutError
        McpMessageTooLargeError McpPeerClosedError McpProtocolError McpResponseTooLargeError
        McpToolsetRefreshBlocked McpToolsetUnavailable NotImplementedError RunnerExecutionError
        RunnerUnavailableError SandboxAllocationFailedError SandboxArchiveTooLargeError
        SandboxBrokerError SandboxBrokerRefusedError SandboxBusyError SandboxCopyFailedError
        SandboxKeepFreeUnsupportedError SandboxMemoryTooLargeError SandboxMemoryUnsupportedError
        SandboxNotFoundError SandboxPlacesKeptFreeError SandboxQuotaExceededError
        SandboxScriptOutputError SidecarEndpointThrottled SidecarEndpointUnauthorized
        SidecarLifecycleInProgress SidecarOwnershipSuperseded SidecarStaleOwnerEpoch ValueError
        WorkspaceBranchClosedError WorkspaceBranchOperationConflict
        WorkspaceBranchResourceExhaustedError WorkspaceCheckpointError
        WorkspaceGitEntryObservationUnsupportedError WorkspaceGitModeMismatchError
        WorkspaceMoveAmbiguousError WorkspaceMoveUnsupportedError
        WorkspacePreconditionUnsupportedError WorkspaceReferenceBindingError
        WorkspaceRevisionMismatchError WorkspaceRevisionObservationLimitExceeded
    """,
)

#: What a runner's ``diagnostic`` says was under the failure it reports: ``reason``, where a sandbox
#: that wasn't made names what stopped it, or ``errno_code``. A full disk or memory is a limit.
RUNNER_REASON_OWNERS: dict[str, ToolFailureOwner] = {
    name: owner for name, owner in EXCEPTION_OWNERS.items() if owner != "agent"
} | _decided(
    platform="guest_agent_unavailable_after_incomplete_exec",
    unknown="""
        EDQUOT ENOMEM ENOSPC admission_refused finalized guest_agent_unavailable_after_signal_9
    """,
)

#: ``diagnostic.error_type``, the exception a runner raised. Python's own mean something else here
#: than in a tool: a mistake or a lost connection is the runner's. A command that can't start as it
#: is, a refused timeout and what a sandbox service's client raises needn't be. A type that isn't
#: here is ``unknown``, as is ``Exception``: one that the runner's boundary doesn't name.
RUNNER_ERROR_OWNERS = RUNNER_REASON_OWNERS | _decided(
    platform="""
        ChildReapObservationError CommandSupervisorLost
        AssertionError AttributeError BlockingIOError BrokenPipeError ChildProcessError
        ConnectionAbortedError ConnectionError ConnectionRefusedError ConnectionResetError
        IndexError InterruptedError KeyError NameError OSError ProcessLookupError RecursionError
        RunnerUnavailableError TypeError UnboundLocalError ZeroDivisionError
    """,
    agent="SubprocessLaunchRefused",
    unknown="""
        AuthenticationException BuildException CommandExitException FileNotFoundException
        FileUploadException GitAuthException GitUpstreamException InvalidArgumentException
        NotEnoughSpaceException NotFoundException PathNotFoundError RateLimitException
        SandboxException SandboxNotFoundException TemplateException TimeoutException
        UnexpectedStatus VolumeException WorkspacePathExcludedError WorkspaceReadOffsetError
    """,
)
