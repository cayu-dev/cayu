"""Child sandboxes brokered by Cayu Cloud, with no cloud-provider credential in the Agent.

The parts compose but each works alone:

- ``SandboxBrokerClient`` speaks the ``cayu.cloud.sandbox`` v1 wire contract.
- ``SandboxLeaseKeeper`` renews one sandbox's lease.
- ``BrokeredSandboxRunner`` is a ``Runner`` over one sandbox, with interactive processes
  where the broker offers them.
- ``BrokeredSandboxWorkspace`` is a ``RunnerWorkspace`` whose bulk copies are the sandbox's
  staged copies.
- ``report_sandbox_queue_position`` reports a queued create's place in Cloud's queue as
  environment lifecycle progress.
- ``open_brokered_sandbox`` holds one sandbox for a block of code, outside any session.
- ``BrokeredSandboxCodingEnvironmentFactory`` assembles them into per-session coding sandboxes.

See "Coding in a sandbox brokered by Cayu Cloud" in ``docs/environment-factories.md``.
"""

from cayu.sandbox_broker.client import (
    BROKER_API_URL_ENV,
    BROKER_APPLICATION_ID_ENV,
    BROKER_REQUEST_TIMEOUT_ENV,
    BROKER_TOKEN_ENV,
    SandboxAgentBrokerListener,
    SandboxAllocationFailedError,
    SandboxArchiveTooLargeError,
    SandboxBrokerClient,
    SandboxBrokerError,
    SandboxBrokerRefusedError,
    SandboxBrokerSettings,
    SandboxBrokerUnavailableError,
    SandboxBusyError,
    SandboxCapacity,
    SandboxCapacityScope,
    SandboxCommand,
    SandboxCopy,
    SandboxCopyFailedError,
    SandboxEgress,
    SandboxEgressMode,
    SandboxFailure,
    SandboxGit,
    SandboxGuarantees,
    SandboxHandoverError,
    SandboxImage,
    SandboxImageIdentity,
    SandboxKeepFreeUnsupportedError,
    SandboxLeaseLostError,
    SandboxLimitCapacity,
    SandboxMemoryTooLargeError,
    SandboxMemoryUnsupportedError,
    SandboxNotFoundError,
    SandboxNotReadyError,
    SandboxOrganizationCapacity,
    SandboxPlacesKeptFreeError,
    SandboxProvenance,
    SandboxQueueCapacity,
    SandboxQueuedRequest,
    SandboxQuotaExceededError,
    SandboxRecord,
    SandboxSignedTransfer,
    SandboxStagedCopies,
    SandboxStdinWrite,
    SandboxStdoutChunk,
    validate_egress_hosts,
    validate_git_repositories,
)
from cayu.sandbox_broker.coding import (
    BROKERED_SANDBOX_EGRESS_ENV,
    BROKERED_SANDBOX_EGRESS_HOSTS_ENV,
    BROKERED_SANDBOX_GIT_REPOSITORIES_ENV,
    BROKERED_SANDBOX_IMAGE_ENV,
    BROKERED_SANDBOX_LEASE_ENV,
    BrokeredCodingBackendOptions,
    BrokeredSandboxCodingBinding,
    BrokeredSandboxCodingEnvironmentFactory,
    BrokeredSandboxPool,
    BrokeredSandboxReuse,
)
from cayu.sandbox_broker.held import open_brokered_sandbox
from cayu.sandbox_broker.lease import SandboxLeaseKeeper
from cayu.sandbox_broker.queue import report_sandbox_queue_position
from cayu.sandbox_broker.runner import (
    BrokeredSandboxRunner,
    BrokeredSandboxWorkspace,
    sandbox_capability_claims,
)

__all__ = [
    "BROKERED_SANDBOX_EGRESS_ENV",
    "BROKERED_SANDBOX_EGRESS_HOSTS_ENV",
    "BROKERED_SANDBOX_GIT_REPOSITORIES_ENV",
    "BROKERED_SANDBOX_IMAGE_ENV",
    "BROKERED_SANDBOX_LEASE_ENV",
    "BROKER_API_URL_ENV",
    "BROKER_APPLICATION_ID_ENV",
    "BROKER_REQUEST_TIMEOUT_ENV",
    "BROKER_TOKEN_ENV",
    "BrokeredCodingBackendOptions",
    "BrokeredSandboxCodingBinding",
    "BrokeredSandboxCodingEnvironmentFactory",
    "BrokeredSandboxPool",
    "BrokeredSandboxReuse",
    "BrokeredSandboxRunner",
    "BrokeredSandboxWorkspace",
    "SandboxAgentBrokerListener",
    "SandboxAllocationFailedError",
    "SandboxArchiveTooLargeError",
    "SandboxBrokerClient",
    "SandboxBrokerError",
    "SandboxBrokerRefusedError",
    "SandboxBrokerSettings",
    "SandboxBrokerUnavailableError",
    "SandboxBusyError",
    "SandboxCapacity",
    "SandboxCapacityScope",
    "SandboxCommand",
    "SandboxCopy",
    "SandboxCopyFailedError",
    "SandboxEgress",
    "SandboxEgressMode",
    "SandboxFailure",
    "SandboxGit",
    "SandboxGuarantees",
    "SandboxHandoverError",
    "SandboxImage",
    "SandboxImageIdentity",
    "SandboxKeepFreeUnsupportedError",
    "SandboxLeaseKeeper",
    "SandboxLeaseLostError",
    "SandboxLimitCapacity",
    "SandboxMemoryTooLargeError",
    "SandboxMemoryUnsupportedError",
    "SandboxNotFoundError",
    "SandboxNotReadyError",
    "SandboxOrganizationCapacity",
    "SandboxPlacesKeptFreeError",
    "SandboxProvenance",
    "SandboxQueueCapacity",
    "SandboxQueuedRequest",
    "SandboxQuotaExceededError",
    "SandboxRecord",
    "SandboxSignedTransfer",
    "SandboxStagedCopies",
    "SandboxStdinWrite",
    "SandboxStdoutChunk",
    "open_brokered_sandbox",
    "report_sandbox_queue_position",
    "sandbox_capability_claims",
    "validate_egress_hosts",
    "validate_git_repositories",
]
