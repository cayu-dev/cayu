"""Bound the workspace saves that one environment drain retries."""


class WorkspaceSaveRetries:
    """Which retained owners already failed another save since this was created."""

    def __init__(self, owners):
        # Keep each owner alive with its count, so its identity cannot be reused.
        self._before = {id(owner): (owner, owner.finalize_retry_failures) for owner in owners}

    def failed(self, owner):
        _, before = self._before.get(id(owner), (owner, 0))
        return owner.finalize_retry_failures > before and owner.cleanup_requires_finalize_retry

    def only_failed_remain(self, owners):
        """Whether every owner is idle after a failed save. A running save is not idle."""
        return bool(owners) and all(
            owner.cleanup_ready_for_retry
            and owner.cleanup_settlement_task is None
            and self.failed(owner)
            for owner in owners
        )
