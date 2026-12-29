"""Process-local quarantine for workspace mutations with uncertain settlement."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from cayu._exception_groups import exception_tree_contains, rebuild_exception_group
from cayu._task_wait import CapturedAwaitableOutcome

_BASE_EXCEPTION_ARGS_DESCRIPTOR = BaseException.__dict__["args"]
_MAX_PROCESS_SIGNAL_ARGS = 4


class WorkspaceMutationSettlementError(RuntimeError):
    """The runtime cannot prove that an invocation mutation has stopped."""


def workspace_mutation_task_settlement_probe(
    task: asyncio.Future[Any],
) -> Callable[[], Awaitable[bool]]:
    """Retain one exact task until shared-resource reuse can prove quiescence."""

    if not isinstance(task, asyncio.Future):
        raise TypeError("Workspace mutation settlement task must be an asyncio Future.")

    process_signal_delivered = False

    async def settle() -> bool:
        nonlocal process_signal_delivered
        current_task = asyncio.current_task()
        cancellation_requests = 0 if current_task is None else current_task.cancelling()
        if not task.done() and task.get_loop() is not asyncio.get_running_loop():
            return False
        if not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if current_task is not None and current_task.cancelling() > cancellation_requests:
                    raise
                if task.cancelled():
                    # A cancelled coroutine is not positive evidence that an
                    # opaque observer's thread, executor, subprocess, or remote
                    # request stopped. Keep the environment quarantined.
                    return False
                raise
            except BaseException as exc:
                if not task.done():
                    raise
                process_signal = detached_workspace_mutation_process_signal(exc)
                if process_signal is not None:
                    if process_signal_delivered:
                        return True
                    process_signal_delivered = True
                    raise process_signal from None
        if not task.done() or task.cancelled():
            return False
        try:
            result = task.result()
        except BaseException as exc:
            process_signal = detached_workspace_mutation_process_signal(exc)
            if process_signal is not None:
                if process_signal_delivered:
                    return True
                process_signal_delivered = True
                raise process_signal from None
            return not isinstance(exc, asyncio.CancelledError)
        if type(result) is CapturedAwaitableOutcome:
            captured_error = result.error
            process_signal = detached_workspace_mutation_process_signal(captured_error)
            if process_signal is not None:
                if process_signal_delivered:
                    return True
                process_signal_delivered = True
                raise process_signal from None
            if captured_error is not None and exception_tree_contains(
                captured_error,
                asyncio.CancelledError,
            ):
                return False
        return True

    return settle


@dataclass(frozen=True, slots=True)
class _SettlementProbeOutcome:
    settled: bool
    process_signal: BaseException | None = None


@dataclass(eq=False, slots=True)
class _SettlementProbeOwner:
    scope: object
    probe: Callable[[], Awaitable[bool]]
    task: asyncio.Task[_SettlementProbeOutcome] | None = None
    active_waiters: int = 0
    process_signal_claimed: bool = False
    retired: bool = False


class WorkspaceMutationProcessFence:
    """Retain every mutation uncertainty affecting one environment registration."""

    def __init__(
        self,
        *,
        _root: WorkspaceMutationProcessFence | None = None,
    ) -> None:
        if _root is None:
            self._root = self
            self._owners: list[_SettlementProbeOwner] = []
        else:
            self._root = _root._root
            self._owners = []
        self._scope = object()

    def child_fence(self) -> WorkspaceMutationProcessFence:
        """Return one concrete factory environment's settlement scope."""

        return WorkspaceMutationProcessFence(_root=self._root)

    def fail_closed(
        self,
        settlement_probe: Callable[[], Awaitable[bool]],
    ) -> None:
        """Quarantine this scope until every uncertain mutation proves quiescence."""

        if not callable(settlement_probe):
            raise TypeError("Workspace mutation settlement probe must be callable.")
        self._root._owners.append(
            _SettlementProbeOwner(
                scope=self._scope,
                probe=settlement_probe,
            )
        )

    def retain_final_observer(self, task: asyncio.Future[Any]) -> None:
        """Let the exact observer prove settlement even when its app stays idle."""
        owner = _SettlementProbeOwner(
            scope=self._scope, probe=workspace_mutation_task_settlement_probe(task)
        )
        owners = self._root._owners
        owners.append(owner)

        def finished(observed: asyncio.Future[Any]) -> None:
            if observed.cancelled() or observed.exception() is not None or owner not in owners:
                return
            outcome = observed.result()
            if type(outcome) is not CapturedAwaitableOutcome:
                return
            # A cancelled observer can leave opaque work running. A process
            # signal still belongs to the waiter that joins the probe.
            if outcome.error is not None and exception_tree_contains(
                outcome.error,
                (asyncio.CancelledError, GeneratorExit, KeyboardInterrupt, SystemExit),
            ):
                return
            owners.remove(owner)

        task.add_done_callback(finished)

    def has_uncertain_mutations(self) -> bool:
        """Whether this scope still holds a mutation that has not proved quiescence."""

        return bool(self._selected_owners())

    def retire_scope(self) -> int:
        """Lift this child scope's quarantine once its environment is gone for good.

        Only a child fence's scope can be retired: the caller must hold positive
        evidence that every mutation fenced for that one environment can no
        longer change anything, for example because the sandbox it ran in was
        destroyed. Waiters joined on a retired settlement probe stop waiting for
        it. The fenced tasks themselves are left alone. Returns how many
        uncertain mutations were retired.
        """

        if self is self._root:
            raise RuntimeError("Only a child workspace mutation fence scope can be retired.")
        owners = self._root._owners
        retired = self._selected_owners()
        for owner in retired:
            owners.remove(owner)
            owner.retired = True
            task = owner.task
            if task is not None and not task.done():
                # The probe shields the fenced task, so cancelling it only
                # releases the waiters joined on this probe generation.
                task.get_loop().call_soon_threadsafe(task.cancel)
        return len(retired)

    async def wait_until_available(self) -> None:
        """Wait for retained positive evidence before admitting environment reuse."""

        while True:
            owners = self._selected_owners()
            if not owners:
                return
            current_loop = asyncio.get_running_loop()
            joined: list[tuple[_SettlementProbeOwner, asyncio.Task[_SettlementProbeOutcome]]] = []
            blocked_by_owned_outcome = False

            for owner in owners:
                task = owner.task
                if task is not None and not task.done() and task.get_loop() is not current_loop:
                    blocked_by_owned_outcome = True
                    continue
                if task is not None and task.done():
                    outcome = _settlement_probe_task_outcome(task)
                    if self._accept_probe_outcome(owner, task, outcome):
                        continue
                    if outcome.process_signal is not None:
                        if owner.process_signal_claimed:
                            if owner.active_waiters > 0:
                                # The waiter that claimed this generation still
                                # owns delivery of its process-control outcome.
                                blocked_by_owned_outcome = True
                                continue
                            self._retire_claimed_process_signal(owner, task)
                            continue
                        # A prior waiter can abandon before the retained probe
                        # finishes. Join the completed generation so this next
                        # waiter, rather than a replacement probe, receives the
                        # late process-control outcome exactly once.
                        owner.active_waiters += 1
                        joined.append((owner, task))
                        continue
                    if owner.active_waiters > 0:
                        # Another waiter already owns delivery of this exact
                        # completed generation. A later caller must not steal
                        # or duplicate its process-control outcome.
                        blocked_by_owned_outcome = True
                        continue
                    owner.task = None
                    owner.process_signal_claimed = False
                    task = None
                if task is None:
                    task = asyncio.create_task(
                        _run_settlement_probe(owner.probe),
                        name="cayu-workspace-mutation-settlement-probe",
                    )
                    owner.task = task
                    owner.process_signal_claimed = False
                owner.active_waiters += 1
                joined.append((owner, task))

            if blocked_by_owned_outcome:
                for owner, _task in joined:
                    owner.active_waiters -= 1
                raise _workspace_mutation_quarantine_error() from None
            if not joined:
                continue

            try:
                try:
                    outcomes = await asyncio.shield(
                        asyncio.gather(*(task for _owner, task in joined))
                    )
                except asyncio.CancelledError:
                    current_task = asyncio.current_task()
                    if (current_task is None or current_task.cancelling() == 0) and any(
                        owner.retired for owner, _task in joined
                    ):
                        # retire_scope() cancelled a probe this waiter joined; rejoin
                        # whatever is still fenced.
                        continue
                    raise
                except Exception:
                    raise _workspace_mutation_quarantine_error() from None
                except BaseException:
                    # Probe-owned failures are captured inside
                    # _SettlementProbeOutcome. A control signal escaping this
                    # await therefore belongs to the supervising waiter and
                    # must remain authoritative while the same probe stays
                    # retained for a later join.
                    raise

                process_signals: list[BaseException] = []
                concurrent_failures: list[Exception] = []
                for (owner, task), outcome in zip(joined, outcomes, strict=True):
                    if self._accept_probe_outcome(owner, task, outcome):
                        continue
                    if outcome.process_signal is None:
                        concurrent_failures.append(_workspace_mutation_probe_failure())
                        continue
                    if owner.task is task and not owner.process_signal_claimed:
                        owner.process_signal_claimed = True
                        process_signals.append(
                            detached_workspace_mutation_process_signal(outcome.process_signal)
                            or _workspace_mutation_probe_failure()
                        )
                    else:
                        concurrent_failures.append(_workspace_mutation_probe_failure())

                if process_signals:
                    failures = [*process_signals, *concurrent_failures]
                    if len(failures) == 1:
                        raise process_signals[0] from None
                    raise BaseExceptionGroup(
                        "Workspace mutation settlement carried process-control failures.",
                        failures,
                    ) from None
                if concurrent_failures:
                    raise _workspace_mutation_quarantine_error() from None
            finally:
                for owner, _task in joined:
                    owner.active_waiters -= 1

    def require_available_nowait(self) -> None:
        """Reject unsafe finalization without waiting inside terminal cleanup."""

        for owner in self._selected_owners():
            task = owner.task
            if task is None or not task.done():
                raise _workspace_mutation_quarantine_error() from None
            outcome = _settlement_probe_task_outcome(task)
            if (
                outcome.process_signal is not None
                and owner.process_signal_claimed
                and owner.active_waiters == 0
            ):
                self._retire_claimed_process_signal(owner, task)
                continue
            if not self._accept_probe_outcome(owner, task, outcome):
                raise _workspace_mutation_quarantine_error() from None

    def _selected_owners(self) -> tuple[_SettlementProbeOwner, ...]:
        owners = self._root._owners
        if self is self._root:
            return tuple(owners)
        return tuple(owner for owner in owners if owner.scope is self._scope)

    def _accept_probe_outcome(
        self,
        owner: _SettlementProbeOwner,
        task: asyncio.Task[_SettlementProbeOutcome],
        outcome: _SettlementProbeOutcome,
    ) -> bool:
        if owner.retired:
            return True
        owners = self._root._owners
        if owner not in owners:
            return outcome.settled
        if owner.task is not task or not outcome.settled:
            return False
        owners.remove(owner)
        owner.task = None
        return True

    def _retire_claimed_process_signal(
        self,
        owner: _SettlementProbeOwner,
        task: asyncio.Task[_SettlementProbeOutcome],
    ) -> None:
        """Retire one generation only after its signal was authoritatively delivered."""

        owners = self._root._owners
        if (
            owner in owners
            and owner.task is task
            and task.done()
            and owner.process_signal_claimed
            and owner.active_waiters == 0
        ):
            owners.remove(owner)
            owner.task = None


async def _run_settlement_probe(
    probe: Callable[[], Awaitable[bool]],
) -> _SettlementProbeOutcome:
    try:
        settled = await probe()
    except BaseException as exc:
        return _SettlementProbeOutcome(
            settled=False,
            process_signal=detached_workspace_mutation_process_signal(exc),
        )
    finally:
        del probe
    return _SettlementProbeOutcome(settled=settled is True)


def _settlement_probe_task_outcome(
    task: asyncio.Task[_SettlementProbeOutcome],
) -> _SettlementProbeOutcome:
    if task.cancelled():
        return _SettlementProbeOutcome(settled=False)
    try:
        outcome = task.result()
    except BaseException as exc:
        return _SettlementProbeOutcome(
            settled=False,
            process_signal=detached_workspace_mutation_process_signal(exc),
        )
    return outcome if type(outcome) is _SettlementProbeOutcome else _SettlementProbeOutcome(False)


def detached_workspace_mutation_process_signal(
    error: BaseException,
) -> BaseException | None:
    """Detach one extension-owned process signal from unsafe diagnostics."""

    if not exception_tree_contains(error, (GeneratorExit, KeyboardInterrupt, SystemExit)):
        return None
    if isinstance(error, BaseExceptionGroup):
        return rebuild_exception_group(
            error,
            group_message=("Workspace mutation settlement carried process-control failures."),
            leaf_mapper=_detached_process_signal_leaf,
            invalid_leaf_factory=lambda: RuntimeError(
                "Workspace mutation settlement probe failed concurrently."
            ),
        )
    return _detached_process_signal_leaf(error)


def _detached_process_signal_leaf(error: BaseException) -> BaseException:
    if isinstance(error, GeneratorExit):
        return GeneratorExit(*(_safe_process_signal_args(error) or ()))
    if isinstance(error, KeyboardInterrupt):
        return KeyboardInterrupt(*(_safe_process_signal_args(error) or ()))
    if isinstance(error, SystemExit):
        args = _safe_process_signal_args(error)
        # Unsafe extension-owned exit values must not cross the boundary, but
        # converting a non-empty SystemExit into code None would incorrectly
        # turn failure into a successful process exit.
        return SystemExit(*(args if args is not None else (1,)))
    return RuntimeError("Workspace mutation settlement probe failed concurrently.")


def _safe_process_signal_args(error: BaseException) -> tuple[object, ...] | None:
    try:
        args = _BASE_EXCEPTION_ARGS_DESCRIPTOR.__get__(error, BaseException)
    except BaseException:
        return None
    if type(args) is not tuple or len(args) > _MAX_PROCESS_SIGNAL_ARGS:
        return None
    if not all(value is None or type(value) in {bool, int, float} for value in args):
        return None
    return args


def _workspace_mutation_quarantine_error() -> WorkspaceMutationSettlementError:
    return WorkspaceMutationSettlementError("Workspace mutation settlement could not be proven.")


def _workspace_mutation_probe_failure() -> RuntimeError:
    return RuntimeError("Workspace mutation settlement probe failed concurrently.")


__all__ = [
    "WorkspaceMutationProcessFence",
    "WorkspaceMutationSettlementError",
    "detached_workspace_mutation_process_signal",
    "workspace_mutation_task_settlement_probe",
]
