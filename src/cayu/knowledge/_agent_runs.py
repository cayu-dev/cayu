"""One agent run that a knowledge component starts and waits for: a recheck, or a question
of the maintenance pipeline. The run is held under its cap while it lasts, interrupted when
its caller stops waiting, and closed when it pauses for a person, since nobody will answer."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine, Iterable
from typing import TYPE_CHECKING, Any

from cayu._validation import require_clean_nonblank
from cayu.knowledge._recheck_caps import KnowledgeRecheckCaps
from cayu.sessions.records import SessionStatus

if TYPE_CHECKING:
    from cayu.sessions.outcomes import RunOutcome


def require_run_app(app: Any, *, cap: object, cap_pricing: object) -> None:
    """Refuse an ``app`` that can't run what a knowledge component asks an agent, and a
    ``cap_pricing`` that prices nothing."""

    for name in ("run", "interrupt_session", "close_session"):
        if not callable(getattr(app, name, None)):
            raise TypeError(f"app must provide {name}, as CayuApp does.")
    if not isinstance(getattr(app, "knowledge_recheck_caps", None), KnowledgeRecheckCaps):
        raise TypeError("app must provide knowledge_recheck_caps, as CayuApp does.")
    if cap_pricing is not None and not callable(cap_pricing):
        raise TypeError("cap_pricing must be callable or None.")
    if cap_pricing is not None and cap is None:
        raise ValueError("cap_pricing prices the cap; give a cap.")


def run_label_keys(app: Any, pinned_label_keys: Iterable[str] | None) -> tuple[str, ...]:
    """The label keys a run carries the entries' own values for: those the application pins
    knowledge to by session, and ``pinned_label_keys``."""

    if isinstance(pinned_label_keys, str):
        raise TypeError("pinned_label_keys takes a collection of label keys.")
    scope = getattr(app, "knowledge_access_scope", None)
    return tuple(
        dict.fromkeys(
            (
                *(() if scope is None else scope.session_label_keys),
                *(
                    require_clean_nonblank(key, "pinned_label_keys")
                    for key in pinned_label_keys or ()
                ),
            )
        )
    )


async def run_while_waited_for(
    app: Any,
    run: Callable[[], Coroutine[Any, Any, RunOutcome]],
    *,
    session_id: str,
    release: Callable[[], None],
    what: str,
    source: str,
    log: logging.Logger,
) -> RunOutcome:
    """Await ``run()``. When the caller stops waiting, the run is interrupted, as a
    subagent's is when its parent is, and the cancellation goes on. ``release`` is called
    once the run has ended, so the release of its step in flight is under its cap too.
    ``session_id`` names the run's session."""

    from cayu.tools.subagents import SUBAGENT_CANCEL_CLEANUP_TIMEOUT_S, _interrupt_child_session

    try:
        child = asyncio.create_task(run())
    except BaseException:
        release()
        raise
    child.add_done_callback(lambda _: release())
    try:
        return await asyncio.shield(child)
    except asyncio.CancelledError:
        try:
            async with asyncio.timeout(SUBAGENT_CANCEL_CLEANUP_TIMEOUT_S):
                await _interrupt_child_session(
                    runtime=app,
                    child_session_id=session_id,
                    child_task=child,
                    reason=f"{what} stopped before it finished.",
                    source=source,
                )
        except Exception as error:
            log.warning(
                "%s: couldn't interrupt session %s: %s", what, session_id, type(error).__name__
            )
        finally:
            if not child.done():
                child.cancel()
        raise


def why_unanswered(outcome: RunOutcome) -> str:
    """Why a run gave no answer, in a few words for a log."""

    interruption = outcome.interruption
    if outcome.error is not None:
        return outcome.error
    if interruption is None:
        return "no answer"
    return interruption.kind if interruption.limit is None else f"limit {interruption.limit}"


async def close_if_paused(
    app: Any, session_id: str, outcome: RunOutcome, *, what: str, log: logging.Logger
) -> None:
    """Close a run that paused for an approval, an answer or a recovery decision: nobody
    will give it, so it isn't left in someone's inbox. A limit stop stays as it ended, with
    the limit it reached."""

    interruption = outcome.interruption
    if (
        outcome.status is not SessionStatus.INTERRUPTED
        or interruption is None
        or interruption.kind in {"limit", "operator"}
    ):
        return
    try:
        await app.close_session(session_id, reason=f"{what} doesn't wait for a person.")
    except asyncio.CancelledError:
        raise
    except Exception as error:
        log.warning("%s: couldn't close session %s: %s", what, session_id, type(error).__name__)
