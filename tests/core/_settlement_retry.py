"""Retry a retained task settlement for as long as its store needs."""

import asyncio
from typing import Any

from cayu.tasks import TaskExecutionSettlementPending, TaskGroupInvocationSettlementPending


async def retry_until_settled(settlement: Any) -> Any:
    """What the settlement returns once it is done.

    One ``retry()`` watches the store for a second and then says that the settlement is still
    pending. On a busy machine a healthy write takes longer, so this joins the same write again.
    A write that failed is raised at once. The time limit only ends a test whose store never
    answers.
    """

    async with asyncio.timeout(60):
        while True:
            try:
                return await settlement.retry()
            except (TaskExecutionSettlementPending, TaskGroupInvocationSettlementPending) as error:
                assert error.settlement is settlement
                if settlement._operation is None:
                    raise
                await asyncio.sleep(0.01)
