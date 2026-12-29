"""An invalid native result doesn't finish a task's turn at the external wait."""

import asyncio

import pytest
from tests.core.test_external_wait_hosting import WORKER, _reserve
from tests.core.test_external_waits_in_tasks import _JOB, _session_id, _WorkerDied
from tests.core.test_external_waits_in_tasks_edges import _die, _expire, _generic
from tests.core.test_external_waits_in_tasks_recovery import _job_with, hosted

from cayu import EventType
from cayu.context import StructuredOutputSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.tasks import TaskCreate


@pytest.mark.parametrize("native", [True, False])
def test_expired_worker_recovery_hands_back_unfinished_result(
    tmp_path, request, monkeypatch, native
):
    async def scenario():
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.text_delta(text),
                    ModelStreamEvent.completed(
                        {"finish_reason": "stop", "end_turn": native or text != "{}"}
                    ),
                ]
                for text in ["{}", '{"answer":"done"}']
            ],
            supports_native_structured_output=True,
        )
        spec = StructuredOutputSpec(
            strategy="native",
            json_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            },
        )
        async with hosted("sqlite", tmp_path, request, provider=provider) as (
            clock,
            app,
            hosting,
            scope,
            _,
        ):
            job = "job-needs-repair"
            correlation, registration = await _reserve(hosting, scope, key=job)
            await hosting.register(registration, context=WORKER)
            await app.task_store.create_task(TaskCreate(task_id=job, type=_JOB))
            publish = _ExternalExecutionToWait.publish_structured_event

            async def lost_after_validation(self, invocation, writer, event):
                persisted = await publish(self, invocation, writer, event)
                if persisted.type == EventType.STRUCTURED_OUTPUT_FAILED:
                    raise _WorkerDied
                return persisted

            with monkeypatch.context() as patch:
                patch.setattr(
                    _ExternalExecutionToWait, "publish_structured_event", lost_after_validation
                )
                if not native:
                    target = provider.preflight_model_target

                    def lost_before_next_step(*, model):
                        if provider.requests:
                            raise _WorkerDied
                        return target(model=model)

                    patch.setattr(provider, "preflight_model_target", lost_before_next_step)
                await _die(
                    app,
                    _job_with(hosting, registration, structured_output=spec if native else None),
                )
            assert len(provider.requests) == 1
            await _expire("sqlite", clock)
            # The recovered-task handler only records the handoff; it doesn't call the model.
            returned = await _generic(app)
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            events = await app.session_store.load_events(_session_id(job))
            steps = [e.payload["step"] for e in events if e.type == EventType.MODEL_STARTED]
            assert steps == [1], (steps, returned, wait.outcome)
            assert len(provider.requests) == 1
            assert returned == [job]
            assert wait.outcome.kind == "cancelled"

    asyncio.run(scenario())
