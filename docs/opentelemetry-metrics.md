# OpenTelemetry metrics

`OpenTelemetryEventSink` (`cayu[otel]`) turns a session's events into spans. Given a
meter provider, it also records counters you can alert on: tool calls, approvals,
policy blocks and limit refusals, plus GenAI token usage and model-call duration.

Metrics are off unless the application passes its own meter provider, as it passes a
tracer. The sink never uses the global meter provider and picks no exporter.

## Turn them on

```python
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

from cayu import CayuApp
from cayu.observability import OpenTelemetryEventSink

meter_provider = MeterProvider(
    metric_readers=[PeriodicExportingMetricReader(OTLPMetricExporter())]
)
app = CayuApp(event_sinks=[OpenTelemetryEventSink(meter_provider=meter_provider)])
```

The OTLP exporter comes from `opentelemetry-exporter-otlp-proto-http`, which the
application installs. It reads the standard `OTEL_EXPORTER_OTLP_*` variables, and the
SDK reads `OTEL_SERVICE_NAME`, `OTEL_RESOURCE_ATTRIBUTES` and
`OTEL_METRIC_EXPORT_INTERVAL`. To use a provider that `opentelemetry-instrument`
configured, pass `opentelemetry.metrics.get_meter_provider()`.

## From the environment

`OpenTelemetryEventSink.from_environment()` builds the sink, its tracer and its meter
provider from the standard variables, with OTLP over HTTP. It returns `None` when
`OTEL_EXPORTER_OTLP_ENDPOINT` is unset (or `OTEL_SDK_DISABLED` is `true`), so an
application can call it unconditionally:

```python
sink = OpenTelemetryEventSink.from_environment()
sinks = [] if sink is None else [sink]
app = CayuApp(event_sinks=sinks, owned_resources=sinks)
```

Projects made with `cayu new` do this in `configuration/runtime.py` and depend on
`cayu[otel]`, so setting the variables in a deployment turns export on with no code.
`OTEL_TRACES_EXPORTER=none` or `OTEL_METRICS_EXPORTER=none` turns one signal off;
another exporter or an OTLP protocol other than `http/protobuf` is refused (each
signal's own `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL` or `..._METRICS_PROTOCOL` wins over
the general one, and a signal that is off isn't checked). The providers are the sink's
own, not the global ones. `aclose()` flushes and stops them: hand the sink to the app in
`owned_resources`, as generated projects do, so a graceful stop sends the last spans and
counts.

## Metrics

| Name | Kind | Unit | Labels |
| --- | --- | --- | --- |
| `cayu.tool.calls` | counter | `{call}` | `gen_ai.agent.name`, `gen_ai.tool.name`, `cayu.tool.effect`, `cayu.tool.outcome` |
| `cayu.tool.approvals` | counter | `{approval}` | `gen_ai.agent.name`, `gen_ai.tool.name`, `cayu.approval.outcome` |
| `cayu.tool.policy_blocks` | counter | `{block}` | `gen_ai.agent.name`, `gen_ai.tool.name`, `cayu.policy.name` |
| `cayu.limit.refusals` | counter | `{refusal}` | `gen_ai.agent.name`, `cayu.limit.name` |
| `gen_ai.client.token.usage` | histogram | `{token}` | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.agent.name`, `gen_ai.token.type`, `error.type` |
| `gen_ai.client.operation.duration` | histogram | `s` | the same, without `gen_ai.token.type` |

The two `gen_ai.*` metrics follow the OpenTelemetry GenAI semantic conventions; the
duration histogram's count is the number of model calls, auxiliary ones included.

- `cayu.tool.outcome` is `completed`, `failed`, `blocked` or `denied`, one per call,
  from its terminal event. `denied` is an approval that was denied or expired.
- `cayu.tool.effect` is the tool's declared effect (`none`, `idempotent`,
  `external`), present when the call started.
- `cayu.approval.outcome` is `requested`, `approved`, `denied` or `expired`, counted
  per call that needed approval. A round with two such calls pauses once and counts
  two requests; an allowed call skipped because its round was denied isn't counted.
- `cayu.policy.name` is the name the policy gives itself under the `policy` key of
  its result metadata: `taint_aware`, `static`, `environment_scoped` or
  `parameter_constrained` for Cayu's own policies. A custom policy sets the same
  key. Without a name (or with a value that isn't shaped like one), the label is the
  source that denied the call, `tool_policy` or `command_policy`.
- `cayu.limit.name` is the run limit that stopped the session: `input_tokens`,
  `output_tokens`, `total_tokens`, `tool_calls`, `model_steps`, `elapsed_seconds`,
  `estimated_cost` (spend budgets) or `execution_deadline`. A budget set to `notify`
  doesn't stop a run and isn't counted.

Labels hold only names the application declared (agent, tool, policy, model) and
closed values. Arguments, prompts, results and people's identities never appear in a
metric, so the number of label sets is bounded by the application's own code.

## Replays

The sink is at-least-once: after a sink failure the runtime delivers an event again.
Counters use the same in-process identity cache that keeps spans from repeating, so a
replayed event counts once. The cache lives in the sink's process; a new process
starts with an empty one.
