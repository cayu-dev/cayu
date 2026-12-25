# Common-root budget bindings

Common-root budget admission lets an application bind model and auxiliary
inference work to one trusted accounting authority. It is opt-in: configure a
`budget_binding_receiver` on `CayuApp` and set
`enable_common_root_budget_binding=True`.

The receiver is the authority boundary. It must register or resolve an
immutable `BudgetBinding`; caller-supplied IDs, digests, limits, and allowance
values are not authority. A binding is registered by `binding_id` and its full
authority digest. Repeating the exact authority is idempotent; changing any
authority field conflicts before reservation or provider dispatch.

`allowance` is a positive durable integer and means the maximum number of
atomically admitted model or auxiliary dispatches for that binding. Each
operation consumes one allowance unit in the same durable transaction as its
multi-ceiling reservation. Replay of the same operation identity is
idempotent; a new operation is refused once the allowance is exhausted.
Values are bounded by Cayu's durable signed-integer limit.

A binding may name a `provider_name`, `model` and `environment_name`; a dispatch
with any other is refused. The provider and model don't apply to the steps with
which the runtime itself raises a tool call: the two steps of
`CayuApp.propose_tool_call` and those of `CayuToolBridge`. They run no model and
reserve and settle at zero, but each still takes one allowance unit, and a
pinned environment still applies to them. The runtime recognizes them by its own
provider classes, never by a name or billing identity an application can set.

The binding's root and ancestor causal ceilings must each have reservations.
All ceilings are admitted atomically.

Memory, SQLite, and PostgreSQL budget ledgers support registration and
allowance consumption. SQLite and PostgreSQL persist both the registration and
operation-consumption identities, so restart and competing workers preserve
the same authority and exhaustion decisions.

Cancellation, timeout, publication failure, and recovery retain reservation
ownership until settlement or explicit cleanup. Cancellation is not treated as
proof that an opaque provider stopped; unresolved work remains fenced and does
not receive a fresh allowance through replay.

This capability is intended for trusted application/runtime receivers. It does
not make arbitrary tool or service adapters common-root qualified.

## External tools

By default, every tool with `ToolEffect.EXTERNAL` is refused before dispatch
while common-root binding is enabled, because its downstream work cannot provide
the required qualified accounting evidence. The built-in `write_file` and
`run_command` are such tools. The refusal goes by a tool's declared effect and is
not a read-only workspace policy: an idempotent tool can still write files.

An application that accepts this gap sets
`CayuApp(..., allow_unaccounted_external_tools=True)`. External tools then run
under their ordinary policy, approval, effect and recovery rules, and whatever
they spend downstream is neither reserved from nor charged to the root budget.
Model and auxiliary inference dispatches stay bound as before: each still needs
its allowance unit and its reservation against every ceiling.

The setting covers every agent and tool of the application. It is refused unless
`enable_common_root_budget_binding=True`. Like that option it is not part of the
execution profile, so an existing session follows the setting of the application
that runs it.
