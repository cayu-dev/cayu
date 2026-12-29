# Cayu documentation

The installed restartable order-support application runs with
`python -m cayu.examples.order_support`; see `cayu guide order-support`.

This is the canonical index for repository documentation. Runtime behavior is
authoritative only where a maintained guide points to the implementation or the
[runtime contracts](runtime-contracts.md).

## Find the execution path

- **Run untrusted code / choose a sandbox:** [Docker locally, a Cayu Cloud sandbox with agent broker egress when hosted on Cayu Cloud, Lambda MicroVM in your own AWS account](execution-capabilities.md#choose-a-sandbox-and-restrict-network-access), including the shared-kernel caveat and host compatibility table.
- **Restrict network access / keep secrets out of commands:** [virtual egress (`cayu[egress]`)](virtual-egress.md), with deny-by-default policy and package-index allowlists.
- **Understand the names:** [glossary](glossary.md).

## Current user guides

- [Task event execution](task-event-execution.md): shared event identity, budgets and execution deadlines.

- [Long-running jobs](../src/cayu/guides/long-running.md) (`cayu guide long-running`): approvals, outside replies, timers, spend caps and restart tests
- [Changes wait for a person once outside text was read](../src/cayu/guides/outside-text.md) (`cayu guide outside-text`): taint labels for mail, web pages and messages, and how long they last
- [Task handlers that survive a lost worker](../src/cayu/guides/lost-worker.md) (`cayu guide lost-worker`): restart after worker loss, reuse finished sessions and saved steps, and repeatable external effects
- [Human-attention notifications](../src/cayu/guides/human-attention.md) (`cayu guide human-attention`)
- [The generated web app and application UIs over sessions](../src/cayu/guides/app-ui.md) (`cayu guide app-ui`)
- [Organizations on one deployment: the b2b preset](../src/cayu/guides/b2b.md) (`cayu guide b2b`)
- [Durable service-backed tools](../src/cayu/guides/durable-service-tools.md) (`cayu guide durable-service-tools`)
- [Verified work](../src/cayu/guides/verified-work.md) (`cayu guide verified-work`)
- [Keeping kept knowledge true](../src/cayu/guides/knowledge-upkeep.md) (`cayu guide knowledge-upkeep`): what entries rest on, checks, flags and rejected work
- [External agents source pointer](external-agents.md): redirects to the packaged guide
- [External agents](../src/cayu/guides/external-agents.md) (`cayu guide external-agents`): Claude Code and Codex runs as Cayu sessions, with tokens, cost, deadlines and secret scrubbing
- [Running untrusted code](../src/cayu/guides/untrusted-code.md) (`cayu guide untrusted-code`): hardened Docker with allowlisted egress locally, a Cayu Cloud sandbox when hosted on Cayu Cloud
- [Cayu Cloud from the command line](../src/cayu/guides/coding-agents/cayu/skills/cayu-cloud/SKILL.md) (`cayu guide cloud`): operating Agents on Cayu Cloud, also a Claude Code and Codex skill

- [Advanced runtime examples](advanced-runtime-examples.md)
- [Agent-authoring evaluations](authoring-evals.md)
- [Browser sessions](browser-session.md)
- [Browser recordings](browser-recording.md)
- [Build a runner](build-a-runner.md)
- [Cayu Cloud](cayu-cloud.md)
- [Tools and knowledge registered with Cloud](cloud-inventory.md)
- [Maintained coding product](coding-product.md)
- [Console](console.md)
- [Developer dashboard](control-plane.md)
- [Cost optimization](cost-optimization.md)
- [Common-root budget bindings](common-root-budgets.md)
- [Docker coding toolchains](docker-coding-toolchains.md)
- [Environment factories](environment-factories.md)
- [Execution capabilities: Docker and Lambda MicroVM](execution-capabilities.md)
- [Execution snapshots: managed process and workspace restoration](execution-snapshots.md)
- [Session forks: what a fork copies, and comparing the forks of one source](session-forks.md)
- [Session fork overlays: outside controllers with their own instructions, tools and memory](fork-overlays.md)
- Evals: [first evaluation](../src/cayu/guides/evals-first.md), [AI quality](../src/cayu/guides/evals-ai-quality.md), [production sessions and scenarios](../src/cayu/guides/evals-production.md), and the complete [reference](evals.md)
- [GitHub delivery](github-delivery.md)
- [Human review](human-review.md)
- [The agent's inbox: approvals, questions and knowledge waiting on a person](inbox.md)
- [Tool authorization grants: remembered approvals](tool-authorization-grants.md)
- [Host-owned tool execution](host-owned-tool-execution.md)
- [Exact immutable input resources](immutable-resources.md)
- [Application-owned resource access](resource-access.md)
- [Memberships and the membership access policy](memberships.md)
- [The application database: plain SQL on PostgreSQL and SQLite](app-database.md)
- [Memory foundation](memory-foundation.md)
- [Search when automatic recall is insufficient](knowledge-search-fallback.md)
- [Opt-in knowledge offers](knowledge-offers.md)
- [Private tool-argument continuity](private-argument-continuity.md)
- [Model catalog](model-catalog.md)
- [Managed settings](managed-settings.md)
- [Operation outcomes](operation-outcomes.md)
- [Participant identity administration](participant-identity.md)
- [Recipient sessions](recipient-sessions.md)
- [Named checks](named-checks.md)
- [OpenAI subscription](openai-subscription.md)
- [OpenTelemetry metrics](opentelemetry-metrics.md): tool calls, approvals, policy blocks and limit refusals to alert on
- [Project server](project-server.md)
- [Project workers](project-workers.md)
- [Approved remote Git delivery](remote-git-delivery.md)
- [Process-isolated host tools](process-isolated-tools.md)
- [Isolated commands on files](isolated-commands.md)
- [Server configuration](server-configuration.md)
- [Registered session exports](session-exports.md)
- [Authenticated peer-content delivery](peer-content.md)
- [Session inspection](session-inspection.md)
- [Event chain](event-chain.md)
- [Session-message lifecycle](session-message-lifecycle.md)
- [Session-store targets](session-store-targets.md)
- [Data moves](data-moves.md)
- [Storage retention](storage-retention.md)
- [Standing agents](standing-agents.md)
- [Send a message to a standing teammate](standing-peer-messages.md)
- [Serve several standing inboxes](standing-worker.md)
- [Durable one-shot task scheduling](task-scheduling.md)
- [Durable external-event waits](external-event-waits.md)
- [Durable task dependencies](task-graphs.md)
- [Durable task groups](task-groups.md)
- [Triggering runs](triggering-runs.md)
- [TypeSafe / Jev (experimental)](typesafe.md)
- [Virtual egress](virtual-egress.md)
- [Web fetch](web-fetch.md)
- [Incremental workflow evidence](incremental-workflow-evidence.md)
- [Workflow capture and recovery](workflow-eval-recovery.md)
- [Benchmark packages](benchmark-packages.md)
- [Benchmark campaigns](benchmark-campaigns.md)
- Recipes: [business approvals](recipes/business-approvals.md), [CI eval reporting](recipes/ci-eval-reporting.md), [GitHub CLI virtual egress](recipes/github-cli-virtual-egress.md), [PR reviewer](recipes/pr-reviewer.md), and [server auth and tenancy](recipes/server-auth-tenancy.md)

## Operations and verification

- [CI feedback timing](ci-timing.md)
- [Structural measurements](refactoring-baseline.md)
- [Distribution size](distribution-size.md)
- [Citation offset diagnostics](citation-offset-diagnostics.md)
- [Diagnostic support bundles](diagnostic-support-bundles.md)
- [Persisted event side-effect health](event-side-effect-health.md)
- [Git command policy](git-command-policy.md)
- [Nightly verification](nightly-verification.md)
- [Private provider-error diagnostics](provider-error-diagnostics.md)
- [Provider stream-close diagnostics](provider-stream-close-investigation.md)
- [Provider terminal HTTP completion](provider-terminal-http.md)
- [Runtime stability qualification](runtime-qualification.md)
- [MCP client conformance coverage](mcp-conformance.md)
- [Release notes](release-notes.md) (repository only; not shipped in the package)
- [Releasing](releasing.md)
- [Stability policy and release cadence](stability.md)
- [Session-operation fault harness](session-operation-fault-harness.md)
- [SQLite store performance](sqlite-store-performance.md)

## Measured cost evidence

- [Late system message caching results](late-system-message-caching-results.md)
- [Live Anthropic Haiku cost-savings results](anthropic-haiku-cost-savings-results.md):
  paired live measurements of prompt-cache compaction and compacted research forks
- [Anthropic prompt-cache compactor A/B observation](anthropic-prompt-cache-compactor-ab-results.md)

## Architecture and implemented design records

- [Architecture](architecture.md)
- [Coordinate shared artifact roots](shared-artifact-lock.md)
- [Public concepts and source ownership](public-concepts.md)
- [Internal collaboration contract foundation](collaboration-contracts.md)
- [Durable collaboration request acceptance](collaboration-requests.md)
- [Participant sessions and historical context views](context-views.md)
- [Function-call event ordering diagnostics](function-call-event-ordering.md)
- [Hosted-search event ordering diagnostics](hosted-search-event-ordering.md)
- [Hosted-search source diagnostics](hosted-search-source-diagnostics.md)
- [Responses output-index collision diagnostics](responses-output-index-investigation.md)
- [Connector toolkits: Slack, Snowflake, SAP and GitHub](connector-toolkits.md)
- [An Agent's own email](agent-email.md)
- [AWS MicroVM checkpoint syscall support request](evidence/aws-lambda-microvm-kcmp-support-request.md) (repository only; not shipped in the package)
- [AWS credentials](aws-credentials.md)
- [Glossary](glossary.md)
- [Recover S3 artifact publication](s3-artifact-recovery.md)
- [Project layout](project-layout.md)
- [Runtime contracts](runtime-contracts.md)
- [Drain a release across processes](release-admission.md)
