# Model catalog and price book

Cayu ships two independent, dated package resources:

- `default_model_catalog()` returns objective model identity, aliases, capabilities,
  limits, lifecycle, and model-fact provenance.
- `default_price_book()` returns billing identities, matching rules, effective-dated
  price schedules, tier/cache rates, currency, and pricing provenance.

Both loaders are offline, validate the bundled JSON on every call, and return fresh
objects. Runtime code never fetches or updates either resource.

```python
from decimal import Decimal

from cayu.budgets import BudgetLimit, default_model_catalog, default_price_book

models = default_model_catalog()
prices = default_price_book()

selected = models.route(needs_tools=True, min_context=200_000)
limit = BudgetLimit(max_estimated_cost=Decimal("5.00"), pricing=prices)
```

`BudgetLimit.usd("5.00")` builds the same per-session limit in one call; it asks
for the bundled book by name, so the choice stays visible where the cap is
configured. `cayu guide references#cost-control` covers what happens at the cap.

## Why they are separate

Model facts and commercial prices have different owners and change on different
schedules. A model can remain technically identical while its public price changes;
custom or negotiated rates should not require an application to restate capabilities;
and a gateway billing identity can be priced without becoming a routable model.

`ModelInfo` therefore contains no rates, and `ModelCatalog` cannot be passed to cost or
budget APIs. `ModelPrice` contains no routing capabilities. Cost, budget, server,
dashboard, and evaluation paths accept one complete `PriceBook` through `pricing=`.
There is no implicit model-catalog projection, overlay, or precedence merge.

## Embedded dashboard pricing

The dashboard never selects a price snapshot on an application's behalf. An embedded
control plane must deliberately publish either Cayu's bundled, dated public snapshot or
one complete application-owned book:

```python
from cayu.budgets import default_price_book
from cayu.server import AuthenticatedAccess, mount_cayu

mount_cayu(
    server,
    cayu_app,
    access=AuthenticatedAccess(dependency=require_operator),
    dashboard_config={"priceBook": default_price_book()},
)
```

Without `priceBook`, usage remains available and the dashboard reports cost as
unavailable rather than zero. The bundled book is a convenient public-rate snapshot,
not a universal default: private gateways, negotiated rates, historical reconstruction,
and identities outside its reviewed subset require a complete application-owned
`PriceBook`. Cayu does not merge that book with the bundled snapshot or silently price
unknown rows. To start from the bundled book, derive a new one explicitly:
`default_price_book().with_prices(ModelPrice.fixed(...))` replaces the entry with
the same provider, model and pricing context and adds any other price.

## Coverage and provider keys

The bundled resources cover a reviewed subset of current tool-capable offerings under
these provider keys:

- `openai` — OpenAI API
- `anthropic` — Anthropic API
- `google` — Gemini API / AI Studio
- `vertex` — Google Cloud Vertex AI
- `azure` — Azure OpenAI
- `bedrock` — Amazon Bedrock Runtime

The Bedrock subset is deliberately narrow: Global Claude Sonnet 4.6 and Global Claude
Opus 5 at the Standard (`default` on the wire) service tier, each from the exact source
regions documented by its AWS model card and public Price List entries. Geographic
profiles, direct regional invocation, Reserved/Priority/Flex tiers, provisioned throughput,
negotiated rates, and other models require a complete application-owned `PriceBook`.

The bundled book has no entries under `cayu_gateway`: the Cayu Gateway publishes its
own route prices in its model list. `GatewayPrices(provider).priced()` reads them
through the `GatewayProvider` an application already registers, caches them for a
bounded time, and returns the bundled book with the Gateway's prices added, so a
budget such as `BudgetLimit.usd(5, pricing=await prices.priced())` prices Gateway
models without hand-written entries. Pass a book to `priced(book)` to keep your own
prices: its entries win wherever both price a model. A model the Gateway does not
list stays unpriced, and a Gateway whose prices can't be read raises
`GatewayPricesUnavailable` with the reason instead of returning a book without them.
See [the providers guide](../src/cayu/guides/providers.md#optional-catalog-priced-local-budgets)
for the refresh bound and how catalog prices map onto a `PriceBook`.

Any two books compose the same way: `book.with_fallback(other)` adds `other`'s prices
only for models `book` does not already price under the same provider (by model,
alias or prefix), so every model `book` priced resolves to the same entry afterwards.
A price in a pricing context, such as a Gateway service tier, counts only against
`book`'s prices in a context that can match the same step: `other`'s priority price
for a model is added beside `book`'s default one.

Provider names are part of both model and price identity. Model aliases never alias a
provider name. Account discounts, regional premiums, negotiated rates, taxes, invoice
rounding, and reconciliation remain application/provider concerns.

## October 29 refresh evidence and remaining gaps

The Gemini API subset includes `gemini-4-argon`, with implicit cache reads and
Standard/Batch schedules on either side of December 1, 2026, from the official
[pricing table](https://ai.google.dev/gemini-api/docs/pricing). Its initial schedule
starts on the verification date, October 29; earlier usage remains unpriced. The
[model record](https://ai.google.dev/gemini-api/docs/models/gemini-4-argon) uses the
65,536-token default synchronous output limit. The optional million-token long-decode
mode and explicit cache writes are not represented by this record.

`gemini-4-neon` follows the same rules: implicit cache reads, Standard and Batch
rates from the same pricing table, an initial schedule starting on its verification
date, and the default synchronous output limit from its
[model page](https://aistudio.google.com/docs/models/gemini-4-neon.md). Flex and
Priority rates are not represented.

Azure verification uses exact-model filters on the
[Retail Prices API](https://prices.azure.com/api/retail/prices), for example
`serviceName eq 'Foundry Models' and contains(meterName, '5.6 sol')`. Inspect all
returned pages and distinguish Global Standard meters from Batch, Priority, and
regional meters. Current rates for nano, 5.5, luna, and sol were reconfirmed; existing
historical boundaries and context bands are preserved. The 5.5 Batch meters have
separate short/long-context rates, which the single Batch tier does not fully express,
so that field remains unknown.

Bedrock Global Opus 5 prices were matched against the
[public price list](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrockFoundationModels/current/index.json)
using the exact model name and `global_standard` / `global_batch` usage types. All
33 bundled source regions agree on Standard, Batch, cache-read, and both cache-write
rates. This verifies the documented subset, not provider-wide recommendation coverage.

Vertex model cards reconfirm the five previously flagged model records, independently
of pricing. Their price verification dates remain October 12: the linked pricing page
redirected to a table without Claude rates during this audit. Direct Anthropic API
prices are not evidence for Vertex billing. New Azure GPT-6-family and Vertex
Fable 5.1 / Opus 5.5 recommendations remain outside the bundled subset until exact
provider pricing can be verified.

## Matching

Bundled records use exact canonical IDs, exact aliases, and explicit narrow
`match_prefixes` for documented snapshot forms. Matching is case-insensitive for the
provider key, deterministic, and selects an exact match before the longest prefix.
Unknown identities stay visibly unpriced.

Application-owned `ModelPrice.fixed(...)` values default to prefix matching for concise
one-off books. Choose a narrow stable prefix or set `match="exact"` for one literal ID:

```python
from decimal import Decimal

from cayu.budgets import ModelPrice, PriceBook

prices = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="gateway",
            model="frontier-v2",
            match="exact",
            input_per_million=Decimal("2.00"),
            output_per_million=Decimal("8.00"),
        ),
    )
)
```

`fixed()` creates one application-owned schedule without a start or end date. It is
appropriate only when the application deliberately owns an indefinite rate.

## Hosted web search

`ModelInfo.hosted_web_search` records that the provider's own hosted web-search tool is
established for the model on that provider's native API. It defaults to `False`, which
means unsupported or not established, so catalogs written before the field existed load
unchanged. Bundled records carry it only under the `openai` provider key, where it means
the Responses `web_search` tool appears in the model page's supported-tools list; the
record's `provenance` is that model page.

`OpenAIProvider` and `OpenAISubscriptionProvider` read `OpenAIWebSearch` support from the
catalog. A model that resolves, through the exact/alias/prefix matching above, to an
`openai` record decides locally: `hosted_web_search=True` is admitted and `False` fails
fast in preflight. A model the catalog has no record for is sent to the backend with the
hosted tool, and a backend rejection of that tool raises `HostedToolCapabilityError`
instead of a retryable provider error. A rejection counts only when the error points at the
hosted tool: its `tools[N]` entry, an error code naming `web_search`, a bare `tools` error
whose message names it as a quoted tool (`Hosted tool 'web_search_preview' ...`) or as an
item of a list after a colon (`... cannot be used with reasoning.effort 'minimal': web_search.`), or a
`tools` error when only hosted tools were sent. Other tool errors, such as a function tool's schema error, stay
ordinary provider errors, and the backend's own
message is kept with known secrets removed. The bundled catalog is used by default. Pass
`model_catalog=` to use one complete application-owned catalog instead; it is not merged
with the bundled snapshot, so declare every model whose support you want decided locally:

```python
from cayu.budgets import ModelCatalog, ModelInfo, Provenance
from cayu.providers import OpenAIProvider

catalog = ModelCatalog(
    catalog_version="app-2026-09-30",
    generated_at="2026-09-30",
    models=(
        ModelInfo(
            provider_name="openai",
            model="gpt-6.1-sol",
            match="exact",
            tool_calling=True,
            reasoning=True,
            hosted_web_search=True,
            provenance=Provenance(
                source="application",
                url="https://developers.openai.com/api/docs/models/gpt-6.1-sol",
                as_of="2026-09-30",
            ),
        ),
    ),
)
provider = OpenAIProvider(model_catalog=catalog)
```

`chat-latest` is not a catalog record: OpenAI documents it as a moving pointer to the
latest ChatGPT Instant model, so there is no stable identity, price, or capability
snapshot to record. Its model page lists `web_search`, and preflight admits it whenever
the active catalog has no record for it. A catalog that does define `chat-latest`
decides for it like any other model.

## A fee per request

`per_request` on a schedule's pricing is a charge for each request, whatever its tokens:

```python
from decimal import Decimal

from cayu.budgets import ModelPrice

price = ModelPrice.fixed(
    provider_name="example",
    model="example-model",
    input_per_million=Decimal("1"),
    output_per_million=Decimal("4"),
    per_request=Decimal("0.005"),
)
```

One model attempt is one request: each retry, each fallback target and each compaction
call pays its own.

- A reservation holds the fee once, on top of its tokens. A provider whose client may
  repeat a request by itself (`ModelProvider.may_repeat_requests`) gives no bound on the
  fee, so a limit with a reservation refuses the model before the call. A limit without
  one counts the fee once per attempt, which is then a lower bound.
- A completed attempt costs the fee once, as `request_cost` on its line item, also when
  its usage is zero tokens.
- An attempt that was never sent costs nothing. So does a request the provider refused
  before any work (an HTTP 400, 401, 402, 403, 404 or 429 in place of the stream): Cayu
  counts it as free, for its fee as for its tokens. If your provider charges its fee for
  refused requests, Cayu counts less than you are billed.
- An attempt that ended without usage, by a timeout, a server error or a stream cut off,
  may have been charged. A reservation is then charged whole, fee included. Cost reports
  and limits without a reservation have no usage to price, so they don't count its fee,
  as they don't count its tokens. A refused compaction call is the one refusal whose
  reservation is charged whole.
- An external agent counts one request for each usage its adapter reports. An adapter that
  reports only a total for the run counts one request, however many calls it made. A cost
  total, or a correction to calls already reported, counts none
  (`ExternalAgentEvent.counts_as_request`).
- `ClaudeAgentAdapter` compares the run's total with the calls it saw. A model that appears
  only in the total, beside the ones it saw, counts as one request, however many calls it
  made: Cayu can count too few there, or one too many if the total splits one model over two
  names. When the total names a single model, whatever is left counts as a correction, so a
  call the adapter didn't see is not counted.

## Hosted search prices

`web_search_per_thousand` on a schedule's pricing is the provider's price for 1,000 of its
own hosted searches. A completed step that records searches is charged for them beside its
tokens; a step that records searches on a model without this price stays unpriced. The
count for per-attempt pricing goes in `hosted_tool_usage.web_search_calls`, beside raw
`usage` in the completion's payload: the runtime normalizes raw usage itself and drops a
supplied `usage_metrics` then. An adapter that sends no raw `usage` can put it in
`usage_metrics.hosted_tools.web_search_calls` instead. Report the provider's billed units:
successful searches for Anthropic, queries for Gemini.
An adapter that also emits `model.hosted_tool_call` events is charged for one search per
finished event instead, whatever the event's status or queries. Only Cayu's OpenAI
adapter emits them; a custom adapter for another provider should report the count alone.
The bundled book sets the price on `openai`, `anthropic` and `google` entries:

- `anthropic`: $10 per 1,000 searches, from the
  [pricing page](https://platform.claude.com/docs/en/about-claude/pricing). Each search is
  one use whatever it returns, and a search that fails is not billed.
- `google`: $14 per 1,000 search queries for Gemini 3 and newer models, from the
  [pricing page](https://ai.google.dev/gemini-api/docs/pricing). One grounded request can
  run several billed queries. Google gives each project a monthly allowance of free
  queries shared by all of these models; a price book prices one call at a time and can't
  see what is left of it, so calls inside the allowance are estimated at the full rate.
  Google also bills queries that its response doesn't list, so a count taken from a
  response can be lower than the billed one.

The `vertex`, `azure` and `bedrock` entries carry no search price: the prices above are for
the providers' own APIs and are not evidence of what a cloud platform charges.

## Amazon Bedrock billing identity

Bedrock pricing resolves from the exact `modelId` sent to `ConverseStream`, the source
region of the Boto client, and the requested/effective service tier. Omitting
`serviceTier` means Standard and is represented as `default`. When Bedrock reports an
effective tier, reconciliation uses it; a Reserved request without a reported effective
tier is unpriced because AWS may overflow it to Standard.

Contextual Bedrock prices must use `match="exact"` and a `pricing_context` whose
`dimensions` contain exactly `source_region` and `service_tier`; aliases and prefixes
are rejected. Global and geographic inference profiles therefore cannot cross-match,
nor can two source regions or tiers. An unresolved region or unsupported tier stays
visibly unpriced and strict budgets fail closed before dispatch.

Existing application price books must migrate every legacy
`provider_name="bedrock"` row before upgrading: add a `pricing_context` with the exact
source-region and service-tier sets, splitting a row when regions or tiers have
different rates.
Cayu rejects provider/model-only Bedrock rows during `PriceBook` validation instead of
silently leaving them unmatched. Use `service_tier=["default"]` for Standard on-demand
pricing; add a separate `reserved` selector only when the application has an explicit
Reserved rate.

Application inference-profile ARNs are opaque. Cayu never calls `GetInferenceProfile`
or guesses the underlying model. An application must either price the exact ARN or add a
`PricingResourceMapping(provider_name="bedrock", resource_id=...,
pricing_model=...)` to its price book. Provisioned-throughput and negotiated prices
likewise remain explicit application data; Cayu does not invent per-token amortization
for fixed commitments.

Contextual providers that distinguish cache-write TTLs can declare
`requires_cache_write_ttls=True` in their `ContextualPricingRequirement`. A price may
also opt into that behavior directly by listing `cache_write_ttls`. Otherwise a
provider-neutral billing identity continues to use the ordinary
`cache_write_input_per_million` rate.

Bedrock cache-write usage retains the reported 5-minute and 1-hour token breakdown.
Unknown-TTL writes are priced only when the contextual price's `cache_write_ttls`
declares exactly one supported TTL (or all applicable TTL rates are equal); otherwise
the whole step is unpriced rather than applying a guessed rate.

## Effective dates and reconstruction

Provider prices use explicit `PriceSchedule` values with inclusive UTC calendar-date
boundaries. Schedules for one `ModelPrice` must be ordered and non-overlapping.

- Post-hoc session and causal cost select a schedule from each durable
  `model.completed.timestamp`.
- Budget preflight and reservation select a schedule from the runtime's injected clock.
- Reconciliation prices the durable completion event, preserving the historical
  schedule and provenance in the resulting line item.
- No applicable schedule yields an explicit unpriced line item. An expired schedule is
  distinguished from an unknown identity, and strict budgets fail closed.

For example, the bundled Claude Sonnet 5 prices contain the known promotional schedule
through August 31, 2026 and the published standard schedule beginning September 1,
2026. Catalog freshness says when a fact was checked; schedule validity says when a
commercial rate applies.

The bundled price book is not an exhaustive historical archive. If an application must
reconstruct older events, it must retain every schedule needed for that history in its
own complete price book.

## Provenance and freshness

Every bundled model record and price schedule carries an official HTTPS source and an
`as_of` verification date. Structural CI validates both resources, provider coverage,
matching rules, positive bounded rates, schedule structure, source allowlists, package
contents, and clean-wheel loading.

Freshness gates apply to model facts and the price schedule active on the check date.
Historical schedules retain their original evidence so reconstruction stays auditable;
future schedules retain the evidence for the published transition and become
freshness-gated when they take effect. A gap or expired current price triggers
verification rather than falling back to another schedule.

Ordinary PR and manual branch CI do not make an unchanged branch fail solely because wall time
passed. Release-tag verification enforces freshness for published artifacts; maintainers
re-verify stale records before a release. Installed releases
remain offline and deterministic; applications decide when to upgrade or replace either
snapshot.

## Release policy

`python -m maintenance.model_catalog.check` validates both bundled resources: structure,
provider coverage, matching rules, bounded rates, schedule structure and official-source
allowlists. Without `--skip-staleness` it also applies the 30-day freshness gate.

A bundled price-only identity must be explicitly documented in
`BUNDLED_PRICE_ONLY_IDENTITIES`; application-owned books remain independent and can use
any gateway or negotiated billing identity. Every bundled routable model keeps a
canonical price; that repository invariant does not couple application-owned
`ModelCatalog` and `PriceBook` values.

Hosted web search is a model fact. Only providers with a Cayu hosted-search adapter
(`HOSTED_WEB_SEARCH_PROVIDERS`, currently `openai`) carry it, and catalog policy rejects
it elsewhere. A `True -> False` change needs review, because it would make upgraded
applications fail preflight.

Model-fact freshness and price freshness are evaluated independently. Capability or
lifecycle facts need their own official model-page source; pricing evidence updates only
schedule provenance. A published future rate becomes a future schedule starting on its
UTC date, not on the date it was found. Builds and runtime loading never contact provider
sites.

## Pre-v0.1 migration

The pre-v0.1 interface intentionally removed the overlapping pricing paths:

- `PricingCatalog` → `PriceBook`
- `ModelPricing` → `ModelPrice`
- `default_model_catalog()` for model facts; `default_price_book()` for rates
- `estimate_session_cost(..., pricing=prices)` with no `catalog=` parameter
- `BudgetLimit(pricing=prices)` accepts `PriceBook` only
- dashboard config uses `priceBook`, not `pricingCatalog`

No permanent compatibility aliases are provided. This keeps one pricing contract before
the public interface stabilizes.
