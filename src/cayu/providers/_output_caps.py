"""Default output caps for adapters whose wire protocol requires one.

Anthropic Messages (direct and on Vertex) and Bedrock Converse need a cap on every
request. When neither the request nor the adapter names one, the adapter sends the
model's own output ceiling from the bundled model catalog, so an answer is not cut
short by a library default. A model the catalog does not know gets the adapter's
fallback constant, except older Claude generations, whose ceilings are lower than
that fallback and get their own.
"""

from __future__ import annotations

from functools import cache

from cayu.budgets.pricing import ModelCatalog, default_model_catalog

# Output ceilings of Claude generations older than the catalog covers, by model-name
# prefix (longest match wins). Each is the model's standard ceiling, without any beta
# header that raises it.
_OLDER_CLAUDE_MAX_OUTPUT_TOKENS: tuple[tuple[str, int], ...] = (
    ("claude-3-7-sonnet", 64_000),
    ("claude-3-5-sonnet", 8192),
    ("claude-3-5-haiku", 8192),
    ("claude-3-", 4096),
    ("claude-2", 4096),
    ("claude-instant", 4096),
)


@cache
def bundled_model_catalog() -> ModelCatalog:
    """The bundled catalog, parsed once. Read it only; never hand it to callers."""

    return default_model_catalog()


def catalog_max_output_tokens(*, provider_name: str, model: str) -> int | None:
    """The bundled catalog's output ceiling for ``model``, or ``None`` when unknown."""

    info = bundled_model_catalog().resolve(provider_name=provider_name, model=model)
    return None if info is None else info.max_output_tokens


def older_claude_max_output_tokens(model_name: str) -> int | None:
    """The ceiling of an older Claude generation named by ``model_name``, if it is one.

    ``model_name`` is the bare model name (``claude-3-5-haiku-20241022``), without a
    Bedrock region or ``anthropic.`` prefix.
    """

    matches = [
        (len(prefix), ceiling)
        for prefix, ceiling in _OLDER_CLAUDE_MAX_OUTPUT_TOKENS
        if model_name.startswith(prefix)
    ]
    return max(matches)[1] if matches else None


def model_default_max_tokens(*, provider_name: str, model: str, fallback: int) -> int:
    """The output cap an adapter sends when neither the request nor its config names one."""

    resolved = catalog_max_output_tokens(provider_name=provider_name, model=model)
    if resolved is not None:
        return resolved
    older = older_claude_max_output_tokens(model)
    return fallback if older is None else older
