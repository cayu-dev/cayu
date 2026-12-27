from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

from cayu._version import package_version

# The Claude Code and Codex plugin shipped with the package: a marketplace root that lists one
# plugin, `cayu`, whose skills are plain SKILL.md folders usable on their own.
_PLUGIN_MARKETPLACE = "coding-agents"
_CLOUD_SKILL = f"{_PLUGIN_MARKETPLACE}/cayu/skills/cayu-cloud/SKILL.md"
_GUIDES = {
    "order-support": (
        "order-support.md",
        "Restartable support agent with external approval receipts.",
    ),
    "anatomy": ("application-anatomy.md", "Application lifecycle and process roles."),
    "app-ui": (
        "app-ui.md",
        "The generated web app (areas, @kit, sign-in) and browser UIs over sessions: "
        "client.js, polling rules, and the idle budget.",
    ),
    "b2b": (
        "b2b.md",
        "Separate organizations sharing one deployment, each seeing only its own data: "
        "memberships, sharing and member sign-in to the web app.",
    ),
    "applications": (
        "applications.md",
        "Generated application convention, placement, planning, and drift checks.",
    ),
    "authoring": ("authoring.md", "Concept map and the supported authoring loop."),
    "cloud": (
        _CLOUD_SKILL,
        "Operate Agents on Cayu Cloud with the CLI; also a Claude Code and Codex skill.",
    ),
    "diagnostics": (
        "diagnostics.md",
        "Stable `cayu check` findings and fixes, and the request-cost check.",
    ),
    "durable-operations": (
        "durable-operations.md",
        "Observe, propose, authorize, act once, verify, and recover.",
    ),
    "durable-service-tools": (
        "durable-service-tools.md",
        "Reconstruct service-backed tools with stable identities and scoped knowledge.",
    ),
    "evals-ai-quality": (
        "evals-ai-quality.md",
        "Rubrics, references, judge authority, calibration, and interpretation.",
    ),
    "evals-first": (
        "evals-first.md",
        "First Developer dashboard suite, run, baseline, and comparison.",
    ),
    "evals-production": (
        "evals-production.md",
        "Production sessions, scenarios, tools, memory, and Compass objectives.",
    ),
    "improvable-agents": (
        "improvable-agents.md",
        "Make an Agent ready for improvement missions: objectives, host scorer, held-out split.",
    ),
    "external-agents": (
        "external-agents.md",
        "Run Claude Code or Codex as a step in your app; choose a launcher and record usage.",
    ),
    "human-attention": (
        "human-attention.md",
        "Durable notifications over canonical pending actions.",
    ),
    "long-running": (
        "long-running.md",
        "Approvals, outside replies, timers, spend caps and restart tests, with files to add them.",
    ),
    "outside-text": (
        "outside-text.md",
        "Make changes wait for a person once a mail, web page or other outside text was read.",
    ),
    "knowledge-upkeep": (
        "knowledge-upkeep.md",
        "Keep kept knowledge true: what entries rest on, checks, flags and rejected work.",
    ),
    "lost-worker": (
        "lost-worker.md",
        "Task handlers that restart after a lost worker and skip finished steps.",
    ),
    "providers": (
        "providers.md",
        "Primary integrations and compatible Chat Completions endpoints.",
    ),
    "references": ("references.md", "Offline references for optional capabilities."),
    "restart-tests": (
        "restart-tests.md",
        "Test pause, restart, and resume with RestartHarness on durable stores.",
    ),
    "structured-output": (
        "structured-output.md",
        "Credential-free structured-output runtime proof.",
    ),
    "thinking": ("thinking.md", "Reasoning effort vocabulary and provider compatibility."),
    "tool-effects": ("tool-effects.md", "Replay and mutation effect decisions."),
    "untrusted-code": (
        "untrusted-code.md",
        "Run untrusted code with controlled filesystem and network access; choose a sandbox.",
    ),
    "verified-work": (
        "verified-work.md",
        "Contract-bound tasks: proposals, independent verifiers, and bounded attempts.",
    ),
}
_INCLUDES = {
    "<!-- cayu-guide-include:pytest-selector -->": (
        "command_selectors.py",
        "# cayu-guide-include:pytest-selector:start",
        "# cayu-guide-include:pytest-selector:end",
    ),
}
_RELATED = {
    "order-support": ("durable-service-tools", "durable-operations", "references"),
    "anatomy": ("applications", "authoring", "diagnostics", "app-ui"),
    "app-ui": ("anatomy", "human-attention", "references", "b2b"),
    "b2b": ("app-ui", "applications", "references"),
    "applications": ("anatomy", "authoring", "diagnostics", "references"),
    "cloud": ("anatomy", "long-running", "human-attention"),
    "authoring": (
        "anatomy",
        "tool-effects",
        "durable-operations",
        "durable-service-tools",
        "evals-first",
        "references",
    ),
    "diagnostics": ("anatomy", "authoring"),
    "durable-operations": (
        "tool-effects",
        "references",
        "durable-service-tools",
        "human-attention",
    ),
    "durable-service-tools": ("durable-operations", "references", "anatomy"),
    "external-agents": ("long-running", "references", "authoring"),
    "human-attention": ("durable-operations", "references", "anatomy"),
    "evals-ai-quality": ("evals-first", "evals-production", "authoring"),
    "evals-first": ("evals-ai-quality", "evals-production", "authoring"),
    "evals-production": ("evals-first", "evals-ai-quality", "durable-operations"),
    "improvable-agents": ("evals-production", "evals-first"),
    "long-running": (
        "restart-tests",
        "lost-worker",
        "durable-operations",
        "human-attention",
        "references",
    ),
    "outside-text": ("long-running", "diagnostics", "restart-tests"),
    "knowledge-upkeep": ("references", "long-running", "human-attention"),
    "lost-worker": ("long-running", "restart-tests", "tool-effects", "durable-operations"),
    "providers": ("thinking", "authoring", "diagnostics"),
    "thinking": ("providers", "authoring"),
    "references": ("authoring", "durable-operations"),
    "restart-tests": ("durable-operations", "durable-service-tools", "order-support"),
    "structured-output": ("authoring", "diagnostics"),
    "tool-effects": ("authoring", "durable-operations"),
    "untrusted-code": ("references", "authoring"),
    "verified-work": ("durable-operations", "tool-effects", "evals-ai-quality", "authoring"),
}


def _guide_topic_for(requested: str) -> str | None:
    """Resolve a topic name, or the file name a guide is published under."""

    if requested in _GUIDES:
        return requested
    for topic, (filename, _) in _GUIDES.items():
        if filename.removesuffix(".md") == requested.removesuffix(".md"):
            return topic
    return None


def _unknown_topic_message(requested: str) -> tuple[str, list[str]]:
    suggestions = difflib.get_close_matches(requested, list(_GUIDES), n=3, cutoff=0.5)
    parts = [f"unknown guide topic {requested!r}."]
    if suggestions:
        parts.append(f"Did you mean: {', '.join(suggestions)}?")
    parts.append(f"Topics: {', '.join(_GUIDES)}.")
    parts.append(
        f"Repository documents such as docs/{requested.removesuffix('.md')}.md are not "
        "shipped with the package; read them in the Cayu source repository."
    )
    return " ".join(parts), suggestions


def _render_includes(content: str) -> str:
    for placeholder, (resource_name, start_marker, end_marker) in _INCLUDES.items():
        count = content.count(placeholder)
        if count == 0:
            continue
        if count != 1:
            raise RuntimeError(f"guide include must appear exactly once: {placeholder}")
        source = files("cayu.guides").joinpath(resource_name).read_text(encoding="utf-8")
        try:
            recipe = source.split(start_marker, 1)[1].split(end_marker, 1)[0].strip()
        except IndexError as error:
            raise RuntimeError(f"guide include markers are malformed: {resource_name}") from error
        content = content.replace(placeholder, f"```python\n{recipe}\n```")
    return content


def add_guide_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "guide",
        help="Print package-shipped Cayu application guidance.",
        description=(
            "Read version-matched guidance shipped in the installed Cayu package. "
            "Use TOPIC#SECTION for a specific emitted documentation anchor."
        ),
        epilog="Topics:\n"
        + "\n".join(f"  {name:<18} {description}" for name, (_, description) in _GUIDES.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("name", nargs="?", metavar="TOPIC[#SECTION]")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit stable topic, section, package, relationship, and verification metadata.",
    )
    parser.add_argument(
        "--plugin-dir",
        action="store_true",
        help=(
            "Print the directory of the Claude Code and Codex plugin this package ships, "
            "to add as a plugin marketplace (`cayu guide cloud` says how)."
        ),
    )


def plugin_marketplace_dir() -> Path:
    """The installed package's Claude Code and Codex plugin marketplace directory."""

    return Path(str(files("cayu.guides").joinpath(_PLUGIN_MARKETPLACE))).resolve()


def _without_front_matter(content: str) -> str:
    """A skill's text without its YAML front matter, which only Claude Code and Codex read."""

    if not content.startswith("---\n"):
        return content
    end = content.find("\n---\n", 4)
    if end == -1:
        raise RuntimeError("guide front matter is not closed")
    return content[end + len("\n---\n") :].lstrip("\n")


def run_guide(args: argparse.Namespace) -> int:
    from cayu.cli._identity import CAYU_IDENTITY, identity_markdown

    if args.plugin_dir:
        if args.name is not None:
            print("error: --plugin-dir takes no topic", file=sys.stderr)
            return 2
        directory = plugin_marketplace_dir()
        if args.json:
            print(
                json.dumps(
                    {
                        "schema_version": 1,
                        "installed_cayu_version": package_version(),
                        "plugin_dir": str(directory),
                        "plugin": "cayu",
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(directory)
        return 0
    if args.name is None:
        if args.json:
            print(
                json.dumps(
                    {
                        "schema_version": 1,
                        "identity": CAYU_IDENTITY,
                        "installed_cayu_version": package_version(),
                        "topics": [
                            {
                                "topic": name,
                                "summary": description,
                                "package_source": f"cayu.guides/{resource}",
                                "related_topics": list(_RELATED.get(name, ())),
                            }
                            for name, (resource, description) in _GUIDES.items()
                        ],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        print(identity_markdown())
        print("Package-shipped Cayu guides:")
        for name, (_, description) in _GUIDES.items():
            print(f"  {name:<18} {description}")
        print("Run `cayu guide TOPIC` or `cayu guide TOPIC#SECTION`.")
        return 0
    requested, separator, anchor = args.name.partition("#")
    name = _guide_topic_for(requested)
    if name is None:
        message, suggestions = _unknown_topic_message(requested)
        if args.json:
            print(
                json.dumps(
                    {
                        "schema_version": 1,
                        "error": {
                            "code": "UNKNOWN_GUIDE_TOPIC",
                            "message": message,
                            "suggestions": suggestions,
                        },
                    },
                    sort_keys=True,
                )
            )
            return 2
        print(f"error: {message}", file=sys.stderr)
        return 2
    guide_record = _GUIDES[name]
    if separator and not anchor:
        if args.json:
            print(
                json.dumps(
                    {
                        "schema_version": 1,
                        "error": {
                            "code": "EMPTY_GUIDE_SECTION",
                            "message": "guide section after `#` must not be empty",
                        },
                    },
                    sort_keys=True,
                )
            )
            return 2
        print("error: guide section after `#` must not be empty", file=sys.stderr)
        return 2
    guide = files("cayu.guides").joinpath(guide_record[0])
    content = _render_includes(_without_front_matter(guide.read_text(encoding="utf-8")))
    if anchor:
        section = _guide_section(content, anchor)
        if section is None:
            if args.json:
                print(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "error": {
                                "code": "GUIDE_SECTION_NOT_FOUND",
                                "message": (f"section {anchor!r} was not found in guide {name!r}"),
                            },
                        },
                        sort_keys=True,
                    )
                )
                return 2
            print(f"error: section {anchor!r} was not found in guide {name!r}", file=sys.stderr)
            return 2
        content = section
    if args.json:
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "topic": name,
                    "section": anchor or None,
                    "installed_cayu_version": package_version(),
                    "package_source": f"cayu.guides/{guide_record[0]}",
                    "summary": guide_record[1],
                    "content": content,
                    "related_topics": list(_RELATED.get(name, ())),
                    "verification_commands": [
                        "uv run --no-sync cayu inspect --json",
                        "uv run --no-sync cayu check --fail-on warning --json",
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    print(content, end="")
    return 0


def _guide_section(content: str, anchor: str) -> str | None:
    lines = content.splitlines(keepends=True)
    # A `#` comment inside a fenced code block, such as a TOML example, is not a heading.
    in_fence = [False] * len(lines)
    fenced = False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        else:
            in_fence[index] = fenced
    match_index: int | None = None
    match_level = 0
    for index, line in enumerate(lines):
        heading = None if in_fence[index] else re.fullmatch(r"(#{1,6})\s+(.+?)\s*\n?", line)
        if heading is None or _heading_anchor(heading.group(2)) != anchor:
            continue
        match_index = index
        match_level = len(heading.group(1))
        break
    if match_index is None:
        return None
    end = len(lines)
    for index in range(match_index + 1, len(lines)):
        heading = None if in_fence[index] else re.match(r"(#{1,6})\s+", lines[index])
        if heading is not None and len(heading.group(1)) <= match_level:
            end = index
            break
    return "".join(lines[match_index:end])


def _heading_anchor(heading: str) -> str:
    normalized = re.sub(r"[^a-z0-9 -]", "", heading.casefold())
    return re.sub(r"[ -]+", "-", normalized).strip("-")
