"""What a runner command runs, without its arguments: program names and one effect class.

``runner.exec.started`` records this summary before a command crosses the runner
boundary, so a call that crashed mid-command still says what it ran. The class
comes from a fixed table of programs in this module and never from argument text:
``push`` publishes (``git push``, ``npm publish``), ``network`` reaches another
host, ``local_write`` changes files, ``read_only`` only reads, and ``unknown`` is
anything the table doesn't cover. A shell command is read only when it is plain
(see ``summarize_command``); any other syntax makes it ``unknown`` with no names.
A program word that is a path outside the system bin directories, such as
``script/test``, is the workload's own file: unlisted, ``unknown``, and never a
wrapper.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args

from cayu.vaults._credential_shapes import mask_credential_shapes
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor

if TYPE_CHECKING:
    from cayu.runners.base import ExecCommand

EffectClass = Literal["read_only", "local_write", "network", "push", "unknown"]
EFFECT_CLASSES: tuple[EffectClass, ...] = get_args(EffectClass)
MAX_SUMMARY_PROGRAMS = 8

_PROGRAM_CLASSES: dict[str, EffectClass] = {
    **dict.fromkeys(
        (
            "ls",
            "cat",
            "head",
            "tail",
            "grep",
            "rg",
            "find",
            "wc",
            "pwd",
            "echo",
            "sleep",
            "true",
            "test",
            "stat",
            "which",
        ),
        "read_only",
    ),
    **dict.fromkeys(("cp", "mv", "rm", "mkdir", "touch", "chmod", "tee"), "local_write"),
    **dict.fromkeys(("curl", "wget", "ssh", "scp", "rsync"), "network"),
}
_SUBCOMMAND_CLASSES: dict[str, dict[str, EffectClass]] = {
    "git": {
        **dict.fromkeys(("status", "log", "diff", "show", "rev-parse", "ls-files"), "read_only"),
        **dict.fromkeys(
            (
                "add",
                "commit",
                "checkout",
                "switch",
                "reset",
                "merge",
                "rebase",
                "stash",
                "init",
                "tag",
            ),
            "local_write",
        ),
        **dict.fromkeys(("fetch", "pull", "clone", "ls-remote"), "network"),
        "push": "push",
    },
    "docker": {"push": "push"},
    "npm": {"publish": "push"},
    "twine": {"upload": "push"},
    "cargo": {"publish": "push"},
}
LISTED_PROGRAMS = frozenset(_PROGRAM_CLASSES) | frozenset(_SUBCOMMAND_CLASSES)
# Where a program word may name a listed program or a wrapper: a bare word, or one
# of these directories. Any other path, such as ``script/test`` or ``./env``, is
# the workload's own file, so it is unlisted and its class is unknown.
_SYSTEM_BIN_DIRECTORIES = frozenset(
    ("/usr/bin", "/bin", "/usr/local/bin", "/opt/homebrew/bin", "/usr/sbin", "/sbin")
)
# Programs that run the command after them, looked through only in their simplest
# form: ``timeout 30s``, ``nice -n 10``, ``env NAME=value``, or bare. Any other
# option or operand makes the whole command unknown, so a value is never read as a
# program.
_WRAPPERS = frozenset(("env", "sudo", "nice", "timeout", "nohup", "xargs"))
_DURATION = re.compile(r"[0-9]{1,9}[smhd]?")
_NICENESS = re.compile(r"[0-9]{1,9}")
# A listed read-only program's options that run another program or write files;
# any of them, or an argument the table can't see, makes the command unknown
# instead of read-only.
_UNSAFE_READ_OPTIONS: dict[str, frozenset[str]] = {
    "find": frozenset(
        (
            *("-exec", "-execdir", "-ok", "-okdir", "-delete"),
            *("-fprint", "-fprint0", "-fprintf", "-fls"),
        )
    ),
    "rg": frozenset(("--pre", "--hostname-bin")),
    # ``-c`` sets config such as ``diff.external``, which runs a program, and the
    # others run a diff driver, a text conversion or a signature verifier.
    "git": frozenset(("--output", "-c", "--ext-diff", "--textconv", "--show-signature")),
}
# A shell expands these to file names, which can be options such as ``-delete``.
_GLOB_CHARACTERS = frozenset("*?[")
# Shell words that run, define or hold other commands; a command using one is unknown.
_SHELL_KEYWORDS = frozenset(
    (
        *("if", "then", "else", "elif", "fi", "case", "esac", "for", "select", "while"),
        *("until", "do", "done", "in", "function", "time", "coproc", "eval", "exec"),
        *("source", ".", "..", "builtin", "command", "alias", "trap"),
    )
)
# Any of these anywhere, even quoted, makes the whole command unknown: substitutions,
# expansions, escapes, groups, subshells, functions, comments, tests and heredocs.
_UNREADABLE_CHARACTERS = frozenset("$`\\(){}#!")
_UNREADABLE_TEXT = ("[[", "]]", "<<", "<>", ">|", "<&", "|&", "&>")
# What ends an unquoted word: a blank, a separator or a redirect.
_WORD_ENDS = frozenset(" \t\n;&|<>")
_DIGITS = "0123456789"
_RANKS: dict[EffectClass, int] = {"read_only": 0, "local_write": 1, "network": 2}
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_PROGRAM_WORD = re.compile(r"[A-Za-z0-9._/+-]{1,255}")
_PROGRAM_NAME = re.compile(r"[A-Za-z0-9._+-]{1,64}")
# A descriptor number; ``sh`` (dash) reads a longer run of digits as a word.
_DESCRIPTOR = re.compile(r"[0-9]|-")
# The one device a redirect may name: bash opens ``/dev/tcp/host/port`` as a connection.
_NULL_DEVICE = "/dev/null"


@dataclass(frozen=True, slots=True)
class SummaryProgram:
    name: str
    listed: bool


@dataclass(frozen=True, slots=True)
class CommandSummary:
    """A command's programs in order (at most eight) and its one effect class.

    ``truncated`` says more distinct programs ran than are kept. It lives only in
    memory: ``project_command_summary`` decides which names may be recorded.
    """

    programs: tuple[SummaryProgram, ...]
    effect_class: EffectClass
    truncated: bool = False


@dataclass(slots=True)
class _Segment:
    """One simple command: its words with quotes kept, and whether it redirects to a file."""

    words: list[str] = field(default_factory=list)
    writes: bool = False
    # A quote anywhere can hide an option from the table, so its class is unknown.
    quoted: bool = False
    redirects: bool = False
    # Started after ``&&``, ``||`` or ``|``, so it must hold a command.
    required: bool = False

    def empty(self) -> bool:
        return not self.words and not self.redirects


_UNKNOWN: EffectClass = "unknown"


def summarize_command(command: ExecCommand, *, env_overrides: bool = False) -> CommandSummary:
    """Classify a command from the table; no argument text is kept.

    Names come only from plain simple commands: optional ``NAME=value``
    assignments, then a program word of ``[A-Za-z0-9._/+-]`` (its basename), then
    arguments, joined by ``|``, ``&&``, ``||``, ``;`` or newlines, with plain
    redirects. Any other shell syntax anywhere makes the whole command ``unknown``
    with no names. ``env_overrides`` says the dispatch sets environment variables,
    which counts like an inline assignment.
    """

    if command.kind == "process":
        segments: list[_Segment] | None = [_Segment(list(command.argv or ()))]
    else:
        segments = _shell_segments(command.shell or "")
    if segments is None:
        return CommandSummary(programs=(), effect_class=_UNKNOWN)
    # Each name in order, listed only if every use of it named the listed program.
    names: dict[str, bool] = {}
    classes: list[EffectClass] = []
    for segment in segments:
        classified = _classify(
            segment.words, shell=command.kind != "process", env_overrides=env_overrides
        )
        if classified is None:
            return CommandSummary(programs=(), effect_class=_UNKNOWN)
        program, effect = classified
        if segment.quoted and effect is not None:
            effect = _UNKNOWN
        if segment.writes and effect in (None, "read_only"):
            effect = "local_write"
        if effect is not None:
            classes.append(effect)
        if program is not None:
            names[program.name] = names.get(program.name, True) and program.listed
    return CommandSummary(
        programs=tuple(
            SummaryProgram(name, listed)
            for name, listed in list(names.items())[:MAX_SUMMARY_PROGRAMS]
        ),
        effect_class=combined_effect_class(classes) or _UNKNOWN,
        truncated=len(names) > MAX_SUMMARY_PROGRAMS,
    )


def combined_effect_class(classes: Iterable[EffectClass]) -> EffectClass | None:
    """``push`` if any pushes, else ``unknown`` if any is, else the widest; ``None`` for none."""

    seen = set(classes)
    if not seen:
        return None
    for dominant in ("push", "unknown"):
        if dominant in seen:
            return dominant
    return max(seen, key=_RANKS.__getitem__)


def project_command_summary(
    summary: CommandSummary,
    *,
    show_unlisted: bool,
    redactor: SecretRedactor,
) -> dict[str, Any]:
    """The summary as recorded: listed names always, unlisted ones only when shown and clean.

    An unlisted name is the workload's own text, so it is shown only when the
    round's secret scope is static (the redactor already knows every secret) and
    the name survives redaction, credential-shape masking and the name charset.
    """

    programs: list[str] = []
    withheld = summary.truncated
    for program in summary.programs:
        if program.listed or (show_unlisted and _clean_unlisted_name(program.name, redactor)):
            programs.append(program.name)
        else:
            withheld = True
    return {
        "programs": programs,
        "effect_class": summary.effect_class,
        "programs_withheld": withheld,
    }


def stored_command_summary(command: Any) -> dict[str, Any] | None:
    """The summary a ``runner.exec.started`` event's ``command`` recorded, checked
    against the table and charset; ``None`` when it has none or it is unusable.

    The event's ``command`` is an untrusted container, so a reader keeps only a
    known effect class and well-formed program names, and reports dropped names
    as withheld.
    """

    value = command.get("summary") if isinstance(command, dict) else None
    if not isinstance(value, dict) or value.get("effect_class") not in EFFECT_CLASSES:
        return None
    raw_programs = value.get("programs")
    malformed = not isinstance(raw_programs, list)
    raw_programs = [] if malformed else raw_programs
    programs = [
        program
        for program in raw_programs
        if type(program) is str and (program in LISTED_PROGRAMS or _PROGRAM_NAME.fullmatch(program))
    ]
    kept = list(dict.fromkeys(programs))[:MAX_SUMMARY_PROGRAMS]
    return {
        "programs": kept,
        "effect_class": value["effect_class"],
        "programs_withheld": value.get("programs_withheld") is True
        or malformed
        or len(kept) != len(raw_programs),
    }


def merged_command_summary(summaries: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """One call's stored summaries as one, by the same rule as one command's segments."""

    effect = combined_effect_class(summary["effect_class"] for summary in summaries)
    if effect is None:
        return None
    names = list(dict.fromkeys(name for summary in summaries for name in summary["programs"]))
    return {
        "programs": names[:MAX_SUMMARY_PROGRAMS],
        "effect_class": effect,
        "programs_withheld": len(names) > MAX_SUMMARY_PROGRAMS
        or any(summary["programs_withheld"] for summary in summaries),
    }


def _clean_unlisted_name(name: str, redactor: SecretRedactor) -> bool:
    return (
        _PROGRAM_NAME.fullmatch(name) is not None
        and redactor.redact_text(name) == name
        and mask_credential_shapes(name, REDACTED_SECRET) == name
    )


def _program_name(word: str) -> tuple[str, bool] | None:
    """A plain, unquoted program word's basename, and whether the word may name the
    table's program (bare, or in a system bin directory); ``None`` for anything else."""

    if _PROGRAM_WORD.fullmatch(word) is None:
        return None
    directory, name = posixpath.split(word)
    if _PROGRAM_NAME.fullmatch(name) is None or name.startswith("-") or name in _SHELL_KEYWORDS:
        return None
    return name, not directory or directory in _SYSTEM_BIN_DIRECTORIES


def _classify(
    words: list[str], *, shell: bool, env_overrides: bool
) -> tuple[SummaryProgram | None, EffectClass | None] | None:
    """One simple command's program and class, looking through assignments (in a
    shell) and wrappers; ``None`` when it isn't a plain command, and no program or
    class when it runs nothing."""

    index = 0
    while shell and index < len(words) and _ASSIGNMENT.match(words[index]):
        index += 1
    if index >= len(words):
        # A shell's own assignment, such as ``PATH``, can change what later
        # commands run.
        return (None, _UNKNOWN if index > 0 else None) if shell else None
    # An assignment such as ``LD_PRELOAD`` or ``GIT_EXTERNAL_DIFF``, inline or in
    # the dispatch's environment, can make a read-only program run another one.
    assigns = index > 0 or env_overrides
    # ``xargs`` appends words from its input, which the table can't see.
    unseen_arguments = False
    while True:
        program = _program_name(words[index])
        if program is None:
            return None
        name, system = program
        if not system:
            # The workload's own file runs anything, and is never looked through.
            return SummaryProgram(name, listed=False), _UNKNOWN
        if name not in _WRAPPERS:
            break
        index += 1
        unseen_arguments |= name == "xargs"
        if name == "env":
            while index < len(words) and _ASSIGNMENT.match(words[index]):
                assigns = True
                index += 1
        elif name == "timeout":
            if index >= len(words) or _DURATION.fullmatch(words[index]) is None:
                return None
            index += 1
        elif name == "nice" and index < len(words) and words[index] == "-n":
            if index + 1 >= len(words) or _NICENESS.fullmatch(words[index + 1]) is None:
                return None
            index += 2
        if index >= len(words) or words[index].startswith("-"):
            return None
    subcommands = _SUBCOMMAND_CLASSES.get(name)
    if subcommands is None:
        effect = _PROGRAM_CLASSES.get(name, _UNKNOWN)
    else:
        command_index = index + 1
        while name == "git" and command_index < len(words) and words[command_index] in {"-C", "-c"}:
            command_index += 2
        effect = (
            subcommands.get(words[command_index], _UNKNOWN)
            if command_index < len(words)
            else _UNKNOWN
        )
    arguments = words[index + 1 :]
    unsafe_options = _UNSAFE_READ_OPTIONS.get(name)
    if effect == "read_only" and (
        assigns
        or (
            unsafe_options is not None
            and (
                unseen_arguments
                or (shell and any(_GLOB_CHARACTERS.intersection(word) for word in arguments))
                or any(word.split("=", 1)[0] in unsafe_options for word in arguments)
            )
        )
    ):
        effect = _UNKNOWN
    return SummaryProgram(name, name in LISTED_PROGRAMS), effect


def _has_quote(word: str) -> bool:
    return "'" in word or '"' in word


def _read_word(script: str, index: int) -> tuple[str, int] | None:
    """The word at ``index`` with its quotes kept, and where it ends; ``None`` when a
    quote doesn't close. Quotes are literal: ``$``, backticks and ``\\`` are refused
    before any word is read."""

    start = index
    quote: str | None = None
    while index < len(script):
        char = script[index]
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char in _WORD_ENDS:
            break
        index += 1
    return None if quote is not None else (script[start:index], index)


def _shell_segments(script: str) -> list[_Segment] | None:
    """Split a script into plain simple commands; ``None`` when it uses any other syntax."""

    if any(char in _UNREADABLE_CHARACTERS for char in script) or any(
        text in script for text in _UNREADABLE_TEXT
    ):
        return None
    segments = [_Segment()]
    index = 0
    # Where the last argument word ended, to tell ``2>`` from ``2 >``.
    word_end = -1
    while index < len(script):
        char = script[index]
        if char in " \t":
            index += 1
        elif char == "\n":
            segments.append(_Segment())
            index += 1
        elif char in ";&|":
            operator = (
                script[index : index + 2] if script[index : index + 2] in ("&&", "||") else char
            )
            if operator == "&" or segments[-1].empty():
                # A background ``&`` or an empty command isn't plain.
                return None
            index += len(operator)
            segments.append(_Segment(required=operator != ";"))
            if operator != ";":
                while index < len(script) and script[index] in " \t\n":
                    index += 1
        elif char in "<>":
            words = segments[-1].words
            if words and word_end == index and words[-1].strip(_DIGITS) == "":
                # ``2>``: the descriptor is the redirect's, not an argument. ``sh``
                # reads a longer run of digits as a word, so that isn't plain.
                if _DESCRIPTOR.fullmatch(words[-1]) is None:
                    return None
                words.pop()
            operator = next(op for op in (">>", ">&", ">", "<") if script.startswith(op, index))
            index += len(operator)
            while index < len(script) and script[index] in " \t":
                index += 1
            read = _read_word(script, index)
            if read is None or not read[0]:
                return None
            target, index = read
            if target.startswith("/dev/") and target != _NULL_DEVICE:
                return None
            segments[-1].redirects = True
            segments[-1].quoted |= _has_quote(target)
            if operator != "<" and not (operator == ">&" and _DESCRIPTOR.fullmatch(target)):
                segments[-1].writes = True
        else:
            read = _read_word(script, index)
            if read is None:
                return None
            word, index = read
            word_end = index
            segments[-1].words.append(word)
            segments[-1].quoted |= _has_quote(word)
    if any(segment.required and segment.empty() for segment in segments):
        return None
    return segments
