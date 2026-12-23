"""The command summary ``runner.exec.started`` records: program names and one effect class.

The class comes from a fixed table, never from argument text, and a program the
table doesn't list is recorded only under a static secret scope.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from cayu._command_summary import (
    project_command_summary,
    stored_command_summary,
    summarize_command,
)
from cayu.events import EventType
from cayu.execution_units import ToolRoundIdentity
from cayu.runners.base import ExecCommand
from cayu.runtime._tool_identity import tool_idempotency_key
from cayu.runtime._tool_invocation.evidence import InvocationEvidence
from cayu.vaults.redaction import SecretRedactor

_TOKEN = "ghp_FAKETOKEN0123456789abcdef"
_PUSHES = [
    f"https://deploy:{_TOKEN}@example.invalid/x.git",
    "https://user:hunter2plainpass@example.invalid/x.git",
]


def _summary(command: ExecCommand) -> tuple[list[str], str]:
    summary = summarize_command(command)
    return [program.name for program in summary.programs], summary.effect_class


@pytest.mark.parametrize(
    ("shell", "programs", "effect_class"),
    [
        ("git push origin main", ["git"], "push"),
        ("npm test && git push", ["npm", "git"], "push"),
        ("FOO=x git push", ["git"], "push"),
        ("ls | grep x", ["ls", "grep"], "read_only"),
        ("ls -la; cat README.md | grep cayu", ["ls", "cat", "grep"], "read_only"),
        ("git status && git log --oneline", ["git"], "read_only"),
        ("mkdir out && cp a out/", ["mkdir", "cp"], "local_write"),
        ("ls > listing.txt", ["ls"], "local_write"),
        ("ls 2>&1 | wc -l", ["ls", "wc"], "read_only"),
        ("echo hi >> out; > empty", ["echo"], "local_write"),
        ("cat < input", ["cat"], "read_only"),
        ("git add . && git commit -m msg", ["git"], "local_write"),
        ("curl -s https://example.invalid", ["curl"], "network"),
        ("git -C repo -c user.name=x fetch origin", ["git"], "network"),
        ("cat a; rsync a host:b", ["cat", "rsync"], "network"),
        ("npm publish", ["npm"], "push"),
        ("docker build . && docker push image", ["docker"], "push"),
        ("twine upload dist/*", ["twine"], "push"),
        ("cargo publish", ["cargo"], "push"),
        ("npm test &&\n  git push\n\nls;", ["npm", "git", "ls"], "push"),
        # Assignments and wrappers in their simplest form are looked through.
        ("GIT_TRACE=1 sudo nice -n 10 timeout 5s git push", ["git"], "push"),
        ("env A=1 nohup git pull", ["git"], "network"),
        ("nice rm x", ["rm"], "local_write"),
        ("ls | xargs rm", ["ls", "rm"], "local_write"),
        # A quote anywhere in a command makes its class unknown; push still wins.
        ('git "push" origin', ["git"], "unknown"),
        ("git commit -m 'x; rm y' && git push", ["git"], "push"),
        ("ls 'a b'", ["ls"], "unknown"),
        ("ls > 'out file'", ["ls"], "unknown"),
        # Anything the table doesn't cover is unknown, and push still wins over it.
        ("./deploy-tool --token x", ["deploy-tool"], "unknown"),
        ("docker run image", ["docker"], "unknown"),
        ("git --no-pager log", ["git"], "unknown"),
        ("./deploy-tool --token x; git push", ["deploy-tool", "git"], "push"),
        ("sh -c 'git push'", ["sh"], "unknown"),
        # A read-only program's option that runs or writes makes it unknown.
        ("find . -name '*.tmp' -delete", ["find"], "unknown"),
        ("rg --pre=./decode pattern", ["rg"], "unknown"),
        ("git diff --output=patch", ["git"], "unknown"),
        ('find . "-delete"', ["find"], "unknown"),
        ('cat "-"', ["cat"], "unknown"),
        ("find . -de''lete", ["find"], "unknown"),
        ("git -c diff.external=./x diff", ["git"], "unknown"),
        ("rg --hostname-bin=./x --hyperlink-format=default pattern", ["rg"], "unknown"),
        # So do arguments the table can't see: a glob can expand to a file named
        # ``-delete``, and ``xargs`` appends its input.
        ("find * -maxdepth 0", ["find"], "unknown"),
        ("git diff -- src/*.py", ["git"], "unknown"),
        ("echo -delete | xargs find .", ["echo", "find"], "unknown"),
        ("echo --pre=./x | xargs rg pattern", ["echo", "rg"], "unknown"),
        ("ls *.py | xargs grep -n x", ["ls", "grep"], "read_only"),
        # So does an assignment, which can change what the program runs.
        ("GIT_EXTERNAL_DIFF=./x git diff", ["git"], "unknown"),
        ("env LD_PRELOAD=x.so cat f", ["cat"], "unknown"),
        ("PATH=.\nls", ["ls"], "unknown"),
        # A redirect to a file writes; duplicating a descriptor doesn't.
        ("echo x >& out", ["echo"], "local_write"),
        ("echo x >& 2; echo y >&-", ["echo"], "read_only"),
        ("ls 2> err 3>&1", ["ls"], "local_write"),
        ("echo x >&12", ["echo"], "local_write"),
        ("git status 2>/dev/null", ["git"], "local_write"),
        ("echo x >&99999999999", ["echo"], "local_write"),
        # A quoted separator is not a command.
        ("echo 'a; git push' \"b | rm\"", ["echo"], "unknown"),
        # Git options that run another program.
        ("git log --show-signature -1", ["git"], "unknown"),
        ("git diff --ext-diff", ["git"], "unknown"),
        ("git log -p --textconv", ["git"], "unknown"),
        # Only a bare word or a system bin path names the table's program or a
        # wrapper; any other path is the workload's own file.
        ("/usr/bin/git push", ["git"], "push"),
        ("/bin/ls; /usr/local/bin/rg x", ["ls", "rg"], "read_only"),
        ("/usr/bin/env git push", ["git"], "push"),
        ("script/test", ["test"], "unknown"),
        ("./test --deploy", ["test"], "unknown"),
        ("bin/cat x", ["cat"], "unknown"),
        ("./rm x", ["rm"], "unknown"),
        ("/opt/tools/git push", ["git"], "unknown"),
        ("/usr//bin/git status", ["git"], "unknown"),
        ("./env hunter2plainpass", ["env"], "unknown"),
        ("./env git push", ["env"], "unknown"),
        ("./scripts/timeout 5 prodpassword", ["timeout"], "unknown"),
    ],
)
def test_plain_shell_commands_are_classified_from_the_table(shell, programs, effect_class) -> None:
    assert _summary(ExecCommand.bash(shell)) == (programs, effect_class)


@pytest.mark.parametrize(
    "shell",
    [
        # Substitutions, expansions and escapes.
        "echo $(cat secretword); git push",
        "echo `secretword`; git push",
        'echo "`secretword`"',
        "$TOOL --flag",
        "echo ${msg:-a; secretword}",
        "echo $'it\\'s ; secretword'",
        'echo $"secretword"',
        "git push \\\n secretword",
        "g\\it push",
        # Process substitution, subshells, groups, functions and arithmetic.
        "diff <(secretword a) b",
        "tee >(secretword) < x",
        "(secretword); git push",
        "{ secretword; }; git push",
        "f() { git push; }; secretword",
        "f () { git push; }",
        "(( secretword = 1 ))",
        "ARR=(secretword b); git push",
        "declare -a A=(secretword)",
        "rm !(secretword)",
        "echo {secretword,b}",
        # Keywords, tests and builtins that run or define other commands.
        "if true; then git push; fi",
        "for f in secretword; do ls; done",
        "while secretword; do ls; done",
        "case x in a) ls;; secretword) ls;; esac",
        "! git push",
        "[[ -z a || secretword = b ]] && git push",
        "time git push",
        "coproc secretword",
        "eval secretword",
        "exec secretword",
        "command secretword",
        "builtin secretword",
        "source secretword",
        ". secretword",
        "alias x=secretword",
        "trap secretword EXIT",
        "function f { secretword; }",
        "sudo --user deploy exec -a name git push",
        # A wrapper with any other option or operand.
        "sudo -u ci git push",
        "sudo --unlisted secretword git push",
        "sudo -- git push",
        "env -u HOME git pull",
        "env -S 'secretword x'",
        "env -i secretword",
        "nice --adjustment=5 secretword",
        "nice -n ls secretword",
        "nice -10 secretword",
        "timeout -s KILL 10 git push",
        "timeout 1.5 secretword",
        "timeout ls secretword",
        "xargs -0 -n 1 rm",
        "xargs -i secretword",
        "nohup -- secretword",
        # Non-ASCII or over-long program words.
        "gît push",
        "\uff47it push",
        "²ls",
        "a/" * 130 + "ls",
        # Comments, heredocs, here-strings and other redirects.
        "git push # secretword",
        "cat <<EOF\nsecretword\nEOF",
        "cat <<< secretword",
        "echo hi &> out",
        "ls >| out",
        "cat <&3",
        "cat <> f",
        "echo hi |& secretword",
        # Quoted or unusual program words, background and empty commands.
        "'secretword' arg",
        '"/usr/bin/git" push',
        "~/secretword",
        "secretword* x",
        "sleep 30 & git push",
        "; git push",
        "git push &&",
        "ls | | wc",
        "ls >",
        "echo 'unclosed",
        # A wrapper value that isn't valid fails the wrapper, so the next word is no program.
        "sudo -h secretword x",
        "timeout secretword git push",
        "timeout -s secretword 5 x",
        "nice -n secretword x",
        "xargs -n secretword x",
        "sudo -C secretword x",
        # Bash reads these digits as a word, not a descriptor.
        "99999999999999999999>out secretword x",
        "\u00b2>out secretword x",
        # So does ``sh`` (dash), where only one digit names a descriptor.
        "12>/dev/null secretword x",
        "ls 2> err 10>&1",
        # Bash opens ``/dev/tcp`` and ``/dev/udp`` paths as connections.
        "cat </dev/tcp/example.invalid/80",
        "echo x >/dev/udp/example.invalid/53",
    ],
)
def test_any_other_shell_syntax_is_unknown_with_no_names(shell) -> None:
    assert _summary(ExecCommand.bash(shell)) == ([], "unknown")


def test_process_commands_are_classified_by_their_program_and_subcommand() -> None:
    assert _summary(ExecCommand.process("/usr/bin/git", "status")) == (["git"], "read_only")
    assert _summary(ExecCommand.process("env", "A=1", "curl", "x")) == (["curl"], "network")
    assert _summary(ExecCommand.process("./deploy-tool", "--token", "x")) == (
        ["deploy-tool"],
        "unknown",
    )
    # A shell's own word is not a program.
    assert _summary(ExecCommand.process("sh", "-c", "git push")) == (["sh"], "unknown")
    # The first word is the program; shell words and assignments are a shell's.
    assert _summary(ExecCommand.process("A=1", "secretword")) == ([], "unknown")
    assert _summary(ExecCommand.process("if", "secretword")) == ([], "unknown")
    assert _summary(ExecCommand.process("timeout", "5", "git", "push")) == (["git"], "push")
    assert _summary(ExecCommand.process("timeout", "secretword", "git", "push")) == (
        [],
        "unknown",
    )
    assert _summary(ExecCommand.process("sudo", "-h", "secretword")) == ([], "unknown")
    assert _summary(ExecCommand.process("sudo", "--unlisted", "secretword")) == ([], "unknown")
    # A process's words are never globs.
    assert _summary(ExecCommand.process("find", ".", "-name", "*.py")) == (["find"], "read_only")
    assert _summary(ExecCommand.process("xargs", "find", ".")) == (["find"], "unknown")


def test_a_path_outside_the_system_bin_directories_is_an_unlisted_program() -> None:
    assert _summary(ExecCommand.process("./script/test")) == (["test"], "unknown")
    assert _summary(ExecCommand.process("./env", "git", "push")) == (["env"], "unknown")
    assert _summary(ExecCommand.process("/usr/bin/git", "status")) == (["git"], "read_only")
    clean = SecretRedactor()
    for command in (
        ExecCommand.bash("script/test"),
        ExecCommand.bash("./rm x"),
        ExecCommand.bash("./env hunter2plainpass"),
        ExecCommand.process("./script/test"),
    ):
        summary = summarize_command(command)
        assert [program.listed for program in summary.programs] == [False]
        assert project_command_summary(summary, show_unlisted=False, redactor=clean) == {
            "programs": [],
            "effect_class": "unknown",
            "programs_withheld": True,
        }
        assert "hunter2plainpass" not in json.dumps(
            project_command_summary(summary, show_unlisted=True, redactor=clean)
        )
    # A name used both as the table's program and as a workload file is unlisted.
    mixed = summarize_command(ExecCommand.bash("git status; ./git push"))
    assert [(program.name, program.listed) for program in mixed.programs] == [("git", False)]


def test_environment_overrides_count_as_assignments() -> None:
    def overridden(command: ExecCommand) -> str:
        return summarize_command(command, env_overrides=True).effect_class

    assert overridden(ExecCommand.process("git", "log", "-1")) == "unknown"
    assert overridden(ExecCommand.bash("cat README.md")) == "unknown"
    assert overridden(ExecCommand.bash("git push")) == "push"
    assert overridden(ExecCommand.bash("rm x")) == "local_write"
    assert summarize_command(ExecCommand.process("git", "log", "-1")).effect_class == "read_only"


def test_programs_are_deduplicated_and_capped_at_eight() -> None:
    summary = summarize_command(ExecCommand.bash("; ".join(f"tool{n}" for n in range(10)) + "; ls"))
    assert [program.name for program in summary.programs] == [f"tool{n}" for n in range(8)]
    assert summary.truncated is True
    projected = project_command_summary(summary, show_unlisted=True, redactor=SecretRedactor())
    assert projected["programs_withheld"] is True


@pytest.mark.parametrize("url", _PUSHES)
@pytest.mark.parametrize("kind", ["shell", "process"])
def test_a_secret_in_an_argument_never_reaches_the_summary(kind, url) -> None:
    command = (
        ExecCommand.bash(f"git push {url} main")
        if kind == "shell"
        else ExecCommand.process("git", "push", url, "main")
    )
    for scope_static in (True, False):
        projected = project_command_summary(
            summarize_command(command), show_unlisted=scope_static, redactor=SecretRedactor()
        )
        assert projected == {
            "programs": ["git"],
            "effect_class": "push",
            "programs_withheld": False,
        }
        rendered = json.dumps(projected)
        assert _TOKEN not in rendered and "hunter2plainpass" not in rendered
        assert "example.invalid" not in rendered


def test_an_unlisted_name_is_shown_only_under_a_static_scope_and_when_clean() -> None:
    summary = summarize_command(ExecCommand.bash("./deploy-tool; git push"))
    clean = SecretRedactor()
    assert project_command_summary(summary, show_unlisted=True, redactor=clean) == {
        "programs": ["deploy-tool", "git"],
        "effect_class": "push",
        "programs_withheld": False,
    }
    withheld = {"programs": ["git"], "effect_class": "push", "programs_withheld": True}
    assert project_command_summary(summary, show_unlisted=False, redactor=clean) == withheld
    # A registered secret equal to the name, or a credential shape, is withheld too.
    assert (
        project_command_summary(summary, show_unlisted=True, redactor=SecretRedactor("deploy-tool"))
        == withheld
    )
    shaped = summarize_command(ExecCommand.process(f"./{_TOKEN}"))
    assert project_command_summary(shaped, show_unlisted=True, redactor=clean) == {
        "programs": [],
        "effect_class": "unknown",
        "programs_withheld": True,
    }


def test_a_reader_keeps_only_known_classes_and_well_formed_names() -> None:
    def stored(summary: object) -> dict | None:
        return stored_command_summary({"kind": "shell", "summary": summary})

    assert stored(
        {"programs": ["git", "deploy-tool"], "effect_class": "push", "programs_withheld": False}
    ) == {"programs": ["git", "deploy-tool"], "effect_class": "push", "programs_withheld": False}
    assert stored({"programs": ["git"], "effect_class": "explode"}) is None
    assert stored("git push") is None
    assert stored_command_summary("git push") is None
    assert stored_command_summary({"kind": "shell"}) is None
    assert stored({"programs": ["git", "rm -rf /", 7, "x" * 65], "effect_class": "unknown"}) == {
        "programs": ["git"],
        "effect_class": "unknown",
        "programs_withheld": True,
    }
    assert stored({"programs": "secretword", "effect_class": "push"}) == {
        "programs": [],
        "effect_class": "push",
        "programs_withheld": True,
    }


class _Writer:
    def __init__(self) -> None:
        self.events = []

    async def emit(self, event):
        self.events.append(event)
        return event


@pytest.mark.parametrize(
    ("scope", "programs", "withheld"),
    [
        ("static", ["deploy-tool", "git"], False),
        ("dynamic", ["git"], True),
        # A continued round whose persisted scope is unknown fails closed.
        ("unknown", ["git"], True),
    ],
)
def test_the_started_event_records_the_rounds_scope_projection(scope, programs, withheld) -> None:
    writer = _Writer()
    identity = ToolRoundIdentity(
        model_step_id="mstep_" + "a" * 32,
        model_attempt_id="matt_" + "a" * 32,
        tool_round_id="tround_" + "a" * 32,
    )
    evidence = InvocationEvidence(
        call=SimpleNamespace(
            session=SimpleNamespace(id="session"),
            registered_agent=SimpleNamespace(spec=SimpleNamespace(name="agent")),
            registered_environment=None,
            environment_name=None,
            tool_call=SimpleNamespace(id="call", name="exec_command"),
            idempotency_key=tool_idempotency_key(
                session_id="session", tool_call_id="call", tool_round_id=identity.tool_round_id
            ),
            tool_round_identity=identity,
            approval_id=None,
            input_id=None,
            execution_profile=None,
        ),
        secret_scope=SimpleNamespace(redactor=SecretRedactor()),
        publication=None,
        session_store=None,
        event_writer=writer,
        resolved_redactor_observer=None,
        publish_arguments_as_unavailable=False,
        secret_resolution_scope=scope,
    )
    command = ExecCommand.bash(f"./deploy-tool --token {_TOKEN}; git push {_PUSHES[0]}")
    asyncio.run(
        evidence.observe_runner(
            "started",
            {
                "execution_id": "execution",
                "adapter": "LocalRunner",
                "command": {
                    "kind": "shell",
                    "arguments_state": "available",
                    "preview": "withheld before dispatch",
                    "summary": summarize_command(command),
                },
            },
            0,
        )
    )
    [event] = writer.events
    assert event.type is EventType.RUNNER_EXEC_STARTED
    assert event.payload["command"] == {
        "kind": "shell",
        "arguments_state": "unavailable",
        "summary": {"programs": programs, "effect_class": "push", "programs_withheld": withheld},
    }
    assert _TOKEN not in json.dumps(event.payload)
