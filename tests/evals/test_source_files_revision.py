"""`source_files_revision` gives an eval one revision of the sources it states."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cayu.evals import ApplicationEvaluator, FinalOutputMatches, source_files_revision
from cayu.evals.workflow_target import WorkflowEvalTargetIdentityV1
from cayu.workflows import WorkflowSpec

_SOURCES = {
    "app.py": "app = 1\n",
    "uv.lock": "version = 1\n",
    "agents/__init__.py": "",
    "agents/support.py": "NAME = 'support'\n",
    "agents/prompts/system.md": "Be brief.\n",
    "evals/agent.py": "SUITE = 'support'\n",
}
_INCLUDE = ("evals/agent.py", "app.py", "uv.lock", "agents")


def _project(root: Path, sources: dict[str, str] = _SOURCES) -> Path:
    for name, text in sources.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    return root


def test_equal_sources_give_one_stable_revision_in_any_checkout(tmp_path) -> None:
    first = source_files_revision(_project(tmp_path / "one"), _INCLUDE)
    second = source_files_revision(str(_project(tmp_path / "deeper" / "two")), _INCLUDE)

    # Pinned: another value would make every stored result incomparable.
    assert first == second
    assert first == "sha256:527eb09d95ec9366085a2ffad9cc65facacf86d76ed8c623bc3b55f55fc29f70"


def test_every_revision_field_accepts_the_result(tmp_path) -> None:
    revision = source_files_revision(_project(tmp_path), _INCLUDE)

    evaluator = ApplicationEvaluator(
        key="check",
        implementation_revision=revision,
        factory=lambda params: FinalOutputMatches("x"),
    )
    identity = WorkflowEvalTargetIdentityV1.create(
        workflow_spec=WorkflowSpec(name="support"),
        implementation_revision=revision,
        result_projector_revision=revision,
        execution_scope_revision=revision,
        application_context={},
        evidence_policy_revision=revision,
        instance_scope="per_trial",
        close_timeout_seconds=1.0,
    )
    assert evaluator.implementation_revision == identity.implementation_revision == revision


def test_order_and_repeats_make_no_difference(tmp_path, monkeypatch) -> None:
    root = _project(tmp_path / "project")
    expected = source_files_revision(root, _INCLUDE)

    assert source_files_revision(root, reversed(_INCLUDE)) == expected
    repeated = [*_INCLUDE, "agents/support.py", root / "agents", "evals/../app.py", "./app.py"]
    assert source_files_revision(root, repeated) == expected
    monkeypatch.chdir(tmp_path)
    assert source_files_revision("project", _INCLUDE) == expected


@pytest.mark.parametrize(
    "changed", ["evals/agent.py", "agents/support.py", "agents/prompts/system.md"]
)
def test_a_changed_source_changes_the_revision(tmp_path, changed) -> None:
    root = _project(tmp_path)
    before = source_files_revision(root, _INCLUDE)
    (root / changed).write_text("changed\n")
    assert source_files_revision(root, _INCLUDE) != before


def test_names_count_and_cannot_be_confused_with_contents(tmp_path) -> None:
    root = _project(tmp_path)
    before = source_files_revision(root, _INCLUDE)
    (root / "agents/support.py").rename(root / "agents/helper.py")
    assert source_files_revision(root, _INCLUDE) != before

    trees = [
        {"p/a": "b", "p/c": "d"},
        {"p/a": "bp/cd"},
        {"p/ab": "", "p/c": "d"},
        {"p/a": "d", "p/c": "b"},
    ]
    revisions = {
        source_files_revision(_project(tmp_path / str(index), tree), ["p"])
        for index, tree in enumerate(trees)
    }
    assert len(revisions) == len(trees)


def test_caches_hidden_files_and_permissions_are_left_out(tmp_path) -> None:
    root = _project(tmp_path)
    before = source_files_revision(root, _INCLUDE)
    _project(
        root,
        {
            "agents/__pycache__/support.cpython-311.pyc": "cache",
            "agents/__pycache__/notes.txt": "cache",
            "agents/old.pyc": "cache",
            "agents/.DS_Store": "finder",
            "agents/.cache/item": "cache",
            "agents/empty/.keep": "",
        },
    )
    (root / "agents/support.py").chmod(0o755)
    assert source_files_revision(root, _INCLUDE) == before
    # Naming a hidden file includes it.
    assert source_files_revision(root, [*_INCLUDE, "agents/.DS_Store"]) != before


@pytest.mark.parametrize("missing", ["agents/gone.py", "gone", "gone/../app.py", "APP.py"])
def test_a_missing_path_is_an_error(tmp_path, missing) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        source_files_revision(_project(tmp_path), [*_INCLUDE, missing])


@pytest.mark.parametrize("path", ["app.py/gone", "app.py/../app.py", "app.py/", "app.py/."])
def test_a_path_through_a_file_is_an_error(tmp_path, path) -> None:
    with pytest.raises(NotADirectoryError, match="goes through a file"):
        source_files_revision(_project(tmp_path), [path])


def test_an_empty_path_does_not_stand_for_the_root(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="empty"):
        source_files_revision(_project(tmp_path), [""])


def test_parent_steps_name_the_file_the_system_opens(tmp_path) -> None:
    root = _project(tmp_path / "project")
    app = source_files_revision(root, ["app.py"])
    (tmp_path / "beside").mkdir()
    (tmp_path / "linked").symlink_to(root, target_is_directory=True)
    for path in (
        "evals/../app.py",
        "../project/app.py",
        f"{tmp_path}/beside/../project/app.py",
        f"{root}/../project/evals/../app.py",
        f"{tmp_path}/linked/../project/app.py",
    ):
        assert source_files_revision(root, [path]) == app
    assert source_files_revision(f"{tmp_path}/linked/../project", ["app.py"]) == app

    # The system opens other/app.py here, not the root's own app.py.
    _project(tmp_path / "other" / "inner")
    (root / "alias").symlink_to(tmp_path / "other" / "inner", target_is_directory=True)
    for path in ("alias/../app.py", root / "alias" / ".." / "app.py"):
        with pytest.raises(ValueError, match="symbolic link"):
            source_files_revision(root, [path])

    # A root spelled through a link and ".." is the directory the system finds.
    elsewhere = _project(tmp_path / "far" / "away", {"app.py": "app = 2\n"})
    (elsewhere / "sub").mkdir()
    (root / "jump").symlink_to(elsewhere / "sub", target_is_directory=True)
    expected = source_files_revision(elsewhere, ["app.py"])
    assert source_files_revision(root / "jump" / "..", ["app.py"]) == expected != app


def test_a_path_outside_the_root_is_an_error(tmp_path) -> None:
    root = _project(tmp_path / "project")
    _project(tmp_path / "project-two")
    for outside in ("../project-two/app.py", tmp_path / "project-two/app.py", "..", "/"):
        with pytest.raises(ValueError, match="outside the root"):
            source_files_revision(root, [outside])


def test_what_holds_no_sources_is_an_error(tmp_path) -> None:
    root = _project(tmp_path, {**_SOURCES, "cached/__pycache__/a.pyc": "cache"})
    (root / "empty").mkdir()
    for name in ("empty", "cached"):
        with pytest.raises(ValueError, match="no files"):
            source_files_revision(root, ["app.py", name])
    with pytest.raises(ValueError, match="at least one"):
        source_files_revision(root, [])
    with pytest.raises(NotADirectoryError):
        source_files_revision(root / "app.py", ["app.py"])
    for one_path in ("agents", Path("agents")):
        with pytest.raises(TypeError, match="iterable of paths"):
            source_files_revision(root, one_path)  # ty: ignore[invalid-argument-type]


def test_links_below_the_root_are_errors_and_a_linked_root_is_not(tmp_path) -> None:
    root = _project(tmp_path / "project")
    expected = source_files_revision(root, _INCLUDE)
    linked = tmp_path / "linked"
    linked.symlink_to(root, target_is_directory=True)
    assert source_files_revision(linked, _INCLUDE) == expected
    # The root and an absolute path may be spelled through different parents.
    assert source_files_revision(root, [linked / name for name in _INCLUDE]) == expected
    assert source_files_revision(linked, [root / name for name in _INCLUDE]) == expected

    (root / "alias.py").symlink_to(root / "app.py")
    (root / "alias").symlink_to(root / "agents", target_is_directory=True)
    for name in ("alias.py", "alias", "alias/support.py"):
        with pytest.raises(ValueError, match="symbolic link"):
            source_files_revision(root, [name])
    for link, target in (("file.py", "app.py"), ("folder", "evals"), ("broken", "gone")):
        path = root / "agents" / link
        path.symlink_to(root / target)
        with pytest.raises(ValueError, match="symbolic link"):
            source_files_revision(root, _INCLUDE)
        path.unlink()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_special_file_is_an_error(tmp_path) -> None:
    root = _project(tmp_path)
    os.mkfifo(root / "agents/pipe")
    with pytest.raises(ValueError, match="regular file"):
        source_files_revision(root, _INCLUDE)
