from __future__ import annotations

import json
import os
import py_compile
import shutil
import subprocess
import sys
from dataclasses import replace
from importlib import invalidate_caches
from importlib.machinery import EXTENSION_SUFFIXES, PathFinder
from itertools import combinations, product
from pathlib import Path

import pytest

from cayu.evals import (
    MutableSurfacesV1,
    editing_scope_allows_path,
    load_project_improvement,
    validate_project_improvement,
)
from cayu.evals._improvement_scope import local_state
from cayu.evals.objectives import _has_ambiguous_suffix, _path_within, _paths_overlap, _project_path

_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "improvement_objectives"


def _whole(path: str, *protected: str) -> bool:
    return editing_scope_allows_path(
        path, scope="whole_agent", body_paths=[], protected_paths=protected
    )


def _touch(root: Path, *files: str) -> None:
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    invalidate_caches()  # The finder remembers a folder's listing by its modification time.


def _resolved(root: Path, module: str, search: tuple[str, ...] = (".", "src")) -> str | None:
    """The project file Python's own finder picks from the given import roots, in order."""
    locations = [str(root / entry) for entry in search]
    spec = None
    for part in module.split("."):
        spec = PathFinder.find_spec(part, locations)
        if spec is None:
            return None
        locations = list(spec.submodule_search_locations or ())
    if spec is None or not spec.has_location or spec.origin is None:
        return None
    return Path(spec.origin).relative_to(root).as_posix()


def _found(root: Path, files: list[str], module: str) -> str | None:
    _touch(root, *files)
    return _resolved(root, module)


@pytest.mark.parametrize(
    ("protected", "candidate", "module", "beside"),
    [
        ("pkg/mod.py", "pkg/mod/__init__.py", "pkg.mod", []),
        ("pkg/mod.py", "pkg/mod/__init__.pyc", "pkg.mod", []),
        *(("pkg/mod.py", "pkg/mod" + tag, "pkg.mod", []) for tag in EXTENSION_SUFFIXES),
        *(
            ("pkg/__init__.py", "pkg/__init__" + tag, "pkg", ["pkg/mod.py"])
            for tag in EXTENSION_SUFFIXES
        ),
        # A module file wins over a folder without an initializer.
        ("pkg/mod.py", "pkg.py", "pkg", []),
        ("pkg/graders", "pkg/graders.py", "pkg.graders", ["pkg/graders/rule.py"]),
        # The root is searched before src/, and a regular package wins over a plain folder.
        ("src/pkg/mod.py", "pkg/mod.py", "pkg.mod", []),
        ("src/pkg/mod.py", "pkg/__init__.py", "pkg", ["src/pkg/__init__.py"]),
        ("pkg/mod.py", "src/pkg/mod.py", "pkg.mod", ["src/pkg/__init__.py"]),
        ("pkg", "src/pkg/mod.py", "pkg.mod", ["pkg/mod.py", "src/pkg/__init__.py"]),
    ],
)
def test_a_file_python_finds_in_place_of_a_protected_module_is_refused(
    tmp_path: Path, protected: str, candidate: str, module: str, beside: list[str]
) -> None:
    present = beside if protected in {"pkg", "pkg/graders"} else [protected, *beside]
    before = _found(tmp_path, present, module)
    assert before != candidate
    assert _found(tmp_path, [candidate], module) == candidate
    assert not _whole(candidate, protected)


_TREES = (
    ("agent.py", "pkg/mod.py", "pkg/sub/deep.py", "src/lib.py", "src/other/mod.py"),
    ("pkg/__init__.py", "pkg/mod.py", "pkg/sub/__init__.py", "pkg/sub/deep.py"),
    ("src/lib.py", "src/pkg/__init__.py", "src/pkg/mod.py", "src/pkg/sub/deep.py"),
    ("src/__init__.py", "src/pkg/mod.py", "src/pkg/sub/deep.py", "pkg/new.py"),
    ("pkg/__init__.py", "pkg/mod.py", "src/pkg/sub/deep.py", "src/lib.py"),
)
_ADDED = tuple(
    folder + name
    for folder in ("", "pkg/", "pkg/sub/", "other/", "src/", "src/pkg/", "src/pkg/sub/")
    for name in (
        *(f"{stem}.py" for stem in ("pkg", "sub", "mod", "deep", "lib", "other", "src", "new")),
        *(f"{stem}{EXTENSION_SUFFIXES[-1]}" for stem in ("pkg", "mod", "lib", "__init__")),
        *(f"{stem}/__init__.py" for stem in ("mod", "deep", "lib", "agent")),
        "__init__.py",
        "__init__.pyc",
        "mod/inner.py",
        "lib/inner.py",
        "notes.txt",
    )
)


@pytest.mark.parametrize("files", _TREES)
def test_python_still_finds_every_protected_module_after_any_allowed_edit(
    tmp_path: Path, files: tuple[str, ...]
) -> None:
    """Ask the finder itself, for each path the tree could protect and each new file."""
    _touch(tmp_path, *files)
    names = set()
    for name in files:
        parts = Path(name).with_suffix("").parts
        parts = parts[:-1] if parts[-1] == "__init__" else parts
        names.update(".".join(p) for p in (parts, parts[1:] if parts[0] == "src" else ()) if p)
    orders = ((".", "src"), ("src", "."))

    def lookups() -> dict:
        return {(n, order): _resolved(tmp_path, n, order) for n in names for order in orders}

    before = lookups()
    assert set(files) <= set(before.values())
    protected = {str(p) for name in files for p in (Path(name), *Path(name).parents)} - {"."}
    displaced = []
    allowed = dict.fromkeys(protected, 0)
    for candidate in _ADDED:
        if candidate in files:
            continue
        missing = [p for p in (tmp_path / candidate).parents if not p.exists()]
        _touch(tmp_path, candidate)
        moved = {before[key] for key, found in lookups().items() if found != before[key]}
        (tmp_path / candidate).unlink()
        for folder in missing:
            folder.rmdir()
        for item in protected:
            if _whole(candidate, item):
                allowed[item] += 1
                lost = [name for name in moved if name and Path(name).is_relative_to(item)]
                displaced.extend((item, candidate, name) for name in lost)
    assert not displaced
    assert all(allowed.values())


def test_cached_bytecode_that_runs_instead_of_a_protected_source_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "mod.py"
    source.write_text("print('candidate')")
    cached = py_compile.compile(
        str(source), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
    )
    source.write_text("print('protected')")
    ran = subprocess.run(
        [sys.executable, "-c", "import mod"], cwd=tmp_path, capture_output=True, check=True
    )
    assert ran.stdout.strip() == b"candidate"
    relative = Path(cached).relative_to(tmp_path).as_posix()
    # The restricted scope that states no `scope` does not refuse every __pycache__.
    for scope in (None, "restricted"):
        assert not editing_scope_allows_path(
            relative, scope=scope, body_paths=["__pycache__"], protected_paths=["mod.py"]
        )


@pytest.mark.parametrize(
    "candidate",
    [
        "pkg/mod.cpython-399-x86_64-linux-gnu.so",
        "pkg/mod.cpython-313-darwin.so",
        "pkg/mod.pypy311-pp73-x86_64-linux-gnu.so",
        "pkg/mod.abi3.so",
        "pkg/mod.pyd",
        "pkg/mod.cp313-win_amd64.pyd",
        "pkg/mod_d.cp313-win_amd64.pyd",
        "pkg/mod.dll",
        "pkg/mod.cpython-313-iphoneos.fwork",
        "pkg/mod.pyw",
        "pkg/mod.pyc",
        "pkg/MOD.SO",
        "PKG/Mod/__INIT__.py",
        "pkg/mod/__init__.abi3.so",
        "pkg/__pycache__/mod.cpython-399.opt-2.pyc",
        "pkg/mod/__pycache__/__init__.cpython-313.pyc",
        "pkg/mod",  # a link by this name would be a package
        "pkg.so",
        "src/pkg.py",
        "src/pkg/mod.abi3.so",
        "src/pkg/__init__.py",
    ],
)
def test_stand_ins_do_not_depend_on_the_checking_interpreter(candidate: str) -> None:
    assert not editing_scope_allows_path(
        candidate, scope=None, body_paths=[candidate], protected_paths=["pkg/mod.py"]
    )
    assert editing_scope_allows_path(
        candidate, scope=None, body_paths=[candidate], protected_paths=["other/thing.py"]
    )


def test_unicode_normalization_does_not_hide_a_stand_in() -> None:
    assert not _whole("pkg/caf\u00e9.so", "pkg/cafe\u0301.py")


def test_neighbours_that_python_does_not_import_instead_stay_editable(tmp_path: Path) -> None:
    for path in (
        "pkg/__init__.py",
        "pkg/mod_test.py",
        "pkg/mod.test.py",
        "pkg/mod.cpython-313.pyc",
        "pkg/mod.pyi",
        "pkg/mod.json",
        "pkg/mod.so.txt",
        "other/mod.so",
        "mod.py",
    ):
        assert _whole(path, "pkg/mod.py"), path
    # A folder without an initializer does not win over the module file.
    inner = "pkg/mod/inner.py"
    assert _found(tmp_path, ["pkg/mod.py", inner], "pkg.mod") == "pkg/mod.py"
    assert _whole(inner, "pkg/mod.py")
    # Modules beside a protected initializer are not the package.
    assert _whole("pkg/new.py", "pkg/__init__.py")
    assert _whole("src/pkg/new.py", "pkg/__init__.py", "pkg.py")


def test_protected_data_reserves_itself_and_a_folder_counts_as_a_package() -> None:
    for path in ("policy.py", "policy/approved.py", "src/policy/rules.py", "policy/new.txt"):
        assert _whole(path, "policy/approved.txt"), path
    assert not _whole("policy/APPROVED.txt", "policy/approved.txt")
    assert not _whole("policy", "policy/approved.txt")
    for path in ("policy/new.txt", "policy.py", "policy.abi3.so", "src/policy/rules.py"):
        assert not _whole(path, "policy"), path
    assert _whole("src/policy/notes.md", "policy")
    assert _whole("policy_notes.py", "policy")


def test_a_protected_import_root_reserves_every_module_name() -> None:
    # The list does not say which modules src/ holds, and the root is searched first.
    for protected in ("src", "SRC", "\u017frc"):  # The long s folds to an ordinary one.
        for path in (
            "policy.py",
            "policy.abi3.so",
            "pkg/__init__.py",
            "pkg/deep/mod.py",
            "src.py",
            "src",
            "src/notes.md",
        ):
            assert not _whole(path, protected), (path, protected)
        for path in ("README.md", "Dockerfile", "prompts/system.md", "web/main.ts", "pkg/a.pyi"):
            assert _whole(path, protected), (path, protected)

    # Its initializer is a file, and reserves only the module `src`.
    assert not _whole("src.py", "src/__init__.py")
    assert _whole("policy.py", "src/__init__.py")
    assert _whole("src/policy.py", "src/__init__.py")

    # A package in it reserves that package under both roots.
    for path in ("pkg.py", "pkg/mod.py", "src/pkg.so", "src.py", "src"):
        assert not _whole(path, "src/pkg"), path
    for path in ("policy.py", "other/pkg.py", "src/policy.py", "pkg/notes.md"):
        assert _whole(path, "src/pkg"), path
    # A folder src/src is an ordinary package.
    assert _whole("policy.py", "src/src")

    # A protected folder at the root reserves its name in src/, and no other module there.
    for path in ("src/policy.py", "src/policy/mod.py", "src"):
        assert not _whole(path, "policy"), path
    for path in ("src/other.py", "src/other/policy.py", "src/policy/notes.md", "src/policy/run"):
        assert _whole(path, "policy"), path


def test_protecting_src_makes_listed_python_files_outside_it_uneditable() -> None:
    def allowed(path: str, *protected: str) -> bool:
        return editing_scope_allows_path(
            path, scope=None, body_paths=["agent.py", "prompts"], protected_paths=protected
        )

    assert not allowed("agent.py", "src")
    assert not allowed("prompts/build.py", "src")
    assert allowed("prompts/system.md", "src")
    # The owner names the modules in src/ instead.
    assert allowed("agent.py", "src/policy.py", "src/rules")
    assert allowed("prompts/build.py", "src/policy.py", "src/rules")


_MALFORMED = (
    "",
    " ",
    ".",
    "..",
    "/abs.py",
    "../up.py",
    "pkg/../x.py",
    "./pkg/x.py",
    "pkg//x.py",
    "pkg/",
    "pkg\\x.py",
    "C:/x.py",
    "pkg/x\0.py",
    "x" * 513,
    None,
    b"pkg/x.py",
    Path("pkg/x.py"),
)


@pytest.mark.parametrize("value", _MALFORMED)
def test_malformed_paths_are_refused_or_reported(value: object) -> None:
    assert _whole(value, "pyproject.toml") is False  # type: ignore[arg-type]
    for lists in (
        {"body_paths": ["pkg", value], "protected_paths": ["pyproject.toml"]},
        {"body_paths": ["pkg"], "protected_paths": ["pyproject.toml", value]},
    ):
        for path in ("pkg/x.py", "/abs.py"):
            with pytest.raises(ValueError):
                editing_scope_allows_path(path, scope="restricted", **lists)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "values",
    [
        {"scope": "whole"},
        {"scope": ["whole_agent"]},
        {"scope": "whole_agent", "body_paths": ["pkg"]},
        {"scope": "whole_agent", "protected_paths": []},
        {"body_paths": "pkg"},
        {"protected_paths": "pyproject.toml"},
        {"protected_paths": {"pyproject.toml"}},
        {"protected_paths": iter(["pyproject.toml"])},
        {"protected_paths": None},
    ],
)
def test_lists_no_declaration_produces_are_reported(values: dict) -> None:
    sealed = {"scope": "restricted", "body_paths": [], "protected_paths": ["pyproject.toml"]}
    with pytest.raises(ValueError):
        editing_scope_allows_path("pkg/x.py", **{**sealed, **values})


def test_contradicting_and_unordered_lists_do_not_widen_the_answer() -> None:
    def allowed(path: str, body: list[str], protected: list[str], scope=None) -> bool:
        return editing_scope_allows_path(
            path, scope=scope, body_paths=body, protected_paths=protected
        )

    # Protection wins, whichever list names the deeper path, and in any order.
    assert not allowed("pkg/x.py", ["pkg/x.py", "pkg"], ["z.py", "pkg", "pkg"])
    assert not allowed("pkg/x.py", ["pkg", "pkg"], ["PKG/x.py."])
    assert allowed("pkg/y.py", ["pkg", "pkg"], ["z.py", "pkg/x.py"])
    # Without body paths only an explicit whole_agent scope allows an edit.
    for scope in (None, "restricted"):
        assert not allowed("pkg/x.py", [], ["pyproject.toml"], scope)
        assert not allowed("pkg/x.py", [], [], scope)
    # A body path matches exactly: a case-sensitive filesystem keeps the other one apart.
    assert not allowed("PKG/x.py", ["pkg"], [])


def _before(path: str, scope: str | None, body: tuple[str, ...], protected: tuple[str, ...]):
    """The rule without stand-ins, written out so that the new one can only be stricter."""
    try:
        _project_path(path, "path")
    except ValueError:
        return False
    if _has_ambiguous_suffix(path) or any(_paths_overlap(path, other) for other in protected):
        return False
    if scope is not None and local_state(path):
        return False
    return scope == "whole_agent" or any(_path_within(path, item) for item in body)


def test_the_method_and_the_function_agree_over_a_generated_table() -> None:
    loaded = load_project_improvement(_EXAMPLE)
    names = ("pkg", "PKG", "src/pkg", "pkg/mod", "src/pkg/mod", "pkg/data", "venv", "x")
    endings = ("", ".py", ".abi3.so", "/__init__.py", "/new.py", "/a.txt", "/__pycache__/m.c.pyc")
    candidates = [*map("".join, product(names, endings)), "../x", "/x", "pkg/", "pkg/mod.py."]
    roots = ("pkg/mod.py", "src", "src/pkg", "pkg/data/a.txt", "pkg/__init__.py")
    protected_lists = [
        ("pyproject.toml", *extra) for size in range(3) for extra in combinations(roots, size)
    ]
    scopes = [("whole_agent", ())] + [
        (scope, body)
        for scope in (None, "restricted")
        for body in ((), ("pkg",), ("pkg/mod", "src/pkg"), ("pkg.py", "x"))
    ]
    allowed = narrowed = 0
    for (scope, body), protected in product(scopes, protected_lists):
        # model_construct keeps a scope of None with no body paths, which validation infers.
        surface = MutableSurfacesV1.model_construct(scope=scope, body_paths=body)
        declaration = replace(
            loaded,
            protected_paths=protected,
            objectives=loaded.objectives.model_copy(update={"mutable_surfaces": surface}),
        )
        sealed = json.loads(
            json.dumps({"scope": scope, "body_paths": body, "protected_paths": protected})
        )
        for path in candidates:
            answer = editing_scope_allows_path(path, **sealed)
            assert declaration.allows_body_path(path) is answer, (path, sealed)
            previous = _before(path, scope, body, protected)
            assert previous or not answer, (path, sealed)
            allowed += answer
            narrowed += previous and not answer
    assert allowed and narrowed


def test_a_body_path_refused_as_a_stand_in_still_loads_and_validates(tmp_path: Path) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    objectives = root / "cayu-objectives.toml"
    text = objectives.read_text()
    assert 'body_paths = ["prompts"]' in text
    objectives.write_text(
        text.replace(
            'body_paths = ["prompts"]',
            'scope = "restricted"\nbody_paths = ["policy.py", "prompts"]\n'
            'protected_paths = ["policy"]',
        )
    )
    (root / "policy.py").touch()
    os.mkdir(root / "policy")
    declaration = load_project_improvement(root)
    assert validate_project_improvement(declaration) == ()
    assert not declaration.allows_body_path("policy.py")
    assert declaration.allows_body_path("prompts/system.md")
