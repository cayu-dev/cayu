"""Inspect a checkout without executing Agent or evaluator code."""

from __future__ import annotations

import ast
import os
import stat
import sys
from collections.abc import Iterable, Iterator
from importlib.machinery import all_suffixes
from importlib.util import resolve_name
from pathlib import Path

from cayu.evals.objectives import (
    ProjectImprovementDeclaration,
    ProjectImprovementError,
    _contained,
    _path_key,
    _pointers,
    _problem_path,
    _project_path,
    _resolve_module,
)

# Local state and repository administration are never Agent implementation.
# The host supplies any additional operator-only roots for its own checkout.
_LOCAL_STATE = (".git", ".venv", "venv", ".tox", ".nox", ".cayu", "node_modules", "__pycache__")
OPERATOR_PATHS = (*_LOCAL_STATE, ".github", ".env")


def local_state(relative: str) -> bool:
    """Package installs and repository metadata never belong to a candidate."""
    return any(part in _LOCAL_STATE for part in _path_key(relative).split("/"))


def _imports(path: Path, package: str) -> Iterator[str]:
    """Resolve ordinary Python imports, including imports in package initializers."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                yield from (item.name for item in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), package)
                yield module
                for item in node.names:
                    if item.name == "import_module" and module == "importlib":
                        raise ValueError("dynamic imports")
                    if item.name == "*":
                        # A package can choose more submodules at import time via __all__.
                        raise ValueError("wildcard imports")
                    # from package import name may load a submodule.
                    yield f"{module}.{item.name}"
            elif (isinstance(node, ast.Name) and node.id == "__import__") or (
                isinstance(node, ast.Attribute) and node.attr in {"import_module", "__import__"}
            ):
                raise ValueError("dynamic imports")
    except (ImportError, OSError, SyntaxError, ValueError, RecursionError) as exc:
        raise ProjectImprovementError(
            f"Cannot determine scorer imports in {path.name}. Use explicit, static imports in Python source."
        ) from exc


def _import_roots(root: Path) -> tuple[Path, ...]:
    # Validation also accepts project files found via the interpreter's search
    # path. Never trace installed dependencies in a local virtual environment.
    roots = {root: None, root / "src": None}
    for entry in sys.path:
        if not isinstance(entry, str):
            continue
        path = Path(entry).absolute()
        if path.is_relative_to(root) and not local_state(path.relative_to(root).as_posix()):
            roots[path] = None
    return tuple(roots)


def _reserve_module(root: Path, roots: tuple[Path, ...], module: str, denied: set[str]) -> None:
    # A new package may displace a module or initialize a namespace. Reserve
    # every prefix even under roots with no package directory in the seed.
    for stem in roots:
        for part in module.split("."):
            stem = stem / part
            for suffix in all_suffixes():
                for candidate in (stem.with_suffix(suffix), stem / f"__init__{suffix}"):
                    relative = candidate.relative_to(root).as_posix()
                    # Local state is excluded independently. A hypothetical
                    # venv/__init__ is not an input of a scorer importing venv.
                    if not local_state(relative):
                        denied.add(_project_path(relative, "module import"))


def scorer_dependencies(
    root: Path, scorers: Iterable[str], targets: Iterable[str], denied: set[str]
) -> tuple[str, ...]:
    """Trace local scorer inputs. Only the host can seal and isolate the import environment."""
    roots = _import_roots(root)
    for target in targets:
        _reserve_module(root, roots, target.partition(":")[0], denied)
    pending = {entry.partition(":")[0] for entry in scorers}
    visited: set[str] = set()
    dependencies: set[str] = set()
    while pending:
        module = pending.pop()
        if module in visited:
            continue
        visited.add(module)
        _reserve_module(root, roots, module, denied)
        packages: dict[Path, str] = {}
        _resolve_module(root, module, import_roots=roots, packages=packages, lookups=set())
        for path, package in packages.items():
            relative = path.relative_to(root).as_posix()
            if relative in dependencies:
                continue
            _project_path(relative, "scorer dependency")
            path = _contained(root, relative)
            if path.suffix != ".py" or not path.is_file() or path.stat().st_nlink != 1:
                raise ProjectImprovementError(
                    f"Scorer dependency {relative} must be a regular, unlinked Python source file."
                )
            denied.add(relative)
            dependencies.add(relative)
            pending.update(_imports(path, package))
    return tuple(sorted(dependencies))


def _check_tree(root: Path, name: str, label: str, *, skip_state: bool = False) -> Iterator[str]:
    """Never descend through a link. A second hard link may be outside the checkout."""
    if skip_state and local_state(name):
        return
    try:
        base = _contained(root, name)
    except ProjectImprovementError as exc:
        yield f"{label} {_problem_path(str(exc))}"
        return
    prefix = f"{label} {_problem_path(name)}"
    pending = [base]
    while pending:
        path = pending.pop()
        relative = path.relative_to(root).as_posix()
        if skip_state and local_state(relative):
            continue
        shown = _problem_path(relative)
        try:
            metadata = path.lstat()
            if stat.S_ISDIR(metadata.st_mode):
                # os.scandir on every Python: pathlib's iterdir reaches it only from 3.12.
                with os.scandir(path) as entries:
                    pending.extend(sorted((path / entry.name for entry in entries), reverse=True))
            elif stat.S_ISLNK(metadata.st_mode):
                yield f"{prefix} contains a symbolic link at {shown}."
            elif not stat.S_ISREG(metadata.st_mode):
                yield f"{prefix} contains a non-regular file at {shown}."
            elif metadata.st_nlink != 1:
                yield f"{prefix} contains a hard link at {shown}."
        except FileNotFoundError:
            # Missing named inputs have their own diagnostics. Reserved operator
            # paths need not exist. A disappearing directory member is ambiguous.
            if path != base:
                yield f"{prefix} changed during validation at {shown}."
        except OSError:
            yield f"{prefix} cannot be inspected at {shown}."


def boundary_problems(declaration: ProjectImprovementDeclaration) -> Iterator[str]:
    surface = declaration.objectives.mutable_surfaces
    root = declaration.root
    explicit = surface.scope is not None
    if explicit:
        # No project input may disappear into a directory omitted from the
        # candidate tree. Only implicit local state is safe to skip.
        # The compact boundary stores evaluator-only roots, not each private
        # input beneath them. Validate the declared names before pruning.
        paths = set(declaration.protected_paths).difference(_LOCAL_STATE)
        paths.update(surface.body_paths)
        paths.update(surface.protected_paths)
        paths.update(
            value
            for kind, value in _pointers("improvement", declaration.config.model_dump())
            if kind != "module"
        )
        for relative in sorted(paths):
            if local_state(relative):
                yield f"Path {_problem_path(relative)} lies in local state outside the Agent."
    if surface.scope == "whole_agent":
        yield from _check_tree(root, ".", "project", skip_state=True)
        return
    for relative in surface.body_paths:
        yield from _check_tree(root, relative, "body path", skip_state=explicit)
    for relative in declaration.protected_paths:
        yield from _check_tree(root, relative, "protected path", skip_state=explicit)
