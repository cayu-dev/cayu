"""Pre-import verification that project checks load source from the checkout, not elsewhere.

Before importing a project's auth target or application/service factories, verify two
things without executing project code:

1. No distribution matching the checkout's own project or local ``uv.lock`` packages is
   installed non-editably or from another checkout in the current Python environment.
2. When a target's top-level module exists in the checkout, Python's active import state
   (``sys.modules`` and ``sys.meta_path``) would resolve it inside the checkout's source
   tree rather than from another directory, virtualenv, or external import hook.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from importlib.machinery import ModuleSpec, PathFinder
from importlib.metadata import Distribution
from pathlib import Path, PurePosixPath
from types import ModuleType
from urllib.parse import urlsplit
from urllib.request import url2pathname

from cayu.cli._serve_readiness import _normalize_name
from cayu.cli.project import (
    _IGNORED_SOURCE_DIRS,
    _is_within_norm,
    _is_within_project_source,
    _norm_real,
    _project_source_roots,
    _read_toml_document,
    _subdir_has_python_file,
)

_IGNORED_UNRECOGNIZED_ROOT_DIRS = frozenset({"tests", "test"})


@dataclass(frozen=True)
class _OwnPackage:
    path: Path
    is_directory_source: bool = False


def installed_project_mismatch(root: Path) -> str | None:
    """Return a reason if an installed distribution would shadow ``root``'s own source."""

    root = root.resolve()
    own = _own_packages(root)
    real_root = _norm_real(root)
    own_dir_norms = {real_root, *(_norm_real(pkg.path) for pkg in own.values())}

    for dist in importlib.metadata.distributions():
        raw_name = _distribution_name(dist)
        dist_name = _normalize_name(raw_name)
        direct_url_text = _read_direct_url(dist)
        url_path, editable = _local_source(direct_url_text)
        location = _distribution_location(dist)

        if dist_name is not None and dist_name in own:
            own_pkg = own[dist_name]
            expected_dir = own_pkg.path
            if _is_in_tree_egg_info(dist, expected_dir):
                continue
            label = raw_name or dist_name
            if not editable or url_path is None:
                if own_pkg.is_directory_source:
                    return (
                        f"Local package {label!r} is installed non-editably at {location}, "
                        f"so Python may load the installed copy instead of the source files in "
                        f"{expected_dir}. Mark {label!r} with `editable = true` in pyproject.toml "
                        f"and run `uv sync` in {root}, then check again."
                    )
                return (
                    f"Project distribution {label!r} is installed non-editably at {location}, "
                    f"so Python may load the installed copy instead of the source files in "
                    f"{root}. Run `uv sync` in {root} so the project is installed editably, "
                    "then check again."
                )
            if _norm_real(url_path) != _norm_real(expected_dir):
                return (
                    f"Project distribution {label!r} is installed editably from {url_path}, "
                    f"not from {expected_dir}, so Python may load another checkout instead of "
                    f"the source files in {root}. Run `uv sync` in {root}, then check again."
                )
            for entry_path in _pth_directory_entries(dist):
                if not _is_within_project_source(entry_path, expected_dir):
                    return (
                        f"Project distribution {label!r} has a .pth entry pointing to "
                        f"{entry_path}, outside {expected_dir}, so Python may load code from "
                        f"outside {root}. Run `uv sync` in {root}, then check again."
                    )
        elif url_path is not None and not editable and _norm_real(url_path) in own_dir_norms:
            label = raw_name or "an installed distribution"
            return (
                f"Distribution {label!r} at {location} was installed non-editably from "
                f"{url_path}, so Python may load that installed copy instead of the source "
                f"files in {root}. Run `uv sync` in {root}, then check again."
            )

    return None


def target_origin_mismatch(root: Path, target: str) -> str | None:
    """Return a reason if ``target``'s top-level local module would resolve outside ``root``.

    Must be called inside ``project_context(root)`` before ``load_target`` executes any
    target code. Inspects ``sys.modules`` and ``sys.meta_path`` using top-level
    ``find_spec(top, None)``, which never executes target module code.
    """

    if ":" not in target:
        return None
    module_name = target.partition(":")[0].strip()
    if not module_name:
        return None
    top = module_name.partition(".")[0]
    if (
        not top
        or top == "cayu"
        or top in sys.stdlib_module_names
        or top in sys.builtin_module_names
    ):
        return None

    root = root.resolve()
    source_roots = _project_source_roots(root)
    if not _top_module_exists_in_root(root, top, source_roots=source_roots):
        return None

    outside = _resolved_outside_root(root, module_name, source_roots=source_roots)
    if outside is None:
        return None
    return (
        f"Target {target!r} would load module {top!r} from {outside} instead of the "
        f"source files in {root}. Run the check in an environment without another copy "
        f"of {top!r} shadowing {root}."
    )


def _own_packages(root: Path) -> dict[str, _OwnPackage]:
    own: dict[str, _OwnPackage] = {}
    pyproject = _read_toml_document(root / "pyproject.toml")
    project = pyproject.get("project")
    if isinstance(project, Mapping):
        project_name = _normalize_name(project.get("name"))
        if project_name:
            own[project_name] = _OwnPackage(path=root)

    lock = _read_toml_document(root / "uv.lock")
    packages = lock.get("package")
    if isinstance(packages, list):
        for package in packages:
            if not isinstance(package, Mapping):
                continue
            pkg_name = _normalize_name(package.get("name"))
            source = package.get("source")
            if not pkg_name or not isinstance(source, Mapping):
                continue
            raw_path = source.get("editable")
            is_directory_source = False
            if not isinstance(raw_path, str):
                raw_path = source.get("directory")
                is_directory_source = True
            if not isinstance(raw_path, str):
                continue
            try:
                expected = (root / raw_path).resolve()
            except OSError:
                continue
            if _is_within_norm(expected, root):
                own.setdefault(
                    pkg_name,
                    _OwnPackage(path=expected, is_directory_source=is_directory_source),
                )
    return own


def _distribution_name(dist: Distribution) -> str | None:
    try:
        name = dist.name
    except Exception:
        name = None
    if isinstance(name, str) and name:
        return name
    try:
        metadata = dist.metadata
        if metadata is not None:
            raw = metadata["Name"]
            if isinstance(raw, str) and raw:
                return raw
    except Exception:
        pass
    return None


def _read_direct_url(dist: Distribution) -> str | None:
    try:
        return dist.read_text("direct_url.json")
    except Exception:
        return None


def _distribution_location(dist: Distribution) -> str:
    try:
        located = dist.locate_file("")
        if isinstance(located, (str, os.PathLike)):
            text = os.fspath(located)
            if text:
                return text
        elif located is not None:
            text = str(located)
            if text:
                return text
    except Exception:
        pass
    raw_path = getattr(dist, "_path", None)
    if raw_path is not None:
        try:
            text = os.fspath(raw_path)
            if text:
                return text
        except TypeError:
            pass
    return "the current Python environment"


def _is_in_tree_egg_info(dist: Distribution, expected_dir: Path) -> bool:
    raw_path = getattr(dist, "_path", None)
    if raw_path is None:
        return False
    try:
        path = Path(os.fspath(raw_path))
    except TypeError:
        return False
    return path.suffix == ".egg-info" and _is_within_project_source(path, expected_dir)


def _local_source(direct_url: str | None) -> tuple[str | None, bool]:
    try:
        origin = json.loads(direct_url or "{}")
        url = urlsplit(origin["url"])
        dir_info = origin.get("dir_info")
        editable = isinstance(dir_info, Mapping) and dir_info.get("editable") is True
    except (AttributeError, KeyError, TypeError, ValueError):
        return None, False
    if url.scheme != "file":
        return None, False
    if url.netloc and url.netloc.lower() != "localhost":
        path = url2pathname(f"//{url.netloc}{url.path}")
    else:
        path = url2pathname(url.path)
    if not path:
        return None, False
    return path, editable


def _pth_directory_entries(dist: Distribution) -> Iterator[Path]:
    try:
        files = dist.files
    except Exception:
        files = None
    for file_entry in files or ():
        parts = PurePosixPath(str(file_entry).replace("\\", "/")).parts
        if len(parts) != 1 or not parts[0].endswith(".pth"):
            continue
        try:
            located = dist.locate_file(file_entry)
            pth_path = Path(
                os.fspath(located) if isinstance(located, (str, os.PathLike)) else str(located)
            )
            text = pth_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError, TypeError, ValueError):
            continue
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "import ", "import\t")):
                continue
            yield Path(os.path.abspath(pth_path.parent / line.rstrip()))


def _top_module_exists_in_root(root: Path, top: str, *, source_roots: tuple[Path, ...]) -> bool:
    for source_root in source_roots:
        if (source_root / f"{top}.py").is_file():
            return True
        candidate = source_root / top
        if (
            candidate.is_dir()
            and top not in _IGNORED_SOURCE_DIRS
            and not (candidate / "pyvenv.cfg").is_file()
            and _subdir_has_python_file(candidate)
        ):
            return True

    root_norm = _norm_real(root)
    checked_non_root = {
        _norm_real(source_root)
        for source_root in source_roots
        if _norm_real(source_root) != root_norm
    }
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        current_norm = _norm_real(current_path)
        if current_norm != root_norm:
            if f"{top}.py" in filenames:
                return True
            if (
                top in dirnames
                and top not in _IGNORED_SOURCE_DIRS
                and not (current_path / top / "pyvenv.cfg").is_file()
                and _subdir_has_python_file(current_path / top)
            ):
                return True
        pruned: list[str] = []
        for name in dirnames:
            if (
                name.startswith(".")
                or name in _IGNORED_SOURCE_DIRS
                or name in _IGNORED_UNRECOGNIZED_ROOT_DIRS
                or name.endswith((".egg-info", ".dist-info"))
            ):
                continue
            child = current_path / name
            if _norm_real(child) in checked_non_root:
                continue
            if (child / "pyvenv.cfg").is_file():
                continue
            if (child / "__init__.py").is_file():
                continue
            pruned.append(name)
        dirnames[:] = pruned
    return False


def _prefix_exists_in_root(
    root: Path, prefix_parts: tuple[str, ...], *, source_roots: tuple[Path, ...]
) -> bool:
    for source_root in source_roots:
        candidate = source_root.joinpath(*prefix_parts)
        if candidate.with_suffix(".py").is_file():
            return True
        if (
            candidate.is_dir()
            and not (candidate / "pyvenv.cfg").is_file()
            and _subdir_has_python_file(candidate)
        ):
            return True

    root_norm = _norm_real(root)
    checked_non_root = {
        _norm_real(source_root)
        for source_root in source_roots
        if _norm_real(source_root) != root_norm
    }
    for current, dirnames, _filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        if _norm_real(current_path) != root_norm:
            candidate = current_path.joinpath(*prefix_parts)
            if candidate.with_suffix(".py").is_file():
                return True
            if (
                candidate.is_dir()
                and not (candidate / "pyvenv.cfg").is_file()
                and _subdir_has_python_file(candidate)
            ):
                return True
        pruned: list[str] = []
        for name in dirnames:
            if (
                name.startswith(".")
                or name in _IGNORED_SOURCE_DIRS
                or name in _IGNORED_UNRECOGNIZED_ROOT_DIRS
                or name.endswith((".egg-info", ".dist-info"))
            ):
                continue
            child = current_path / name
            if _norm_real(child) in checked_non_root:
                continue
            if (child / "pyvenv.cfg").is_file():
                continue
            if (child / "__init__.py").is_file():
                continue
            pruned.append(name)
        dirnames[:] = pruned
    return False


def _is_namespace_spec(spec: ModuleSpec) -> bool:
    return (
        getattr(spec, "origin", None) in (None, "namespace")
        and not getattr(spec, "has_location", False)
        and bool(_spec_search_locations(spec))
    )


def _is_namespace_module(module: ModuleType) -> bool:
    if getattr(module, "__file__", None) is not None:
        return False
    spec = getattr(module, "__spec__", None)
    if spec is not None and getattr(spec, "origin", None) not in (None, "namespace"):
        return False
    return bool(_namespace_search_locations(module))


def _spec_search_locations(spec: ModuleSpec) -> list[str]:
    locations: list[str] = []
    search_locations = getattr(spec, "submodule_search_locations", None)
    if search_locations is not None:
        for loc in search_locations:
            if isinstance(loc, (str, os.PathLike)):
                text = os.fspath(loc)
                if text and text not in locations:
                    locations.append(text)
    return locations


def _namespace_search_locations(module: ModuleType) -> list[str]:
    locations: list[str] = []
    spec = getattr(module, "__spec__", None)
    if spec is not None:
        locations.extend(_spec_search_locations(spec))
    module_path = getattr(module, "__path__", None)
    if module_path is not None:
        for loc in module_path:
            if isinstance(loc, (str, os.PathLike)):
                text = os.fspath(loc)
                if text and text not in locations:
                    locations.append(text)
    return locations


def _find_spec_in_portion(prefix: str, portion: str) -> ModuleSpec | None:
    """Resolve ``prefix`` inside one namespace ``portion`` without touching ``sys.modules``."""

    finder = None
    for hook in sys.path_hooks:
        try:
            finder = hook(portion)
        except ImportError:
            continue
        break
    if finder is None:
        return None
    find_spec = getattr(finder, "find_spec", None)
    if find_spec is None:
        return None
    try:
        return find_spec(prefix)
    except Exception:
        return None


def _prefix_should_flag_outside(
    root: Path,
    prefix_parts: tuple[str, ...],
    has_local_portion: bool,
    *,
    source_roots: tuple[Path, ...],
) -> bool:
    if not has_local_portion:
        return True
    return _prefix_exists_in_root(root, prefix_parts, source_roots=source_roots)


def _resolve_namespace_outside_root(
    root: Path,
    parts: tuple[str, ...],
    portions: list[str],
    *,
    source_roots: tuple[Path, ...],
) -> str | None:
    has_local_portion = any(_is_within_project_source(loc, root) for loc in portions)
    current_portions = list(portions)
    for idx in range(1, len(parts)):
        prefix_parts = parts[: idx + 1]
        prefix = ".".join(prefix_parts)
        existing_sub = sys.modules.get(prefix)
        if existing_sub is not None:
            if _is_namespace_module(existing_sub):
                current_portions = _namespace_search_locations(existing_sub)
                continue
            locations = _module_locations(existing_sub)
            for loc in locations:
                if not _is_within_project_source(loc, root):
                    if _prefix_should_flag_outside(
                        root, prefix_parts, has_local_portion, source_roots=source_roots
                    ):
                        return loc
                    return None
            if not locations:
                spec = getattr(existing_sub, "__spec__", None)
                if getattr(spec, "origin", None) not in ("built-in", "frozen"):
                    return f"loaded module {prefix!r}"
            return None

        next_namespace_portions: list[str] = []
        for portion in current_portions:
            sub_spec = _find_spec_in_portion(prefix, portion)
            if sub_spec is None:
                continue
            if _is_namespace_spec(sub_spec):
                for loc in _spec_search_locations(sub_spec):
                    if loc not in next_namespace_portions:
                        next_namespace_portions.append(loc)
                continue
            locations = _spec_locations(sub_spec)
            for loc in locations:
                if not _is_within_project_source(loc, root):
                    if _prefix_should_flag_outside(
                        root, prefix_parts, has_local_portion, source_roots=source_roots
                    ):
                        return loc
                    return None
            return None

        if not next_namespace_portions:
            break
        current_portions = next_namespace_portions

    if not has_local_portion or (
        len(parts) == 1
        or (
            not any(_is_within_project_source(loc, root) for loc in current_portions)
            and _prefix_exists_in_root(root, parts, source_roots=source_roots)
        )
    ):
        for loc in current_portions:
            if not _is_within_project_source(loc, root):
                return loc
    return None


def _resolved_outside_root(
    root: Path, module_name: str, *, source_roots: tuple[Path, ...]
) -> str | None:
    parts = tuple(part for part in module_name.split(".") if part)
    if not parts:
        return None
    top = parts[0]
    existing = sys.modules.get(top)
    if existing is not None:
        if _is_namespace_module(existing):
            return _resolve_namespace_outside_root(
                root, parts, _namespace_search_locations(existing), source_roots=source_roots
            )
        locations = _module_locations(existing)
        for loc in locations:
            if not _is_within_project_source(loc, root):
                return loc
        if not locations:
            spec = getattr(existing, "__spec__", None)
            if getattr(spec, "origin", None) not in ("built-in", "frozen"):
                return f"loaded module {top!r}"
        return None

    spec: ModuleSpec | None = None
    finder_used: object = None
    for finder in list(sys.meta_path):
        find_spec = getattr(finder, "find_spec", None)
        if find_spec is None:
            continue
        try:
            spec = find_spec(top, None)
        except Exception:
            spec = None
        if spec is not None:
            finder_used = finder
            break
    if spec is None:
        return None
    if getattr(spec, "origin", None) in ("built-in", "frozen"):
        return None
    if _is_namespace_spec(spec):
        return _resolve_namespace_outside_root(
            root, parts, _spec_search_locations(spec), source_roots=source_roots
        )
    locations = _spec_locations(spec)
    for loc in locations:
        if not _is_within_project_source(loc, root):
            return loc
    if not locations and finder_used is not PathFinder:
        return f"import finder {type(finder_used).__name__}"
    return None


def _spec_locations(spec: ModuleSpec) -> list[str]:
    locations: list[str] = []
    origin = getattr(spec, "origin", None)
    if (
        isinstance(origin, str)
        and origin not in ("built-in", "frozen", "namespace")
        and (getattr(spec, "has_location", False) or os.path.isabs(origin))
    ):
        locations.append(origin)
    search_locations = getattr(spec, "submodule_search_locations", None)
    if search_locations is not None:
        for loc in search_locations:
            if isinstance(loc, (str, os.PathLike)):
                text = os.fspath(loc)
                if text and text not in locations:
                    locations.append(text)
    return locations


def _module_locations(module: ModuleType) -> list[str]:
    locations: list[str] = []
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, str) and module_file:
        locations.append(module_file)
    spec = getattr(module, "__spec__", None)
    if spec is not None:
        for loc in _spec_locations(spec):
            if loc not in locations:
                locations.append(loc)
    module_path = getattr(module, "__path__", None)
    if module_path is not None:
        for loc in module_path:
            if isinstance(loc, (str, os.PathLike)):
                text = os.fspath(loc)
                if text and text not in locations:
                    locations.append(text)
    return locations
