from __future__ import annotations

import importlib
import inspect
import os
import stat
import sys
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from cayu.cli._targets import TargetResolutionError, load_target
from cayu.runtime._session_drives import cut_off_drives
from cayu.runtime.application_lifecycle import DEFAULT_APPLICATION_SHUTDOWN_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.project_control_plane import ProjectControlPlaneContext


@dataclass(frozen=True)
class CayuProject:
    root: Path
    target: str
    service_target: str | None = None
    model_agents: bool = True

    @property
    def factory_targets(self) -> tuple[str, ...]:
        """The ``module:attribute`` targets loading this project imports."""

        return tuple(target for target in (self.target, self.service_target) if target)


@dataclass(frozen=True)
class CayuProjectConfiguration:
    """One discovered ``[tool.cayu]`` table and its filesystem origin."""

    root: Path
    pyproject: Path
    config: dict[str, Any]


@dataclass(frozen=True)
class _ConfiguredCayuProject:
    root: Path
    pyproject: Path
    factory_target: str
    service_factory_target: str | None
    config: dict[str, Any]
    model_agents: bool = True


class ProjectError(Exception):
    """An actionable project discovery or configured-target contract error."""


_INSTALLED_DIR_NAMES = frozenset({"site-packages", "dist-packages"})
_IGNORED_SOURCE_DIRS = frozenset(
    {
        "__pycache__",
        "node_modules",
        ".git",
        ".venv",
        "venv",
        "site-packages",
        "dist-packages",
        "build",
        "dist",
    }
)


def _norm_real(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(path))


def _is_within_norm(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> bool:
    real_path = _norm_real(path)
    real_root = _norm_real(root)
    try:
        return os.path.commonpath((real_path, real_root)) == real_root
    except ValueError:
        return False


def _is_within_project_source(path: str | os.PathLike[str], root: Path) -> bool:
    real_path = Path(os.path.realpath(path))
    real_root = Path(os.path.realpath(root))
    if not _is_within_norm(real_path, real_root):
        return False
    try:
        relative = real_path.relative_to(real_root)
    except ValueError:
        relative = Path(os.path.relpath(_norm_real(real_path), _norm_real(real_root)))
    if any(part.lower() in _INSTALLED_DIR_NAMES for part in relative.parts):
        return False
    current = real_path if real_path.is_dir() else real_path.parent
    real_root_norm = _norm_real(real_root)
    while _is_within_norm(current, real_root) and _norm_real(current) != real_root_norm:
        if (current / "pyvenv.cfg").is_file():
            return False
        parent = current.parent
        if parent == current:
            break
        current = parent
    return True


def _read_toml_document(path: Path) -> dict[str, Any]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _subdir_has_python_file(directory: Path) -> bool:
    for _current, dirnames, filenames in os.walk(directory, followlinks=False):
        if any(name.endswith(".py") for name in filenames):
            return True
        dirnames[:] = [
            name
            for name in dirnames
            if not name.startswith(".") and name not in _IGNORED_SOURCE_DIRS
        ]
    return False


def _directory_has_python_code(directory: Path) -> bool:
    try:
        children = list(directory.iterdir())
    except OSError:
        return False
    for child in children:
        if child.is_file() and child.suffix == ".py" and child.stem.isidentifier():
            return True
    for child in children:
        if (
            child.is_dir()
            and not child.name.startswith(".")
            and child.name not in _IGNORED_SOURCE_DIRS
            and child.name.isidentifier()
            and _subdir_has_python_file(child)
        ):
            return True
    return False


def _project_source_roots(root: Path) -> tuple[Path, ...]:
    """Return ``root`` followed by any configured or ``src/`` Python source roots inside it."""

    root = root.resolve()
    roots: list[Path] = [root]
    seen: set[str] = {_norm_real(root)}

    def add(candidate: Path) -> None:
        try:
            resolved = candidate.resolve()
        except OSError:
            return
        if not resolved.is_dir() or not _is_within_project_source(resolved, root):
            return
        key = _norm_real(resolved)
        if key not in seen:
            seen.add(key)
            roots.append(resolved)

    document = _read_toml_document(root / "pyproject.toml")
    tool = document.get("tool")
    if isinstance(tool, Mapping):
        uv = tool.get("uv")
        build_backend = uv.get("build-backend") if isinstance(uv, Mapping) else None
        module_root = (
            build_backend.get("module-root") if isinstance(build_backend, Mapping) else None
        )
        if isinstance(module_root, str) and module_root.strip():
            add(root / module_root.strip())

        setuptools = tool.get("setuptools")
        if isinstance(setuptools, Mapping):
            package_dir = setuptools.get("package-dir")
            if isinstance(package_dir, Mapping):
                for pkg_name, raw_dir in package_dir.items():
                    if not isinstance(pkg_name, str) or not isinstance(raw_dir, str):
                        continue
                    stripped = raw_dir.strip()
                    if not stripped:
                        continue
                    if pkg_name == "":
                        add(root / stripped)
                    elif "." not in pkg_name:
                        pkg_path = root / stripped
                        if pkg_path.name == pkg_name:
                            add(pkg_path.parent)
            packages = setuptools.get("packages")
            find = packages.get("find") if isinstance(packages, Mapping) else None
            where = find.get("where") if isinstance(find, Mapping) else None
            if isinstance(where, str) and where.strip():
                add(root / where.strip())
            elif isinstance(where, list):
                for entry in where:
                    if isinstance(entry, str) and entry.strip():
                        add(root / entry.strip())

        hatch = tool.get("hatch")
        hatch_build = hatch.get("build") if isinstance(hatch, Mapping) else None
        hatch_targets = hatch_build.get("targets") if isinstance(hatch_build, Mapping) else None
        hatch_wheel = hatch_targets.get("wheel") if isinstance(hatch_targets, Mapping) else None
        wheel_packages = hatch_wheel.get("packages") if isinstance(hatch_wheel, Mapping) else None
        if isinstance(wheel_packages, list):
            for entry in wheel_packages:
                if isinstance(entry, str) and entry.strip():
                    add((root / entry.strip()).parent)

        pdm = tool.get("pdm")
        pdm_build = pdm.get("build") if isinstance(pdm, Mapping) else None
        pdm_dir = pdm_build.get("package-dir") if isinstance(pdm_build, Mapping) else None
        if isinstance(pdm_dir, str) and pdm_dir.strip():
            add(root / pdm_dir.strip())

        poetry = tool.get("poetry")
        poetry_packages = poetry.get("packages") if isinstance(poetry, Mapping) else None
        if isinstance(poetry_packages, list):
            for item in poetry_packages:
                if isinstance(item, Mapping):
                    raw_from = item.get("from")
                    if isinstance(raw_from, str) and raw_from.strip():
                        add(root / raw_from.strip())

    src = root / "src"
    if src.is_dir() and not (src / "__init__.py").is_file() and _directory_has_python_code(src):
        add(src)

    return tuple(roots)


def _project_import_roots(root: Path, *, source_roots: tuple[Path, ...] | None = None) -> set[str]:
    roots: set[str] = set()
    for source_root in _project_source_roots(root) if source_roots is None else source_roots:
        try:
            children = list(source_root.iterdir())
        except OSError:
            continue
        for child in children:
            name = child.stem if child.is_file() and child.suffix == ".py" else child.name
            if (
                name != "__pycache__"
                and name.isidentifier()
                and (child.is_dir() or child.suffix == ".py")
            ):
                roots.add(name)
    return roots


def _remove_modules(import_roots: set[str]) -> dict[str, ModuleType]:
    removed = {
        name: module
        for name, module in sys.modules.items()
        if name.partition(".")[0] in import_roots
    }
    for name in removed:
        sys.modules.pop(name, None)
    return removed


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
    except (OSError, ValueError):
        return False
    return True


def _safe_import_path(
    entries: list[str],
    *,
    root: Path,
    original_cwd: Path,
) -> tuple[str, ...]:
    safe_entries: list[str] = []
    for entry in entries:
        candidate = Path(entry) if entry else original_cwd
        if not candidate.is_absolute():
            candidate = original_cwd / candidate
        if not _is_within(candidate, root):
            safe_entries.append(os.fspath(candidate.resolve()))
    return tuple(safe_entries)


def _module_is_from_root(module: ModuleType, root: Path) -> bool:
    locations: list[str] = []
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, str):
        locations.append(module_file)
    spec = getattr(module, "__spec__", None)
    search_locations = getattr(spec, "submodule_search_locations", None)
    if search_locations is not None:
        locations.extend(location for location in search_locations if isinstance(location, str))
    return any(_is_within(Path(location), root) for location in locations)


class _StdlibShadowGuard(MetaPathFinder):
    def __init__(self, roots: set[str], search_path: tuple[str, ...]) -> None:
        self._roots = roots
        self._search_path = search_path

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if path is not None or fullname.partition(".")[0] not in self._roots:
            return None
        spec = PathFinder.find_spec(fullname, self._search_path, target)
        if spec is None:
            raise ModuleNotFoundError(
                f"Could not resolve standard-library module {fullname!r} outside the project.",
                name=fullname,
            )
        return spec


def _install_before_path_finder(finder: MetaPathFinder) -> None:
    for index, existing in enumerate(sys.meta_path):
        if existing is PathFinder:
            sys.meta_path.insert(index, finder)
            return
    sys.meta_path.append(finder)


def _configured_target(value: object, *, pyproject: Path, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProjectError(f"{pyproject}: [tool.cayu].{key} must be a non-empty string.")
    return value.strip()


def _configured_model_agents(config: Mapping[str, object], *, pyproject: Path) -> bool:
    if "model_agents" not in config:
        return True
    value = config["model_agents"]
    if type(value) is not bool:
        raise ProjectError(f"{pyproject}: [tool.cayu].model_agents must be a boolean.")
    return value


def project_model_agents(root: Path) -> bool:
    """Return ``[tool.cayu].model_agents`` from ``root/pyproject.toml``, defaulting to ``True``."""

    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return True
    try:
        document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ProjectError(f"Could not read {pyproject}: {exc}") from exc
    except RecursionError as exc:
        raise ProjectError(f"{pyproject} exceeds the supported TOML nesting.") from exc
    tool_config = document.get("tool", {})
    cayu_config = tool_config.get("cayu", {}) if isinstance(tool_config, dict) else {}
    if not isinstance(cayu_config, dict):
        return True
    return _configured_model_agents(cayu_config, pyproject=pyproject)


def discover_cayu_project_configuration(
    *,
    discovery_keys: tuple[str, ...],
    start: Path | None = None,
    report_issues: list[str] | None = None,
) -> CayuProjectConfiguration | None:
    """Find the nearest applicable ``[tool.cayu]`` configuration.

    ``discovery_keys`` defines applicability without importing project code. The
    same upward walk is shared by application-target and durable-store discovery.
    """

    directory = Path.cwd() if start is None else start
    directory = directory.resolve()
    if directory.is_file():
        directory = directory.parent
    for candidate in (directory, *directory.parents):
        pyproject = candidate / "pyproject.toml"
        if report_issues is None:
            if not pyproject.is_file():
                continue
        else:
            # is_file can hide a permission error. Only an absent project
            # file is safe to skip when a report might replace its inputs.
            try:
                info = pyproject.stat()
            except FileNotFoundError:
                if pyproject.is_symlink():
                    report_issues.append("a project file is a dangling link")
                continue
            if not stat.S_ISREG(info.st_mode):
                report_issues.append("a project file is not a regular file")
                continue
        try:
            config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise ProjectError(f"Could not read {pyproject}: {exc}") from exc
        except RecursionError as exc:
            raise ProjectError(f"{pyproject} exceeds the supported TOML nesting.") from exc
        tool_config = config.get("tool", {})
        cayu_config = tool_config.get("cayu", {}) if isinstance(tool_config, dict) else {}
        if report_issues is not None and (
            not isinstance(tool_config, dict) or not isinstance(cayu_config, dict)
        ):
            report_issues.append("the project tool settings must be tables")
        if not isinstance(cayu_config, dict):
            continue
        if not any(key in cayu_config for key in discovery_keys):
            continue
        return CayuProjectConfiguration(
            root=candidate,
            pyproject=pyproject,
            config=cayu_config,
        )
    return None


def _discover_configured_project(
    *,
    command: str,
    configuration_example: str,
    explicit_target_example: str | None,
    discovery_keys: tuple[str, ...] = ("factory",),
    start: Path | None = None,
) -> _ConfiguredCayuProject:
    discovered = discover_cayu_project_configuration(discovery_keys=discovery_keys, start=start)
    if discovered is not None:
        if "factory" not in discovered.config:
            raise ProjectError(
                f"{discovered.pyproject}: [tool.cayu].factory is not configured. "
                'Add factory = "module:build_app" under [tool.cayu].'
            )
        target = discovered.config["factory"]
        factory_target = _configured_target(
            target,
            pyproject=discovered.pyproject,
            key="factory",
        )
        return _ConfiguredCayuProject(
            root=discovered.root,
            pyproject=discovered.pyproject,
            factory_target=factory_target,
            service_factory_target=(
                None
                if "service_factory" not in discovered.config
                else _configured_target(
                    discovered.config["service_factory"],
                    pyproject=discovered.pyproject,
                    key="service_factory",
                )
            ),
            config=discovered.config,
            model_agents=_configured_model_agents(
                discovered.config,
                pyproject=discovered.pyproject,
            ),
        )

    message = f"No Cayu project found. Add {configuration_example} to pyproject.toml."
    if explicit_target_example is not None:
        message = (
            f"No Cayu project found. Add {configuration_example} to pyproject.toml, "
            f"or pass {command} {explicit_target_example}."
        )
    raise ProjectError(message)


def resolve_project(
    explicit_target: str | None = None,
    *,
    command: str = "cayu",
    suggest_explicit_target: bool = True,
    start: Path | None = None,
) -> CayuProject:
    """Resolve the Cayu project from ``start`` (default: the working directory) upward."""

    if explicit_target is not None:
        root = Path.cwd() if start is None else start
        return CayuProject(root=root.resolve(), target=explicit_target)

    configured = _discover_configured_project(
        command=command,
        configuration_example='[tool.cayu] factory = "module:build_app"',
        explicit_target_example=("module:build_app" if suggest_explicit_target else None),
        start=start,
    )
    return CayuProject(
        root=configured.root,
        target=configured.factory_target,
        service_target=configured.service_factory_target,
        model_agents=configured.model_agents,
    )


def resolve_eval_project(
    explicit_target: str | None = None,
    *,
    command: str = "cayu eval run",
) -> CayuProject:
    """Resolve an eval target without applying the application-factory contract."""
    if explicit_target is not None:
        return CayuProject(root=Path.cwd().resolve(), target=explicit_target)

    configured = _discover_configured_project(
        command=command,
        configuration_example=(
            '[tool.cayu] factory = "module:build_app" and eval_target = "module:build_eval"'
        ),
        explicit_target_example="module:build_eval",
        discovery_keys=("factory", "eval_target"),
    )
    target = configured.config.get("eval_target")
    if target is None:
        raise ProjectError(
            f"{configured.pyproject}: [tool.cayu].eval_target is not configured. "
            'Add eval_target = "module:build_eval" under [tool.cayu], '
            f"or pass {command} module:build_eval."
        )
    return CayuProject(
        root=configured.root,
        target=_configured_target(
            target,
            pyproject=configured.pyproject,
            key="eval_target",
        ),
    )


@contextmanager
def project_context(root: Path) -> Iterator[None]:
    # Import the runtime a project command uses before the project folder goes first on
    # sys.path. A module it first imported inside this context would be dropped on exit
    # if the project has a top-level module named like a standard-library one (an
    # `http/` package, say), and the runtime would then hold a copy that is reloaded.
    import cayu.applications
    import cayu.project_control_plane  # noqa: F401

    original_cwd = Path.cwd()
    root = root.resolve()
    source_roots = _project_source_roots(root)
    source_root_texts = [os.fspath(path) for path in source_roots]
    source_root_set = set(source_root_texts)
    original_path = list(sys.path)
    project_roots = _project_import_roots(root, source_roots=source_roots)
    stdlib_roots = project_roots.intersection(sys.stdlib_module_names)
    import_roots = project_roots.difference(stdlib_roots, {"cayu"})
    original_modules = _remove_modules(import_roots)
    original_stdlib_modules = {
        name: module
        for name, module in sys.modules.items()
        if name.partition(".")[0] in stdlib_roots
    }
    shadowed_roots = {
        name.partition(".")[0]
        for name, module in original_stdlib_modules.items()
        if _module_is_from_root(module, root)
    }
    for name in original_stdlib_modules:
        if name.partition(".")[0] in shadowed_roots:
            sys.modules.pop(name, None)
    stdlib_guard = _StdlibShadowGuard(
        stdlib_roots,
        _safe_import_path(original_path, root=root, original_cwd=original_cwd),
    )
    _install_before_path_finder(stdlib_guard)
    try:
        sys.path[:] = [
            *source_root_texts,
            *(entry for entry in original_path if entry not in source_root_set),
        ]
        os.chdir(root)
        importlib.invalidate_caches()
        yield
    finally:
        # Remove both replacements for modules present at entry and project modules first
        # imported inside the context. Then restore the exact entry snapshot.
        if stdlib_guard in sys.meta_path:
            sys.meta_path.remove(stdlib_guard)
        _remove_modules(import_roots)
        _remove_modules(stdlib_roots)
        sys.modules.update(original_modules)
        sys.modules.update(original_stdlib_modules)
        os.chdir(original_cwd)
        sys.path[:] = original_path
        importlib.invalidate_caches()


async def close_project_app(
    app: CayuApp, *, timeout_s: float = DEFAULT_APPLICATION_SHUTDOWN_TIMEOUT_SECONDS
) -> None:
    """Close a project application, warning on stderr when work was left unsettled."""

    outcome = await app.aclose(timeout_s=timeout_s)
    await cut_off_drives(app)
    if not outcome.settled:
        print(f"warning: {outcome.summary()}", file=sys.stderr, flush=True)


def build_project_app(target: str, *, command: str = "Project") -> CayuApp:
    try:
        factory = load_target(
            target,
            label=f"{command} factory target",
            normalize_errors=True,
        )
    except TargetResolutionError as exc:
        raise ProjectError(str(exc)) from exc
    if not callable(factory):
        raise ProjectError(
            f"{command} factory target must be a callable, not an application object."
        )
    if inspect.iscoroutinefunction(factory):
        raise ProjectError(
            f"{command} factory must be synchronous; async factories are not supported."
        )

    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError) as exc:
        raise ProjectError(f"{command} factory must expose a zero-argument signature.") from exc
    required = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if required:
        names = ", ".join(parameter.name for parameter in required)
        raise ProjectError(f"{command} factory must not require arguments (required: {names}).")

    app = factory()
    if inspect.iscoroutine(app):
        # The coroutine is rejected below, but closing it preserves the invariant
        # that invalid async factories do not emit a "never awaited" warning.
        app.close()
    if inspect.isawaitable(app):
        raise ProjectError(
            f"{command} factory returned an awaitable; async factories are not supported."
        )
    from cayu.applications import CayuApp

    if not isinstance(app, CayuApp):
        raise ProjectError(f"{command} factory must return a CayuApp.")
    return app


def build_project_service(
    target: str,
    *,
    mode: str,
    command: str = "Project",
    project_context: ProjectControlPlaneContext | None = None,
):
    """Build one maintained public service using its explicit profile parameter."""

    from cayu.project_control_plane import ProjectControlPlaneContext
    from cayu.server import ServiceMode
    from cayu.server.service import _is_maintained_service

    try:
        factory = load_target(
            target,
            label=f"{command} service factory target",
            normalize_errors=True,
        )
    except TargetResolutionError as exc:
        raise ProjectError(str(exc)) from exc
    if not callable(factory):
        raise ProjectError(f"{command} service factory target must be callable.")
    if inspect.iscoroutinefunction(factory):
        raise ProjectError(f"{command} service factory must be synchronous.")
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError) as exc:
        raise ProjectError(
            f"{command} service factory must expose a keyword 'mode' parameter."
        ) from exc
    mode_parameter = signature.parameters.get("mode")
    if mode_parameter is None or mode_parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
        raise ProjectError(f"{command} service factory must accept a keyword 'mode' parameter.")
    context_parameter = signature.parameters.get("project_context")
    if (
        context_parameter is not None
        and context_parameter.kind is inspect.Parameter.POSITIONAL_ONLY
    ):
        raise ProjectError(
            f"{command} service factory project_context parameter must accept a keyword."
        )
    if project_context is not None and type(project_context) is not ProjectControlPlaneContext:
        raise TypeError("project_context must be a framework-owned ProjectControlPlaneContext.")
    unexpected_required = [
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.name not in {"mode", "project_context"}
        and parameter.default is inspect.Parameter.empty
        and parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if unexpected_required:
        raise ProjectError(
            f"{command} service factory has unsupported required parameters: "
            f"{', '.join(unexpected_required)}."
        )

    factory_arguments: dict[str, object] = {"mode": ServiceMode(mode)}
    if context_parameter is not None:
        factory_arguments["project_context"] = project_context
    service = factory(**factory_arguments)
    if inspect.iscoroutine(service):
        service.close()
    if inspect.isawaitable(service):
        raise ProjectError(f"{command} service factory returned an awaitable.")
    if not _is_maintained_service(service):
        raise ProjectError(
            f"{command} service factory must return the unmodified result of "
            "create_agent_service(); arbitrary ASGI apps are unverified, and fabricated "
            "CayuService instances are unverified."
        )
    return service
