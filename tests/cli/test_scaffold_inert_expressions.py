"""Unified inert-expression proofs across module, class, and ToolSpec positions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.cli.scaffold_check import _check_import_inertness

# The eight canonical forms that must pass `cayu check --fail-on warning` end to end.
_TABLE_FORMS: dict[str, str] = {
    "task_type_spec": """from cayu.tasks import TaskTypeSpec

SPEC = TaskTypeSpec(
    name="t",
    input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
)
""",
    "resolution_actor": """from cayu.approvals import ResolutionActor

ACTOR = ResolutionActor(subject="cli")
""",
    "path_constant_parent": """from pathlib import Path

ROOT = Path(__file__).resolve()
PARENT = ROOT.parent
""",
    "path_class_attribute": """from pathlib import Path


class C:
    root = Path(__file__).parent
""",
    "path_with_name": """from pathlib import Path

TARGET = Path(__file__).with_name("x")
""",
    "frozenset_str_split": """WORDS = frozenset("a b".split())
""",
    "frozenset_comprehension": """P = ("a", "b")
UPPER = frozenset(p.upper() for p in P)
""",
    "toolspec_fstring": """from cayu import Tool, ToolSpec

N = 5


class Example(Tool):
    spec = ToolSpec(
        name="example",
        description=f"up to {N}",
        input_schema={"type": "object"},
    )
""",
}

# Additional variants covering owning-module imports, all path-computing methods,
# mutable constants, class bodies, and ToolSpec arguments.
_EXTRA_ACCEPTED_FORMS: dict[str, str] = {
    "task_type_spec_owning_module": """from cayu.tasks.types import TaskTypeSpec

SPEC = TaskTypeSpec(name="t", description="demo", input_schema={"type": "object"})
""",
    "resolution_actor_with_source": """from cayu.approvals import ResolutionActor, ResolutionActorSource

ACTOR = ResolutionActor(subject="cli", source=ResolutionActorSource.REQUEST)
""",
    "resolution_actor_owning_module": """from cayu.approvals.actors import ResolutionActor

ACTOR = ResolutionActor(subject="cli")
""",
    "path_computing_methods_and_chains": """from pathlib import Path

ROOT = Path(__file__).resolve()
GRANDPARENT = ROOT.parents[1]
CHILD = ROOT / "data"
BY_NAME = Path(__file__).with_name("x")
BY_SUFFIX = Path(__file__).with_suffix(".json")
BY_STEM = Path(__file__).with_stem("other")
JOINED = Path(__file__).parent.joinpath("a", "b")
RELATIVE = JOINED.relative_to(ROOT.parent)
FROM_CONSTANT = ROOT.parent.with_name("sibling").with_suffix(".toml")
""",
    "frozenset_comprehension_list": """P = ["a", "b"]
UPPER = frozenset(p.upper() for p in P)
""",
    "toolspec_fstring_module_and_bounded_number": """from cayu import ToolSpec

N = 5
MAX_BYTES = 64 * 1024
SPEC = ToolSpec(
    name="example",
    description=f"up to {N} items ({MAX_BYTES} bytes)",
    input_schema={"type": "object"},
)
""",
    "toolspec_data_methods_comprehension_and_path": """from pathlib import Path

from cayu import Tool, ToolSpec

P = ("a", "b")
ROOT = Path(__file__).resolve()


class Example(Tool):
    spec = ToolSpec(
        name="example",
        description=", ".join(p.upper() for p in P),
        input_schema={
            "type": "object",
            "properties": {
                "words": {"enum": "a b".split()},
                "path": {"default": str(ROOT.parent.with_name("x"))},
            },
        },
    )
""",
    "class_level_data_path_and_models": """from pathlib import Path

from cayu.approvals import ResolutionActor
from cayu.tasks import TaskTypeSpec

P = ("a", "b")
ROOT = Path(__file__).resolve()


class Settings:
    root = ROOT.parent
    sibling = Path(__file__).with_name("x")
    words = frozenset("a b".split())
    upper = frozenset(p.upper() for p in P)
    spec = TaskTypeSpec(name="t", input_schema={"type": "object"})
    actor = ResolutionActor(subject="cli")
""",
}


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("inert-expressions")
    assert main(["new", "demoapp", "--dir", str(root)]) == 0
    return root / "demoapp"


@pytest.mark.parametrize("name", sorted(_TABLE_FORMS))
def test_inert_forms_pass_cayu_check_fail_on_warning(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    module = project / "domain" / f"form_{name}.py"
    module.write_text(_TABLE_FORMS[name], encoding="utf-8")
    try:
        monkeypatch.chdir(project)
        exit_code = main(["check", "--fail-on", "warning", "--json"])
        payload = json.loads(capsys.readouterr().out)
        assert exit_code == 0, payload
        assert payload.get("diagnostics", []) == []
    finally:
        module.unlink()


@pytest.mark.parametrize("name", sorted(_EXTRA_ACCEPTED_FORMS))
def test_additional_inert_forms_pass_import_check(tmp_path: Path, name: str) -> None:
    assert _write_module(tmp_path, _EXTRA_ACCEPTED_FORMS[name]) == []


def test_path_constant_followed_across_modules(tmp_path: Path) -> None:
    (tmp_path / "domain").mkdir()
    (tmp_path / "domain/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "domain/paths.py").write_text(
        "from pathlib import Path\n\nROOT = Path(__file__).resolve()\n",
        encoding="utf-8",
    )
    (tmp_path / "domain/consumer.py").write_text(
        'from domain.paths import ROOT\n\nDATA = ROOT.parent.with_name("data")\n',
        encoding="utf-8",
    )
    assert _check_import_inertness(tmp_path) == ()


def _write_module(root: Path, source: str) -> list:
    path = root / "domain" / "candidate.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return list(_check_import_inertness(root))


def _place(placement: str, expression: str, *, imports: str = "", prefix: str = "") -> str:
    header = "from cayu import Tool, ToolSpec\n" + imports
    if prefix:
        header += "\n" + prefix.rstrip() + "\n"
    if placement == "module":
        return f"{header}\nVALUE = {expression}\n"
    if placement == "class":
        return f"{header}\nclass Holder:\n    VALUE = {expression}\n"
    if placement == "toolspec":
        return (
            f"{header}\nclass Example(Tool):\n"
            f'    spec = ToolSpec(name="example", description={expression})\n'
        )
    raise AssertionError(f"unexpected placement: {placement}")


@pytest.mark.parametrize("placement", ["module", "class", "toolspec"])
@pytest.mark.parametrize(
    ("name", "imports", "prefix", "expression", "expected_reason"),
    [
        (
            "path_write_text",
            "from pathlib import Path\n",
            "",
            'Path(__file__).write_text("x")',
            "import_time_effect",
        ),
        (
            "path_read_text",
            "from pathlib import Path\n",
            "",
            "Path(__file__).read_text()",
            "import_time_effect",
        ),
        (
            "path_constant_write_text",
            "from pathlib import Path\n",
            "ROOT = Path(__file__).resolve()",
            'ROOT.write_text("x")',
            "import_time_effect",
        ),
        (
            "path_constant_read_text",
            "from pathlib import Path\n",
            "ROOT = Path(__file__).resolve()",
            "ROOT.read_text()",
            "import_time_effect",
        ),
        (
            "unproven_project_function",
            "",
            "def compute():\n    return object()",
            "compute()",
            "unsupported_expression",
        ),
        (
            "shadowed_path_class",
            "",
            "class Path:\n    def __init__(self, value):\n        self.parent = value",
            "Path(__file__).parent",
            "unsupported_expression",
        ),
        (
            "shadowed_task_type_spec_class",
            "",
            "class TaskTypeSpec:\n    def __init__(self, **kwargs):\n        pass",
            'TaskTypeSpec(name="t", input_schema={"type": "object"})',
            "unsupported_expression",
        ),
        (
            "shadowed_resolution_actor_class",
            "",
            "class ResolutionActor:\n    def __init__(self, **kwargs):\n        pass",
            'ResolutionActor(subject="cli")',
            "unsupported_expression",
        ),
    ],
    ids=lambda item: item if isinstance(item, str) else "",
)
def test_effects_unproven_calls_and_shadowed_classes_stay_refused(
    tmp_path: Path,
    placement: str,
    name: str,
    imports: str,
    prefix: str,
    expression: str,
    expected_reason: str,
) -> None:
    source = _place(placement, expression, imports=imports, prefix=prefix)
    findings = _write_module(tmp_path, source)
    side_effects = [item for item in findings if item.code == "SCAFFOLD_IMPORT_SIDE_EFFECT"]
    assert side_effects, f"expected refusal for {name} at {placement}"
    assert side_effects[0].parameters["reason"] == expected_reason


@pytest.mark.parametrize("placement", ["module", "class", "toolspec"])
@pytest.mark.parametrize(
    ("shadow_module", "shadow_body", "imports", "expression"),
    [
        (
            "pathlib.py",
            "class Path:\n    def __init__(self, value):\n        self.parent = value\n",
            "from pathlib import Path\n",
            "Path(__file__).parent",
        ),
        (
            "cayu/tasks.py",
            "class TaskTypeSpec:\n    def __init__(self, **kwargs):\n        pass\n",
            "from cayu.tasks import TaskTypeSpec\n",
            'TaskTypeSpec(name="t", input_schema={"type": "object"})',
        ),
        (
            "cayu/approvals.py",
            "class ResolutionActor:\n    def __init__(self, **kwargs):\n        pass\n",
            "from cayu.approvals import ResolutionActor\n",
            'ResolutionActor(subject="cli")',
        ),
    ],
)
def test_project_module_shadowing_path_or_models_stays_refused(
    tmp_path: Path,
    placement: str,
    shadow_module: str,
    shadow_body: str,
    imports: str,
    expression: str,
) -> None:
    target = tmp_path / shadow_module
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent != tmp_path:
        (target.parent / "__init__.py").write_text("", encoding="utf-8")
    target.write_text(shadow_body, encoding="utf-8")
    source = _place(placement, expression, imports=imports)
    findings = _write_module(tmp_path, source)
    assert any(item.code == "SCAFFOLD_IMPORT_SIDE_EFFECT" for item in findings)


@pytest.mark.parametrize("placement", ["module", "class"])
@pytest.mark.parametrize(
    ("prefix", "arguments", "expected_construct"),
    [
        (
            "",
            'name="example",\n    description=unknown_description,',
            "unknown_description",
        ),
        (
            "",
            'name="example",\n    description=f"up to {unknown_limit}",',
            "unknown_limit",
        ),
        (
            "",
            'name="example",\n    effect=ToolEffect.UNKNOWN,',
            "ToolEffect.UNKNOWN",
        ),
        (
            "",
            'name="example",\n    description=CONFIG["description"],',
            "CONFIG[...]",
        ),
        (
            "from vendor import custom",
            'name="example",\n    input_schema={"x": custom.label},',
            "custom.label",
        ),
        # A proven call in an earlier argument must not be blamed when a later
        # call-free argument fails.
        (
            "",
            'name="example",\n    description="a b".upper(),\n    input_schema={"x": missing_value},',
            "missing_value",
        ),
    ],
)
def test_refused_toolspec_names_argument_even_without_a_call(
    tmp_path: Path,
    placement: str,
    prefix: str,
    arguments: str,
    expected_construct: str,
) -> None:
    if placement == "class":
        indented = "\n".join("    " + line for line in arguments.splitlines())
        body = f"class Example(Tool):\n    spec = ToolSpec(\n{indented}\n    )\n"
    else:
        body = f"spec = ToolSpec(\n{arguments}\n)\n"
    source = (
        "from cayu import Tool, ToolEffect, ToolSpec\n" + (prefix + "\n" if prefix else "") + body
    )
    findings = _write_module(tmp_path, source)
    side_effects = [item for item in findings if item.code == "SCAFFOLD_IMPORT_SIDE_EFFECT"]
    assert len(side_effects) == 1
    finding = side_effects[0]
    assert finding.parameters["construct"] == expected_construct
    assert f"`{expected_construct}`" in finding.message
    assert "ToolSpec(...)" not in finding.message


def test_refused_configuration_model_names_unproven_argument_without_a_call(tmp_path: Path) -> None:
    source = (
        "from cayu.tasks import TaskTypeSpec\n\n"
        "SPEC = TaskTypeSpec(\n"
        '    name="t",\n'
        "    input_schema=unknown_schema,\n"
        ")\n"
    )
    findings = _write_module(tmp_path, source)
    assert len(findings) == 1
    assert findings[0].code == "SCAFFOLD_IMPORT_SIDE_EFFECT"
    assert findings[0].path == "domain/candidate.py:5"
    assert findings[0].parameters["construct"] == "unknown_schema"
    assert "`unknown_schema`" in findings[0].message


@pytest.mark.parametrize(
    "source",
    [
        (
            "import os\nfrom pathlib import Path\n\n"
            'def configured_dir() -> str:\n    return os.getenv("DATA_DIR", "data")\n\n'
            "ROOT = Path(configured_dir())\nPARENT = ROOT.parent\n"
        ),
        (
            "from pathlib import Path\n\n"
            'def configured_dir() -> str:\n    return "data"\n\n'
            "ROOT = Path(configured_dir())\n"
        ),
        (
            "import os\nfrom pathlib import Path\n\n"
            'def configured_dir() -> str:\n    return os.getenv("DATA_DIR", "data")\n\n'
            "DIR = configured_dir()\nROOT = Path(DIR)\n"
        ),
        (
            "from pathlib import Path\n\n"
            'OUT = Path("output", Path(__file__).stem)\n'
            "JOINED = Path(__file__).parent / Path(__file__).name\n"
            "RENAMED = Path(__file__).with_stem(Path(__file__).stem)\n"
        ),
    ],
)
def test_path_accepts_proven_helper_strings_and_path_derived_parts(
    tmp_path: Path, source: str
) -> None:
    assert _write_module(tmp_path, source) == []


@pytest.mark.parametrize(
    ("source", "expected_reason", "expected_construct"),
    [
        (
            "from pathlib import Path\n\n"
            "def make_opaque():\n    return object()\n\n"
            "ROOT = Path(make_opaque())\n",
            "unsupported_expression",
            "make_opaque(...)",
        ),
        (
            "from pathlib import Path\n\n"
            'def read_dir():\n    return Path("dir.txt").read_text()\n\n'
            "ROOT = Path(read_dir())\n",
            "import_time_effect",
            "read_dir(...)",
        ),
        (
            'import os\nfrom pathlib import Path\n\nROOT = Path(os.getenv("DATA_DIR", "data"))\n',
            "import_time_configuration",
            "os.getenv(...)",
        ),
    ],
)
def test_path_rejects_unproven_helper_or_direct_env_argument(
    tmp_path: Path,
    source: str,
    expected_reason: str,
    expected_construct: str,
) -> None:
    findings = _write_module(tmp_path, source)
    side_effects = [item for item in findings if item.code == "SCAFFOLD_IMPORT_SIDE_EFFECT"]
    assert len(side_effects) == 1
    assert side_effects[0].parameters["reason"] == expected_reason
    assert side_effects[0].parameters["construct"] == expected_construct


@pytest.mark.parametrize(
    "source",
    [
        (
            "from cayu.runtime import ExecutionProfileBehaviorIdentity\n\n"
            "def _version(major: int) -> str:\n    return f'{major}.0'\n\n"
            "IMPL = _version(2)\n"
            "IDENTITY = ExecutionProfileBehaviorIdentity(\n"
            '    name="x", behavior_version="1", implementation_version=IMPL\n'
            ")\n"
        ),
        (
            "from cayu.runtime import ExecutionProfileBehaviorIdentity\n"
            "from vendor import VERSION\n\n"
            "IDENTITY = ExecutionProfileBehaviorIdentity(\n"
            '    name="x", behavior_version="1", implementation_version=VERSION\n'
            ")\n"
        ),
        (
            "from cayu import __version__\n"
            "from cayu.runtime import ExecutionProfileBehaviorIdentity\n\n"
            "IDENTITY = ExecutionProfileBehaviorIdentity(\n"
            '    name="x", behavior_version="1", implementation_version=__version__\n'
            ")\n"
        ),
    ],
)
def test_module_level_execution_profile_identity_keeps_accepting_constants(
    tmp_path: Path, source: str
) -> None:
    assert _write_module(tmp_path, source) == []


def test_execution_profile_identity_still_rejects_unproven_calls_and_class_unknowns(
    tmp_path: Path,
) -> None:
    module_call = (
        "from cayu.runtime import ExecutionProfileBehaviorIdentity\n"
        "from vendor import load\n\n"
        "IDENTITY = ExecutionProfileBehaviorIdentity(\n"
        '    name="x", behavior_version="1", implementation_version=load()\n'
        ")\n"
    )
    findings = _write_module(tmp_path, module_call)
    assert len(findings) == 1
    assert findings[0].parameters["construct"] == "load(...)"

    class_unknown = (
        "from cayu.runtime import ExecutionProfileBehaviorIdentity\n"
        "from vendor import VERSION\n\n"
        "class Holder:\n"
        "    IDENTITY = ExecutionProfileBehaviorIdentity(\n"
        '        name="x", behavior_version="1", implementation_version=VERSION\n'
        "    )\n"
    )
    class_findings = _write_module(tmp_path, class_unknown)
    assert len(class_findings) == 1
    assert class_findings[0].parameters["construct"] == "VERSION"


@pytest.mark.parametrize("placement", ["module", "class"])
@pytest.mark.parametrize(
    "expression",
    [
        'Path("help.txt").read_text()[:100]',
        'Path("help.txt").read_text().strip()',
    ],
)
def test_sliced_or_chained_toolspec_effect_keeps_import_time_effect_diagnostic(
    tmp_path: Path, placement: str, expression: str
) -> None:
    if placement == "class":
        body = f'class Example(Tool):\n    spec = ToolSpec(name="test", description={expression})\n'
    else:
        body = f'spec = ToolSpec(name="test", description={expression})\n'
    source = "from pathlib import Path\nfrom cayu import Tool, ToolSpec\n\n" + body
    findings = _write_module(tmp_path, source)
    side_effects = [item for item in findings if item.code == "SCAFFOLD_IMPORT_SIDE_EFFECT"]
    assert len(side_effects) == 1
    assert side_effects[0].parameters["reason"] == "import_time_effect"
    assert side_effects[0].parameters["construct"] == "Path(...).read_text(...)"


@pytest.mark.parametrize(
    ("source", "expected_construct"),
    [
        (
            "from cayu.runtime import ExecutionProfileBehaviorIdentity as Identity\n"
            "from vendor import settings\n\n"
            'ID = Identity(name="x", behavior_version="1", **settings)\n',
            "settings",
        ),
        (
            "from cayu.runtime import ExecutionProfileBehaviorIdentity as Identity\n"
            "from vendor import args\n\n"
            "ID = Identity(*args)\n",
            "args",
        ),
    ],
)
def test_module_level_execution_profile_identity_rejects_unpacking(
    tmp_path: Path, source: str, expected_construct: str
) -> None:
    findings = _write_module(tmp_path, source)
    side_effects = [item for item in findings if item.code == "SCAFFOLD_IMPORT_SIDE_EFFECT"]
    assert len(side_effects) == 1
    assert side_effects[0].parameters["construct"] == expected_construct


@pytest.mark.parametrize(
    "source",
    [
        (
            "from pathlib import Path\n\n"
            'def configured_dir() -> str:\n    return "data"\n\n'
            "class Base:\n"
            "    root = Path(configured_dir())\n\n"
            "class Child(Base):\n"
            "    pass\n"
        ),
        (
            "import os\nfrom pathlib import Path\n\n"
            'def configured_dir() -> str:\n    return os.getenv("DATA_DIR", "data")\n\n'
            "class Base:\n"
            "    root = Path(configured_dir())\n\n"
            "class Child(Base):\n"
            "    pass\n"
        ),
    ],
)
def test_base_class_with_helper_built_path_proves_subclasses(tmp_path: Path, source: str) -> None:
    assert _write_module(tmp_path, source) == []


def test_base_class_with_unproven_helper_path_still_fails(tmp_path: Path) -> None:
    source = (
        "from pathlib import Path\n\n"
        "def bad_dir():\n    return object()\n\n"
        "class Base:\n"
        "    root = Path(bad_dir())\n\n"
        "class Child(Base):\n"
        "    pass\n"
    )
    findings = _write_module(tmp_path, source)
    side_effects = [item for item in findings if item.code == "SCAFFOLD_IMPORT_SIDE_EFFECT"]
    assert len(side_effects) == 1
    assert side_effects[0].parameters["construct"] == "bad_dir(...)"


@pytest.mark.parametrize(
    "source",
    [
        "from pathlib import Path\nfrom vendor import DATA\n\nROOT = Path(DATA)\n",
        "import sys\nfrom pathlib import Path\n\nROOT = Path(sys.executable).parent\n",
        "import sys\nfrom pathlib import Path\n\nROOT = Path(sys.executable).resolve()\n",
        "import sys\nfrom pathlib import Path\n\nROOT = Path(sys.prefix)\n",
        "import cayu\nfrom pathlib import Path\n\nROOT = Path(cayu.__file__).parent\n",
        'from pathlib import Path\n\nPARTS = ("a", "b")\nROOT = Path(*PARTS)\n',
    ],
)
def test_module_level_path_accepts_imported_names_stdlib_attributes_and_proven_starred_parts(
    tmp_path: Path, source: str
) -> None:
    assert _write_module(tmp_path, source) == []


def test_module_level_path_accepts_reexported_vendor_constant(tmp_path: Path) -> None:
    domain = tmp_path / "domain"
    domain.mkdir()
    (domain / "settings.py").write_text("from vendor import VNAME\n", encoding="utf-8")
    (domain / "paths.py").write_text(
        "from pathlib import Path\nfrom domain.settings import VNAME\n\nROOT = Path(VNAME)\n",
        encoding="utf-8",
    )
    assert _check_import_inertness(tmp_path) == ()


@pytest.mark.parametrize(
    ("source", "expected_construct"),
    [
        (
            "from pathlib import Path\nfrom vendor import PARTS\n\nROOT = Path(*PARTS)\n",
            "PARTS",
        ),
        (
            'from pathlib import Path\nfrom vendor import OPTS\n\nROOT = Path("a", **OPTS)\n',
            "OPTS",
        ),
        (
            "from pathlib import Path\n"
            "from vendor import DATA, OPTS\n\n"
            "ROOT = Path(DATA).resolve(**OPTS)\n",
            "OPTS",
        ),
        (
            "from pathlib import Path\n"
            "from vendor import DATA\n\n"
            "class Holder:\n"
            "    root = Path(DATA)\n",
            "DATA",
        ),
    ],
)
def test_path_still_rejects_unproven_unpacking_and_class_unknowns(
    tmp_path: Path, source: str, expected_construct: str
) -> None:
    findings = _write_module(tmp_path, source)
    side_effects = [item for item in findings if item.code == "SCAFFOLD_IMPORT_SIDE_EFFECT"]
    assert len(side_effects) == 1
    assert side_effects[0].parameters["construct"] == expected_construct
