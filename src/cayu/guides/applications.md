# Cayu generated applications

`cayu new` compiles a normalized application plan into ordinary explicit
Python. The generated tree is executable architecture for people and coding
agents; it is not a runtime plugin system, service locator, or authority grant.

`cayu new` refuses a parent directory that other users can write: one that is
world-writable without the sticky bit, or group-writable by a shared group. A
group-writable parent (the default home directory under umask 002) is accepted
when you own it and its group is your private group: named after you, your
primary group, with no other members and no other account using it as a
primary group. Cayu reads this from the local user and group databases; with a
directory service that does not enumerate its users (some LDAP or SSSD setups)
it cannot see every account, so prefer a parent that is not group-writable there.

`cayu new` warns when PyPI has a newer final Cayu release than the installed one
and prints the `uvx --from 'cayu==X.Y.Z' cayu new ...` command that scaffolds with
it. Attached to a terminal, it asks `Continue with <installed> anyway? [y/N]` and
stops by default. Without a terminal it warns on stderr and continues; `--json`
output then includes `newer_release` with `installed`, `latest` and `command`.
The check reuses PyPI's answer for as long as PyPI says it is fresh (15 minutes),
and gives up after about two seconds. When PyPI is unreachable it goes by the last
release it saw, and is silent if it never saw one.
`CAYU_NO_VERSION_CHECK=1` turns it off.

Other `cayu` commands print `cayu X.Y.Z is available; you're running A.B.C.` on
stderr after their output, once a day in each session, with the update command for the
install: in a uv project that depends on Cayu, allow the release in
`pyproject.toml` if its requirement excludes it (a scaffolded project pins an
exact version), then `uv lock --upgrade-package cayu` and `uv sync`;
`uv tool upgrade cayu` for a `uv tool` install; `uvx cayu@latest`
under `uvx`; otherwise a generic line. A project's pin is left as a choice to
make, not an error. A command that prints JSON (`--json`, `--format json`) gets
the notice as one line on stderr instead, `{"cayu_notice": {"kind": "newer_release",
"installed", "latest", "install_method", "message", "upgrade"}}`, whether or not
stderr is a terminal, so an agent or script driving the CLI is told too; stdout is
unchanged. `cayu version --json` always reports `newer_release` (or `null`) from
the same check. The notice is skipped for a stream of records (`--jsonl`,
`--format jsonl`), when `CI` is set,
and with `CAYU_NO_VERSION_CHECK=1`.
Text output gets the notice whether or not stderr is a terminal, so an agent or
script running the CLI without one is told too; a script that treats any stderr
output as a failure sets `CAYU_NO_VERSION_CHECK=1`.
A session is a coding agent's (Claude Code, Codex or Antigravity, by the session id
it sets), otherwise the terminal, otherwise the working directory. A release that
comes out later is announced again.
`cayu serve` and `cayu worker` never print it and don't ask PyPI: they are the
deployed application's own processes, their output goes to logs, and the
project's lock fixes their release.
What the command writes decides the form, whether a flag asked for it or it is the
command's default: JSON (`cayu session list`, most `cayu cloud` commands) gets the
`cayu_notice` line, a stream of JSON Lines (`cayu knowledge export`) gets nothing,
and text gets the sentence.

After moving a generated project to a newer Cayu, run `uv run --no-sync cayu
check` before starting it. Generated code belongs to the project, so an upgrade
never rewrites it; `SCAFFOLD_IMPORT_REMOVED` names each import a release removed
and what to change (`cayu guide diagnostics#scaffold-import-removed`).

## Convention

Normal agent, service, and coding presets share these ownership boundaries:

| Concern | Canonical home |
| --- | --- |
| Agent identity and registration | `agents/` |
| Prompt material | `prompts/` |
| Native model-callable capabilities | `tools/` |
| Exposure, authorization, execution, egress, budgets, and retries | `policies/` |
| Workspaces, runners, artifacts, knowledge bindings, and lifecycle | `environments/` |
| Deterministic orchestration | `workflows/` |
| Tasks, workers, approvals, completion, and recovery | `operations/` |
| Reviewed retrieval and curation | `knowledge/` |
| Context, recall, compaction, and memory attribution | `memory/` |
| Business rules | `domain/` |
| External protocols and MCP adapters | `integrations/` |
| The web app and the Agent's routes under `/app` (every preset but service) | `web/`, `integrations/http/` |
| Behavioral evidence | `evals/` |
| Event sinks and tracing | `observability/` |
| Final construction and registration only | `app.py` |

Implement in the owning module first, then connect it through
`agents/registration.py` and the composition root. Explicit imports and
`register_*` calls remain authoritative. Do not infer permission from placement,
prompts, scaffold metadata, or capability selection.

`[tool.cayu.scaffold]` records the convention version, preset, adapters,
capabilities, and minimal choice. It is source-controlled creation intent used
by compatible generators and read-only diagnostics. It never selects runtime
objects. Projects without this declaration remain freeform.

For declared convention projects, `cayu check --fail-on warning --json` reports
missing ownership seams, implementation collapsed into `app.py`, top-level
composition work, and agent registration that no longer originates from the
explicit registration module. Removing the contract is an intentional custom
layout migration, not a supported way to silence a finding.

A plan written by a newer Cayu than the one running can name a preset,
capability, adapter or coding option this version doesn't know, or rely on
defaults and pairings it doesn't support. When this version can't read the plan
for such a reason, and the project's own `cayu` requirement (the `==` pin
`cayu new` writes, or a `>=` bound) names a newer version than the installed
one, `cayu check` reports `SCAFFOLD_CONTRACT_NEWER_CAYU` with both versions and
the update command for the way Cayu is installed, instead of
`SCAFFOLD_CONTRACT_INVALID`: update `cayu`, then check again before changing
the project. A later `convention` names the same versions, and
`cayu generate preset` names them when it stops for the same reasons. Without
such a requirement, or with Cayu run from a source checkout or taken from a path
in `[tool.uv.sources]`, the finding stays `SCAFFOLD_CONTRACT_INVALID`
(`SCAFFOLD_PRESET_UNKNOWN` for a preset); for an unknown name its message says it may come from a newer Cayu. A plan of the wrong
shape, such as a value of the wrong type or unsorted `extensions`, is
`SCAFFOLD_CONTRACT_INVALID` whatever the requirement.

A preset this version doesn't have is `SCAFFOLD_PRESET_UNKNOWN`, such as one that a
later Cayu removed. The project keeps running, since the preset only decided what
`cayu new` wrote. `cayu check` fails on the finding but still loads and checks the
application, except for the comparison with the preset; `cayu inspect` and
`cayu doctor --bundle` give their usual output with the finding in it, and
`cayu generate preset` stops. Set `preset` to the one whose layout the project has,
`"agent"` unless it is a service or coding project, and leave the other fields as they are.

Generated projects list their test tools (pytest, and ruff where the preset
uses it) under `[dependency-groups].dev`, which `uv sync` and `uv run` install
by default; `uv sync --no-dev` leaves them out. `[project.optional-dependencies]`
keeps an empty `dev` extra so `uv sync --extra dev` still works. The generated
root `conftest.py` stops a pytest that can't import `cayu`, usually one from
outside the project, with a message that says to run `uv sync`, instead of
letting every test fail with "No module named 'cayu'". Projects generated
earlier keep the tools in the `dev` extra, which a plain `uv sync` removes;
`cayu check` reports that as the informational `SCAFFOLD_TEST_TOOLS_IN_EXTRA`
with the move to make.

`cayu check` never imports application code that failed the import-safety check
(or whose scaffold contract is too invalid for that check to run). It still lists
every source finding and adds `SCAFFOLD_APPLICATION_NOT_IMPORTED`, which names
the findings that stopped the import and the checks that did not run. Any other
source error, such as plan drift, no longer stops the check: the application is
loaded and checked as usual, and if its factory fails,
`SCAFFOLD_APPLICATION_LOAD_FAILED` is reported next to the source findings that
likely caused it.

The import check reads the root `*.py` modules, the application packages listed
above, and the modules named by `[tool.cayu].factory`, `service_factory` or an
explicit `cayu check module:build_app` target. The root `conftest.py` is left
out, because pytest imports it and the application does not, so a fixture there
never blocks the check. It is still checked when application source, or any
local module it imports, refers to it: an import at any depth (including inside
a function), or a string naming it, as `importlib.import_module(...)` takes. A
`conftest.py` inside an application package is always checked, because package
auto-discovery can import it without naming it.

The import check accepts inert application class hierarchies, including exception
classes and subclasses of a shared `Tool` base. Define bases before their uses
and use explicit named imports, such as `from tools.base import ProductTool`;
relative imports, import aliases, and explicit package re-exports are supported.
The checker reads local source without executing it to establish inheritance
safety, including explicit local import dependencies and their package
initializers. These dependencies must also be declarative: a helper import can
install subclass hooks after a class is defined. The proof is bounded to 64 local
source modules and fails closed beyond that limit. Rebindings, import cycles,
opaque descriptors, custom metaclasses,
class decorators on a base other than `@dataclass` with literal options, and
application `__init_subclass__` hooks remain
unproven and fail closed. Dynamic base expressions and class namespaces also
require a stronger proof than this static check supports. Keep lifecycle and
external work in methods or explicit builders. External roots of a local class
hierarchy must also have reviewed subclass-creation behavior: builtin exceptions,
`object`, the builtin value types (`tuple`, `list`, `dict`, `set`, `frozenset`,
`str`, `int`, `float`, `bytes`), `abc.ABC`, Cayu's `Tool`, and `httpx`'s
`AsyncBaseTransport`, `BaseTransport` and `Auth` (as `httpx.AsyncBaseTransport`
or imported by name) are supported.
Enum-derived application
bases remain unproven because enum metaclasses can execute inherited member
initializers; mixing a local base with an enum has the same restriction.

Module and class bodies may also use these reviewed declarative forms, which
the check accepts without executing them:

- A class-level `spec = ToolSpec(...)` whose values are literals, `ToolEffect`
  members, and a nested literal `ExecutionProfileBehaviorIdentity(...)` or a
  module-level constant holding one. This is the shape `cayu generate tool`
  emits.
- `logging.getLogger(__name__)` or with a literal name. Configuring a logger at
  import (creating handlers, `setFormatter`, `addHandler`, `setLevel`,
  `propagate = False`) is reported with `reason: import_time_logging_setup`: it
  changes logging in every process that imports the module, including
  `cayu check` and the test suite, and `propagate = False` hides the records from
  pytest's `caplog`. Do it in a function that the application factory calls, or in
  the constructor of the class that writes the log.

  Most applications need no setup at all. `cayu serve` and `cayu worker` send log
  records to stderr as `LEVEL:logger.name:message`, at the level the `LOG_LEVEL`
  environment variable names (`debug`, `info`, `warning`, `error` or `critical`;
  `info` when unset), so a `logger.info(...)` progress line shows up in the
  process's output. At `info` and above, `httpx`'s line per outbound request is left
  out, because it carries the whole URL. A process whose root logger already has
  handlers when the command starts is left as it is.
- Dataclass fields `field(default=<literal>)`,
  `field(default_factory=list|dict|set|tuple|frozenset)` or
  `field(default_factory=lambda: ...)` with literal flags, and empty
  `frozenset()` or `tuple()` class defaults. A lambda body runs when an instance
  is created, not at import; a lambda with default arguments stays unproven.
- Fixed instants `datetime(...)` and `date(...)` with integer literal fields and
  `tzinfo=UTC` or `tzinfo=timezone.utc`, and `timedelta(...)` with literal fields.
- `Decimal("3")` or `Decimal(3)` with one string or integer literal, as a module
  constant, dataclass default or model default. Model fields may be annotated
  `Decimal` or `ZoneInfo`.
- Cayu's configuration models `TaskRetryBudget(...)`, `TaskRetryPolicy(...)`,
  `RunLimits(...)` and `RetryPolicy(...)` as module constants, imported from
  `cayu.tasks`, `cayu.budgets` or `cayu.providers`, with keyword arguments that
  are literals or a literal `Decimal(...)`, and `TaskRetryBudget.unlimited()`.
- `SharedDatabase(open_database)` from `cayu.app_database`, with the name of a function or a
  `lambda` without default arguments. It opens the database at its first use, not at import.
- Pure builtins over plain data, for example `LEVELS = tuple(range(3))` or
  `ORDER = sorted(NAMES, reverse=True)`: `abs`, `all`, `any`, `bool`, `chr`,
  `dict`, `divmod`, `enumerate`, `float`, `frozenset`, `int`, `len`, `list`,
  `max`, `min`, `ord`, `repr`, `reversed`, `round`, `set`, `sorted`, `str`,
  `sum`, `tuple` and `zip`, and `range` over integer literals with at most
  10,000 items. Every argument must be plain data as described for helper
  calls below: literals, module constants built from literals, and other such
  calls. The only keywords are `reverse` for `sorted`, `default` for `min` and
  `max`, `start` for `enumerate` and `sum`, and `strict` for `zip`; a `key=`
  callable, `map`, `filter`, `iter`, `next`, `getattr` and other builtins stay
  unproven. The name must be the builtin: a module that imports, assigns or
  defines `range`, `sorted` and the like is checked as calling that value.
- `Path(...)` and `Path(...).resolve()`, for example `Path(__file__).resolve()`.
- `re.compile(...)` as a module constant, and reading `.pattern`, `.flags`,
  `.groups` or `.groupindex` from such a constant, for example
  `ISSUE = re.compile(_REPOSITORY.pattern + r"#\d+")`. A `ToolSpec` schema may use
  `_REPOSITORY.pattern`. Calling the pattern's methods (`.match(...)`) stays
  unproven.
- Reading a module-level name from a project module bound with
  `from package import module` or `import package.module as module`, for example
  a default argument `run_key=task_runs.default_run_key`, unless the package's
  `__init__.py` binds the same name. Dunder names, chained reads
  (`module.NAME.attr`) and calls (`module.helper()`) are not covered by this
  form; a call is proven like any other helper call.
- Instances of a plain frozen dataclass defined in the project, for example
  `QUESTIONS = (Question("a", answer="b"),)`. The class must be decorated with
  `@dataclass(frozen=True, ...)` alone, bind no dunder names (no
  `__post_init__` method or field), have no decorated methods (a `@property`
  runs when the generated `__hash__` or `__eq__` reads a field), have field
  defaults that are literals or
  `field(default_factory=list)` and the like (a lambda factory runs at
  construction), and inherit only from other such dataclasses. `*args` and
  `**kwargs` unpacking stays unproven.
- Type aliases such as `Callable[..., AbstractContextManager[T]]` built from
  `typing`, `collections.abc` and the `contextlib` context-manager ABCs.
- Any annotation Python leaves unevaluated under `from __future__ import
  annotations`: on an undecorated function's parameters and return, on a module
  variable, and on a variable of a class with no decorator, no class keyword and
  no base other than `object`. The assigned value is still checked. Other
  classes, such as models, dataclasses, `NamedTuple` and `TypedDict`, can read
  their annotations when the class is created, so theirs are still checked.
- `Enum`/`StrEnum`/`IntEnum`, `TypedDict` and `NamedTuple` declarations with
  annotations and literal values.
- `@functools.cache`, `@functools.lru_cache` and `@lru_cache(maxsize=...)` with
  literal options.
- SQLAlchemy declarative models, as `--with app-database` generates them: a
  `DeclarativeBase` subclass whose body sets at most `metadata = MetaData(...)` (literal
  options; `naming_convention` may also name a module constant of literal strings, under
  the same augmented-assignment rule as other list, dict and set constants below) and
  `type_annotation_map = {...}` from annotations to SQLAlchemy column types; plain mixin
  classes, with no bases, that declare `Mapped[...]` columns; and models whose bodies hold
  `__tablename__`, `__table_args__` of literal `UniqueConstraint`, `ForeignKeyConstraint`,
  `Index` or `CheckConstraint` values, and `Mapped[...]` columns built with
  `mapped_column(...)` from SQLAlchemy column types (including the PostgreSQL ones such as
  `JSONB` and `ARRAY(Text)`) and `ForeignKey(...)`, with literal options and `func.now()`
  as a `default`, `onupdate`, `server_default` or `server_onupdate`. A mixin's body follows
  a model's rules. Undecorated methods, `__repr__` and `__str__` are allowed. Decorated
  methods (a decorator can make a method a descriptor SQLAlchemy runs while it reads the
  class, such as `@declared_attr`), other dunder and `_sa_` methods (`__table_cls__`,
  `__mapper_cls__`, `__init_subclass__`), methods named `metadata`, `registry` or
  `type_annotation_map`, `__mapper_args__` and any other call in a model or mixin body
  stay unproven.
- Imports under a module-level `if TYPE_CHECKING:`, with `TYPE_CHECKING` imported from
  `typing` or `typing_extensions` and never rebound, which Python never runs. Annotate
  with the application's models from any module that way; the check doesn't follow those
  imports.

Environment reads at import (`os.environ[...]`, `os.environ.get(...)`,
`os.getenv(...)`) are deliberately unsupported, with `reason:
import_time_configuration`: read settings at call time in a
`configuration/settings.py` function, as the generated `configured_*` helpers
do, so tests and deployments can change them.

Anything else that runs at import is reported as `SCAFFOLD_IMPORT_SIDE_EFFECT`.
The finding names the construct and says why: `reason: import_time_effect` for a
call that clearly performs I/O, network, process or file work (for example
`subprocess.run(...)` or `Path(...).write_text(...)`), and
`reason: unsupported_expression` for a shape the check cannot prove inert (for
example a call to a function from an installed package, including one nested
inside a `ToolSpec`). Move either kind into a builder, lifecycle hook or tool
`run`.

A module-level call to a function your application defines, such as
`provider_options=agent_provider_options()` or
`RANKER = _helper_agent("ranker", ...)`, passes when the check can prove the
function's body inert. It reads the body without running it, and decides by what
the body does, not by the function's name. The function must be one undecorated
module-level `def` in project source, bound once, reached directly or through
explicit `from module import name` imports and re-exports; functions from
installed packages are never followed. Its body may hold docstrings, `pass`,
assignments to local names, `if`/`else`, `return`, `assert`, and `raise` of a
builtin exception. Its expressions may use literals, f-strings, comparisons,
`and`/`or`/`not`, `+ - | & ^`, subscripts, collection displays and
comprehensions (a generator expression only when it is passed straight to a call
that iterates it at once, such as `tuple(...)`, `sorted(...)` or
`"/".join(...)`, because a stored generator runs later with whatever its
variables hold then), read-only `str`, `dict`, `tuple` and `set` methods such as
`strip`, `split`, `join` and `get`, the pure builtins listed above, settings read with `os.environ.get(...)`, `os.environ[...]` or
`os.getenv(...)`, the reviewed forms above (`AgentSpec(...)`,
`configured_model()`, `logging.getLogger(...)`), and calls to other functions
that pass the same proof. Those operations need values the check knows are
plain strings, numbers and builtin collections; an object, such as a `Path`
argument, can be passed along or returned, but calling its methods is refused
(`Path.replace` renames a file). A module-level constant counts as plain data
when it is built from literals: always for strings, numbers and tuples of them,
and for a list, dict or set only while no module or class body in the
application uses augmented assignment at import (`CONFIG |= {...}` changes the
dict in place, even from another module). Loops, `try`, `with`, `global`, augmented
assignment, attribute or item assignment, recursion and call chains more than four
helpers deep are refused. A refused helper call is reported at the call, and the
finding's message, `obstacle` and `obstacle_location` name the construct in the
body that could not be proven.

`ZoneInfo(...)` at import stays refused on purpose, and will not be added to
the accepted forms: a zone missing from the system database is loaded from the
`tzdata` package, and a project-local `tzdata` module would then run while
`cayu check` imports the application. A module-level `ZoneInfo("...")` is
reported as `SCAFFOLD_IMPORT_SIDE_EFFECT` with `accepted_form: cached_function`.
Build the zone in a cached function and call it where the zone is used:

```python
import functools
from zoneinfo import ZoneInfo


@functools.cache
def pacific() -> ZoneInfo:
    return ZoneInfo("America/Los_Angeles")
```

`ZoneInfo` as an annotation, including a Pydantic field's, is accepted.

Every module in the application packages is checked, whether or not the factory
imports it at module level. The factory, a service target or a deployment check can
import modules lazily or by `module:attribute` name while `cayu check` runs, so a
finding in any of them stops the import. One exception: a script, meaning a
module with a top-level `if __name__ == "__main__":` block that you run with
`python -m`, is not checked while nothing could import it. It is checked again
as soon as any checked module imports it (at any depth, including inside a
function), any string in checked source contains its module name, `pyproject.toml`
or `cayu-cloud.toml` mentions its name, or checked source uses dynamic import
machinery (`importlib`, `pkgutil`, `__import__`, `runpy`, `exec`, `eval`). A
package's `__init__.py` is never treated as a script.

Each cause is reported once, at the expression the check cannot prove. A class,
annotation or import that only depends on a failing definition, such as every
subclass of a model whose `Field` default cannot be proven or every module that
imports one with an import-time call, is not reported again; it still blocks
importing the application until the cause is fixed. A class that is inert itself
but cannot be inherited from, for example because it defines
`__init_subclass__`, is reported at that hook with
`reason: unproven_base_definition` and the number of classes that inherit from
it. `reason: unproven_class_base` remains for a base that is not a proven class
at all, such as a constant or a function.

Pydantic `BaseModel` declarations (including named import aliases) may register `@field_validator` and
`@model_validator` methods. Import these helpers explicitly from `pydantic`
(named aliases and `import pydantic as pd` are supported). Field names must be
literal strings; `mode` must be a supported literal string and `check_fields`
a literal boolean or `None`. Model validators require an explicit `mode` of
`before`, `after`, or `wrap`; field validators also accept `plain` and default
to `after`. Validator bodies run during validation, not registration. A wrap
model validator's `handler: ModelWrapValidatorHandler[Self]` parameter is
accepted. Models may also register `@model_serializer` (bare, or with literal
`mode` of `plain` or `wrap` and `when_used`) and `@field_serializer` with literal
field names and literal `mode`, `when_used` and `check_fields`. Pydantic builds a
schema from a serializer's return annotation while it declares the model, so that
annotation must be a proven model annotation; `return_type` stays unproven.

Model assignments may also use explicitly imported `ConfigDict`, `Field` and
`PrivateAttr` with literal data arguments. Numeric options and defaults may use
bounded arithmetic (`+`, `-`, `*`, and `**` with a small exponent) on numeric
literals and module constants, such as `8 * 1024**3`. `default_factory` and
`exclude_if` may be lambdas: Pydantic calls them during validation or
serialization, not while declaring the model, so only lambda default arguments
are evaluated and those stay unproven. `default_factory` may also name a builtin
collection, a proven local model or function, or a class or function imported
from Cayu. Other callbacks (for example `field_title_generator`) and computed
defaults remain unproven. Annotations may use `X | None`, subscripted generics
and quoted forward references directly in model fields or return annotations,
which are proven as the expression they contain. Exported type aliases containing
forward references are not proven: Pydantic resolves those references in the
importing model namespace, which can bind different types and schema hooks.
Unknown options, computed arguments, unpacking, shadowed/rebound imports,
project-local substitutes for Pydantic, opaque model field annotations,
explicit `__annotations__`, `__annotate__`, or `__annotate_func__` bindings,
and model construction/schema hooks
remain unproven. Inherited models retain these checks through explicit named
imports, aliases and package re-exports; literal `ConfigDict` configuration does
not prevent subclassing. Mixing models with ordinary application mixins remains
unproven because the model metaclass could activate inherited hooks. Attribute
and subscription base expressions such as `BaseModel.__mro__[0]` remain unproven.

Standard-library `TypeVar`, `ParamSpec`, and `TypeVarTuple` declarations accept a
single literal string name. `TypeVar` and `ParamSpec` also accept literal boolean
variance options. Bounds, constraints, computed arguments and unpacking remain
unproven. `ContextVar` construction accepts a literal string name and an optional
literal-data `default`. These process-wide identities can remain at module scope.
Standard `contextlib.contextmanager` and `asynccontextmanager` decorators on
functions and methods are declarations; their bodies are not executed by the
scanner. Named import aliases and module aliases are supported for these standard
library forms, while shadowed imports and project-local substitutes fail closed.

## Planning

Discover the package-shipped catalog before choosing a plan:

```console
uv run --no-sync cayu new --list-presets --json
uv run --no-sync cayu new --list-capabilities --json
uv run --no-sync cayu new --explain knowledge --json
```

Resolve the full plan without writing:

```console
uv run --no-sync cayu new my_agent --preset agent --provider neutral --dry-run --json
```

Dry-run and apply use the same normalized plan. Presets select a coherent
application shape; provider and execution flags select maintained adapters; `--with` and `--without` change only package-shipped selectable
capabilities. Extension-only concerns retain their canonical homes but cannot be
claimed active through a flag. Invalid combinations fail before target creation.

`--without` turns off a capability the preset enables by default and leaves out
the files only that capability uses (its package, capability card and tests, as
`--explain` lists under "Removed by --without"). Shared seams such as
`configuration/storage.py` stay and keep the capability's wiring switched off. The
dry-run groups every file under the flag that removes it: `core` files are
generated with every choice, and `plan.file_groups` in `--json` output carries the
same grouping. A preset keeps the homes of capabilities it doesn't enable by
default, such as `memory/` in the coding preset, so they can be wired in later.

`--ci github`, the default, writes `.github/workflows/ci.yml`: a GitHub Actions
workflow that runs `uv sync`, the tests and `cayu check --fail-on warning` (with
`--deploy` and throwaway local credentials for the service preset) on every pull
request and push to `main`. A Docker coding project first builds its coding
image from the pins committed in `docker-coding-build.json`, and a preset with a
web app also runs `npm ci`, lint, type checks and `check:build`. The service preset
and a Docker coding project include Ruff, so theirs also runs `ruff format --check .`
and `ruff check .` before the tests. It needs no
secrets and pins its actions to commits. `cayu eval run` is a commented step
until evals run in a fresh checkout without a memory evidence key. The workflow
is an ordinary project file, and `--ci none` leaves it out. `cayu generate preset`
reads the choice from the "Continuous integration" section of AGENTS.md: it
updates the workflow only in a project generated with it, and leaves alone one a
project added itself.

Service profiles require `tasks`; Docker coding profiles require `artifacts` for
their durable product results. Excluding either produces `CAPABILITY_REQUIRED`
before writing files. Coding includes artifacts in its declared defaults; local
coding can exclude artifacts, tasks, delegation, and human input independently.
An excluded store cannot be restored through a generated factory's injection seam.

For a normalized declared profile, `inspect` and `check` report
`SCAFFOLD_CAPABILITY_DRIFT` when constructed stores or built-in tool families
disagree with the capability selection. How a tool is gated isn't compared: a
knowledge proposal runs and waits in the knowledge review by default, and an owner
may list it in `external_effect_tool_names()` to approve each call as well. An
approval policy of your own doesn't imply that the `approvals` capability is
enabled. `cayu inspect --json` includes both `manifest`
and `diagnostics` when drift is found and still exits non-zero. These are structural diagnostics, not
proof of provider access or arbitrary custom policy behavior. The default agent's
`search_knowledge` uses its configured project/agent namespace when the caller
omits the namespace; normal knowledge access and active-entry filters still apply.

`NAME` is always the project directory's basename and `--dir` is always its
existing parent. To inspect a maintained variant while changing an existing
project, create a disposable reference instead of passing a path as `NAME` or
running `cayu new` over the current repository:

```console
reference_parent="$(mktemp -d)"
uv run --no-sync cayu new my_agent_reference --agent-name my_agent --preset agent \
  --provider neutral --execution none \
  --dir "$reference_parent" --json
```

The reference is comparison material, not an automatic migration. Review the
owning-file diff and update the existing source plus `[tool.cayu.scaffold]`
explicitly. `cayu new`, `cayu check`, and `cayu inspect` never migrate a project.

### Converting a project to another preset

`cayu generate preset` converts the current project to another preset or
capability set with the same templates `cayu new` uses, for example from the
default agent preset to the coding preset with Docker execution:

```console
uv run --no-sync cayu generate preset coding --execution docker --dry-run --table
uv run --no-sync cayu generate preset coding --execution docker --table
```

`--execution` and `--provider` default to the project's declared values, so a
capability-only change keeps its execution; `--with`, `--without` and
`--agent-name` (default: the name in `agents/agent.py`) work like `cayu new`. It
renders the project's declared `[tool.cayu.scaffold]` plan and the requested
plan with the installed Cayu, then:

- creates the files the new plan adds and replaces those that still match what
  the declared plan generates, through the same crash-recoverable transaction
  as the other generators;
- removes generated files the new plan no longer has, only while they are
  unchanged;
- leaves every other file alone, including files you added.

Removals happen before the edits commit, so a conversion interrupted at any
point finishes when you run it again. Converting between the agent-style presets
(`data/cayu.db`) and the coding preset (`.cayu/runtime/cayu.db`) moves the local
SQLite database path; the old file stays where it is and the plan says so, so
copy it to the new path first if you need its sessions, tasks and knowledge.
With `--with app-database` the application's own tables are in a second file beside
it (`cayu-app.db`): copy both.

A file you changed, or a file in the way that isn't the generated one, is
listed as a conflict and nothing is written; restore it or move your change
aside, convert, and merge it back. Files generated by a different Cayu version
also count as changed, so convert with the version the project pins (`uv run
--no-sync`). A converted project matches a fresh `cayu new` project with the same
flags, plus the files you added. For the coding preset, commit the result before
a live run: the coding agent starts from a clean Git checkout, and `cayu new`
initializes that repository only for new projects. Then follow the printed
verification commands, which build the coding image for Docker execution.

All presets use the same application convention. Use `--preset` and `--execution`
to select the application and execution environment.

Choose the preset by the work. Every preset but service comes with a web app for
your team (the `web-app` capability, `cayu guide app-ui`), and `--without web-app`
leaves it out:

| Preset | Choose when | Web app |
| --- | --- | --- |
| `agent` (default) | One person or one team runs the agent. | For your team, with Conversations, Task runs and Knowledge. |
| `coding` | The agent edits a code repository and runs its tests. | For your team, with Task runs and Knowledge. |
| `service` | Your own product or other systems call the agent over an authenticated API for their end users. | None; API only. |
| `b2b` | Separate organizations (client firms, an agency's clients, households) share one deployment: each has several people who sign in, and they see only their own organization's data. Not for your own customers or users, who are each one person: use service or agent. | The same web app, for the organizations' members, with Conversations, Members and an organization switcher. |

For work that spans hours or days, add reminder and deadline timers, a spend cap and
their restart tests to the default preset:
`cayu guide long-running#add-timers-and-a-spend-cap-to-a-project`.

`--preset b2b` is the web app plus the `organizations` capability, for an
application people from separate organizations share on one deployment, with one
database and one agent; choose it only for that. `--preset agent --with
organizations` adds the same organizations to the agent preset, with its knowledge and
memory scoped to each organization (the coding and service presets
don't take organizations). Organizations and memberships
are application tables (it always includes `app-database`), and
`policies/access.py` turns each person's current membership into Cayu
resource-access grants: everyone sees their own conversations and those shared with
their organization, and nothing of another organization. Only the owner
continues or changes a conversation. Grouping people inside an organization (teams,
projects) is the application's own choice, with its own tables and its own policy over
the same memberships. Cayu asks the policy again at every read, listing and background
step, so a removed member loses access at their next step; changing a membership
also raises the access revision, so no decision read before it is used again.
`uv run --no-sync python -m operations.demo_seed` adds two demonstration
organizations to a development database. The policy, the membership reads and writes, and
the sharing labels come from `cayu.memberships`; the project keeps its tables, sign-in,
roles, routes and pages. `uv run --no-sync cayu memberships list|add|remove` manages members
from the command line.

### Move to `cayu.memberships`

A project generated before `cayu.memberships` existed carries its own copies of the
membership code. `uv run --no-sync cayu check` notes each one that is still exactly the copy
Cayu generated (`MEMBERSHIPS_GENERATED_COPY`), and `cayu guide b2b#move-to-cayumemberships`
walks through the one-commit move, which needs no database migration. The library has no
departments: it ignores those projects' `departments` table and `department_id` column, and
a conversation they shared with a department becomes visible only to its owner, so access
only narrows.

## Durable data

Every preset selects its database at runtime, not at generation time. The storage
module (`configuration/storage.py`, or `configuration/coding_storage.py` for
coding) calls `open_application_stores(configured_database_url(), sqlite_path=...)`:
`CAYU_DATABASE_URL` selects PostgreSQL, and without it the stores use local SQLite
at an absolute path under the project (`data/cayu.db`, or `.cayu/runtime/cayu.db`
for coding). `[tool.cayu.session_store]` names that same local file for Cayu CLI
tooling, and `CAYU_DATABASE_URL` overrides it for the app and the CLI alike. Every
generated project depends on `cayu[otel,postgres,server]`. `cayu new --database` is deprecated
and ignored. The service preset keeps its product operation records (tenant
authorization, claims, and settlement) in the same database with
`product_operations=True`, so several service processes can share PostgreSQL.

- Keep application-owned durable records, such as orders, cases, ledgers, and
  sync cursors, in the configured database. Application tables may share it with
  their own table prefix; Cayu reserves `cayu_` for its tables. For a maintained
  layout with migrations, generate the project with `--with app-database` (see
  [Application tables](#application-tables)).
- `data/` locally and `/data` in a deployment hold files: artifacts, uploads, and
  fixtures. Do not open SQLite files there for durable application state. Cayu Cloud
  blocks such code at deploy time; acknowledge a rebuildable cache or index under
  `/data` with `[storage] local_files = [{ path = "...", reason = "..." }]` in
  `cayu-cloud.toml`.
- Deployments set `CAYU_DATABASE_URL` to a migrated PostgreSQL database, run
  `cayu storage migrate` as a deploy step, and set `CAYU_REQUIRE_POSTGRES=1` so
  every Cayu SQLite store refuses to open. `cayu storage migrate --progress` also
  prints a JSON line as each revision commits, for a deploy step that reports
  progress while a long migration runs.
- `CAYU_DATABASE_POOL_MAX` (default 5) bounds the shared connection pool. Behind a
  transaction-pooling proxy such as PgBouncer, `CAYU_DATABASE_DIRECT_URL` gives the
  task-admission `LISTEN` connection a direct server address.
- The configured database keeps every session until something removes it, and
  storage retention is off by default. Preview it with
  `cayu storage prune --dry-run --older-than 30d` and apply a policy on a schedule
  with `run_storage_retention_worker` or `cayu storage prune --apply`; see
  [storage retention](https://github.com/cayu-dev/cayu/blob/main/docs/storage-retention.md).
- Deployments of applications with automatic memory must set
  `CAYU_MEMORY_EVIDENCE_KEY`; the local `data/memory-evidence.key` is git-ignored
  and never reaches a deployment.

### Application tables

`cayu new NAME --with app-database` gives the application tables of its own, for
every preset, in an `app` schema beside Cayu's `cayu_*` tables. The generated files use
`cayu.app_database`, whose rules are in
[the application database](https://github.com/cayu-dev/cayu/blob/main/docs/app-database.md).

- One variable places Cayu's stores and these tables. With `CAYU_DATABASE_URL` both are in
  that PostgreSQL database; without it both are local SQLite files. A deployment sets
  `CAYU_DATABASE_URL` together with `CAYU_REQUIRE_POSTGRES=1`, which refuses both files, so a
  missing address fails instead of writing to a disk that a deploy may discard.
  Organizations need PostgreSQL locally too.
- `database/models.py` declares SQLAlchemy 2 models on `MetaData(schema="app")`;
  `database/session.py` opens the database on first use. Nothing connects or migrates while
  the application starts, because Cayu Cloud smoke-tests a release without database
  credentials.
- Those sessions are synchronous, while routes, tools and task handlers are async. From async
  code, call `await run_in_thread(work)` from `database/session.py`: it runs `work(db)` in a
  worker thread in one transaction and closes the session before it returns. Copy the plain
  values you need and end the transaction before you await slow work. A thread has one
  transaction at a time: pass the session on, because opening a second one raises.
- For code that creates rows under a deterministic key, claim, then recheck: inside the
  transaction call `lock(db, key)` from `cayu.app_database`, then read again before
  writing, so a second caller waits and then sees the first one's row. `try_lock(db, key)`
  returns `False` instead of waiting. A lock ends with its transaction; take several in one
  order everywhere.
- `alembic.ini` and `migrations/` migrate the `app` schema only. The environment prefers
  `CAYU_DATABASE_DIRECT_URL`, as `cayu storage migrate` does, creates the schema when it's
  missing, keeps `alembic_version` in it and runs one process at a time. Autogenerate reflects
  only `app`, so it can't alter or drop Cayu's tables.
- Add a table: define its model, run
  `uv run alembic revision --autogenerate -m "describe the change"`, review the file
  in `migrations/versions/`, then migrate. A name that only PostgreSQL would refuse, because
  it is taken or too long, is refused here, on SQLite too. Other differences, such as types
  and SQL of your own, show up when the tests run on a server.
- Move data, such as records from an older store into new tables, with a data move
  (`cayu.data_moves`): a paged source and one idempotent step per item, run with
  `uv run cayu data-move run MODULE:NAME [--dry-run]`. It reports each item's outcome,
  including conflicts with rows the application changed since, and where to resume.
  See [data moves](https://github.com/cayu-dev/cayu/blob/main/docs/data-moves.md).
- Set up a new local database with
  `uv run cayu storage migrate && uv run alembic upgrade head` (either order works);
  after that, `uv run alembic upgrade head` applies the application's migrations.
  Once Cayu's tables exist, `cayu storage migrate` asks for a backup flag; on a
  disposable local database pass `--waive-backup`.
- The schema is created only when it's missing, so a least-privilege role can use
  an `app` schema provisioned for it. Don't name the role `app`: its default schema
  would then be `app` and Cayu's tables would land there; the migration environment
  refuses to run in that case.
- `tests/test_app_database.py` runs on a SQLite file; with `CAYU_TEST_POSTGRES_DSN` naming a
  server where it may create databases, it runs there instead. It runs both migrations in
  either order and checks that autogenerate finds nothing to change.
  `eval "$(cayu dev postgres up --export)"` starts a throwaway server for the project in
  Docker, the image the generated CI uses, and sets that variable; `cayu dev postgres down`
  removes it. What only PostgreSQL has, such as `JSONB`, needs the server.
- Tests that read and write the application's tables take the generated
  `migrated_database` fixture: a scratch database with Cayu's tables and the application's
  built by their migrations, not by `create_all`; another test module takes it with
  `from test_app_database import migrated_database`. On PostgreSQL it comes from
  `cayu.testing.postgres.scratch_database()`, which
  other test code can call directly (`cayu_migrations=False` or `app_migrations=False`
  leaves either set out).
- `cayu dev postgres scratch -- COMMAND` runs a command, such as
  `uv run cayu eval run`, with `CAYU_DATABASE_URL` naming a freshly migrated scratch
  database, drops it afterwards and exits with the command's status. The server is
  `--server`, else `CAYU_TEST_POSTGRES_DSN`, else the project's `cayu dev postgres up`
  server.

An application that writes plain SQL needs neither SQLAlchemy nor Alembic, and no generated
files: it calls `cayu.app_database` directly.

A project generated before these files used `cayu.app_database` keeps working as it is. To
adopt it, keep the tables, models and `migrations/versions/`, and:

1. Copy `database/session.py`, `migrations/env.py` and `tests/test_app_database.py` from a
   disposable `cayu new` reference with the same preset and capabilities. Without
   organizations the tests also run on SQLite, and `requires_postgres` is gone from
   `test_app_database`: in other test modules remove its import and its uses, and give a test
   that only PostgreSQL can run a `skipif` of its own on `CAYU_TEST_POSTGRES_DSN`.
2. Delete `database/locks.py` and import `lock` and `try_lock` from `cayu.app_database`. They
   use the same keys, so old and new processes still wait for each other. Delete
   `configured_app_database_url` from `configuration/settings.py`.
3. Look for a thread that opens a second session while one is open, and for a revision that
   uses `autocommit_block()`. Both raise now. Pass the first session on, and run such a
   statement by itself, outside the migrations.
4. Deploy it alone, with one migration at a time. The old and the new `migrations/env.py` take
   different locks, so an old and a new `alembic upgrade head` don't wait for each other. After
   that deploy they all take the new one.

Keep `database/models.py` as it is, without the `naming_convention` that a new project has.
PostgreSQL named the constraints of the existing tables, so with the convention the next
autogenerated revision would drop them and add them again under other names.

The project's earlier revisions may use what only PostgreSQL has. Local work then still needs a
PostgreSQL address in `CAYU_DATABASE_URL`. The SQLite file is for a project whose revisions run
on both.

`cayu check` reports `SCAFFOLD_PLAN_DRIFT` with field `storage` when the storage
module constructs a fixed SQLite or Postgres store, or when
`[tool.cayu.session_store]` names anything other than the local SQLite file.
Projects generated before this convention may keep `database` in
`[tool.cayu.scaffold]`; it is ignored. Migrate them by replacing the storage module
with the one from a disposable `cayu new` reference.

## Explicit service extensions

Services can declare application-owned `artifacts`, `knowledge`, and `delegation`
extensions without changing preset or maintained authentication. The catalog's
`extension_presets` lists where this declaration is supported; `supported_presets`
continues to describe generator support. `cayu new --with artifacts --preset service`
therefore points to this manual extension path rather than generating unreviewed
service wiring. `cayu new --explain artifacts --json` exposes both contracts.

Keep the normalized generated `capabilities` and add a separate sorted, unique
`extensions` list in the existing `[tool.cayu.scaffold]` table. For example, an
otherwise default service with an explicit artifact extension declares:

```toml
[tool.cayu.scaffold]
convention = 1
preset = "service"
provider = "neutral"
execution = "none"
capabilities = ["approvals", "evals", "observability", "tasks"]
extensions = ["artifacts"]
```

Existing projects may omit `extensions` (equivalent to `[]`). If an earlier
attempt added an extension to `capabilities`, move just that entry to `extensions`.
Retain the project's actual provider, adapters, and generated capability choices.
To declare all three, use `extensions = ["artifacts", "delegation", "knowledge"]`.
Unknown, duplicate, unsorted, and unsupported declarations are errors.

Implement and review the public constructors in their canonical homes:

- **Artifacts:** register `ListArtifactsTool()` in `tools/registration.py` and
  construct the `LocalArtifactStore` and `Environment` in `environments/local.py`.
  Update the environment's explicit behavior identity with the implementation.
- **Knowledge:** construct the scoped store in `configuration/storage.py`, define
  access and retrieval scope in `knowledge/retrieval.py`, and wire the environment
  in `environments/local.py`. Register `ListKnowledgeTool`, `SearchKnowledgeTool`,
  `ReadKnowledgeTool`, and `RememberKnowledgeTool` together for one agent in
  `tools/registration.py`; authorize proposal effects in `policies/tools.py` and
  give the changed tool and policy behavior explicit versioned identities for recovery.
- **Delegation:** define and explicitly register child agents in `agents/`,
  construct `SubagentTool` and `SubagentResultTool` with the owning app and stores
  through `agents/registration.py`, and keep lifecycle work in `operations/`.
  Declare child targets, limits, result access, exposure, and effect policy explicitly.

Generated code contains only the capabilities that were selected; a disabled
concern leaves no guard or placeholder to flip. Add its wiring to the relevant
owning builders with their collaborators and identities, using the public
constructors above, or compare with a disposable `cayu new --with <capability>`
reference. Do not read scaffold metadata
at runtime to enable tools or stores. Retain import safety and composition-only
`app.py`; keep service routes, product authentication, tenant lookup, and operator
policy intact. Artifact visibility, knowledge namespaces, and child-result access
must follow authenticated application scopes. A project-wide knowledge namespace
is suitable only for intentionally shared knowledge, not tenant-private records.
An extension declaration does not establish tenant isolation for custom behavior.

Run `cayu check --deploy --fail-on warning --json` with the service's authentication
configuration and run its security tests plus tests for the new scope boundaries.
The checker compares the union of generated capabilities and declared extensions
against the constructed stores and complete tool families. An undeclared store or
tool remains drift; declaration alone also fails when constructors are absent or
a tool family is incomplete. Source ownership, import safety, and maintained
service/authentication checks still run. Metadata neither changes runtime objects
nor grants model exposure, execution authority, or provider access.

A project can use a capability's runtime parts without its model-facing part:
the knowledge or artifact store without the knowledge or artifact tools, the
pause-for-input machinery without `ask_user`, child sessions without the
subagent tools, or a memory capability without automatic recall in an agent's
context. Name those capabilities in `runtime_only`:

```toml
[tool.cayu.scaffold]
# ...
runtime_only = ["human-input", "knowledge", "memory"]
```

For a capability listed there, the checker still compares its stores but
accepts agents that register none of its tools (or only some), and, for
`memory`, no `AutomaticRecallContextPolicy`; registering them stays fine too.
Only `artifacts`, `delegation`, `human-input`, `knowledge` and `memory` have
such a part. Each entry must be a selected capability or extension, and the list
must be sorted and unique; anything else is `SCAFFOLD_CONTRACT_INVALID`. So an
agent that should never see those tools has no reason to register and hide
them.

For `cayu cloud deploy`, run `uv lock` in the selected project root and include both
`pyproject.toml` and `uv.lock` in the uploaded source. Preflight checks the actual bundle,
including Git ignore rules; a local wheel build alone does not establish Cloud build
readiness. The deploy command does not generate locks or modify the source for you.

For a public service with a `[web]` process, `cayu cloud deploy` also runs the same
deploy check in-process before uploading and refuses (`deploy_check_failed`) when it
reports a `PUBLIC_SERVICE_*` finding, because `cayu serve` would refuse to start the
release. The check sees only the local environment, so set the service's authentication
configuration for the deploy as for `cayu check`, or pass `--skip-deploy-check` on purpose.

## Cloud build diagnostics

An identical `cayu cloud deploy .` may replay an earlier immutable attempt. Failed or
destroyed attempts whose recorded failure is automatically retryable receive one fresh
retry by default; the JSON `retry` receipt identifies both attempts. In-progress and
successful replays remain idempotent. Use `--no-retry-failed` to report the retained
attempt, or `cayu cloud deployment retry ID --application SLUG --idempotency-key KEY`
to submit a deliberate retry. Reuse KEY after an uncertain HTTP outcome. Source errors
still require corrected source, and expired source bundles require a new upload.

When `cayu cloud deploy` fails, inspect the structured `error.failure`: its code,
phase, repair hint, retry classification, and diagnostic evidence describe the
failure. Supported versioned diagnostics include a bounded redacted build excerpt,
attempt, exit code, and evidence availability. For example, missing build inputs
require fixing the source bundle and submitting a new revision; a temporary
infrastructure failure may permit retrying the same source.

Retrieve deployment-scoped evidence without platform credentials:

```console
cayu cloud deployment timeline DEPLOYMENT_ID --application AGENT_SLUG
cayu cloud deployment logs DEPLOYMENT_ID --application AGENT_SLUG
cayu cloud deployment sbom DEPLOYMENT_ID --output sbom.cdx.json
```

When SBOM admission refuses a release, the timeline and logs name at most 50
vulnerable packages; `deployment sbom` saves the whole CycloneDX SBOM Cloud scanned.

For servers supporting diagnostic pagination, use `--diagnostic-offset` with the
returned `next_diagnostic_offset` and optionally `--diagnostic-limit 20`. If evidence
is unavailable or unsupported, the deploy error retains the failed outcome and
provides a logs command when possible. A CLI upgrade cannot recover evidence the
server never recorded. Verify a later deployment succeeds before claiming recovery.

## Generator compatibility

`cayu generate tool` and `cayu generate slice` inspect the declared scaffold
contract. Convention projects update only delimited regions in
`agents/registration.py` and the narrow agent contract. Legacy generated
projects retain their `app.py` seams. A custom or drifted source shape produces
a reviewable conflict or manual action instead of an arbitrary rewrite.

Use this authoring loop:

```text
understand -> inspect -> plan -> change -> test -> eval -> exercise -> report evidence
```

After a change, run the exact commands emitted by `cayu new`; at minimum:

```console
uv run --no-sync cayu inspect --json
uv run --no-sync cayu check --fail-on warning --json
uv run --no-sync pytest
uv run --no-sync cayu eval run
```

Run application-constructing proof commands sequentially when they share the
generated local SQLite store. A first construction may initialize or migrate
that schema.

Runtime sessions, events, checkpoints, tasks, approvals, receipts, knowledge
entries, usage, artifacts, eval results, and snapshots belong in configured
stores or artifact backends. They do not belong in generated source packages.

For runtime timing around tool work, use
`await app.inspect_recent_tool_round_timing(session_id)` and
`await app.inspect_recent_model_step_preparation_timing(session_id)`.
`CayuApp(runtime_timing=RuntimeTimingConfig(...), timing_sinks=[...])` controls
the bounded recent view and optional best-effort export. Outside the Cayu
server, `await app.aclose()` (or `async with app:`) stops timing delivery at
shutdown along with the app's other work. These observations
are process-local and add no durable writes. Phase definitions, native store
costs and slow-storage interpretation are in `cayu guide durable-service-tools`.
