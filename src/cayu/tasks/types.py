"""Host declarations for task types exposed through the control plane."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from jsonschema import Draft202012Validator, SchemaError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from referencing import Registry
from referencing.jsonschema import DRAFT202012

if TYPE_CHECKING:
    from jsonschema.protocols import Validator

    from cayu.tasks.creation import TaskCreate

from cayu._validation import (
    copy_durable_json_object,
    require_durable_clean_nonblank,
    require_nonblank,
)
from cayu.tasks._concurrency_keys import ConcurrencyKey
from cayu.tasks.records import TASK_MAX_RESTARTS_LIMIT
from cayu.tasks.retry_budgets import validate_task_retry_key


class TaskCreationDefaults(BaseModel):
    """Creation fields every task of a declared type gets (``TaskTypeSpec.creation``).

    Each is optional and means what the same field of ``TaskCreate`` means.
    ``concurrency_key`` is the whole key, or with ``concurrency_key_input`` its
    beginning: the value of that top-level input field is appended, so
    ``concurrency_key="audit-", concurrency_key_input="site"`` gives the input
    ``{"site": "docs"}`` the key ``audit-docs``. The field must then hold a string or
    an integer that makes a valid key; other input is refused when the task is
    created, so make the field required in the type's input schema.

    ``retry_key`` and ``retry_key_input`` make a key the same way, and the tasks of one
    key are one task, as with ``create_task_once``: creating it again, whoever asks,
    returns the task that is queued, running or completed for the key.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    title: str | None = None
    concurrency_key: ConcurrencyKey = None
    concurrency_key_input: str | None = Field(default=None, max_length=256)
    #: Left out of JSON when unset, so a declaration without them keeps its identity.
    retry_key: str | None = Field(default=None, exclude_if=lambda value: value is None)
    retry_key_input: str | None = Field(
        default=None, max_length=256, exclude_if=lambda value: value is None
    )
    restartable: StrictBool = False
    max_restarts: StrictInt | None = Field(default=None, ge=0, le=TASK_MAX_RESTARTS_LIMIT)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        return None if value is None else require_nonblank(value, "title")

    @field_validator("concurrency_key_input", "retry_key_input")
    @classmethod
    def validate_key_input(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, info.field_name or "key input")

    @field_validator("retry_key")
    @classmethod
    def validate_retry_key(cls, value: str | None) -> str | None:
        return None if value is None else validate_task_retry_key(value)

    @model_validator(mode="after")
    def validate_combination(self) -> TaskCreationDefaults:
        if self.concurrency_key_input is not None and self.concurrency_key is None:
            raise ValueError("concurrency_key_input requires concurrency_key, the key's beginning.")
        if self.retry_key_input is not None and self.retry_key is None:
            raise ValueError("retry_key_input requires retry_key, the key's beginning.")
        if self.max_restarts is not None and not self.restartable:
            raise ValueError("max_restarts requires restartable=True.")
        return self


class TaskTypeSpec(BaseModel):
    """A host-declared task input contract; execution remains worker-owned."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str = Field(max_length=256)
    description: str = Field(default="", max_length=4096)
    agent_name: str | None = Field(default=None, max_length=256)
    input_schema: dict[str, Any]
    #: Left out of JSON when unset, so a declaration without it keeps its identity.
    creation: TaskCreationDefaults | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("name", "agent_name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, "task type identity")

    @field_validator("input_schema", mode="before")
    @classmethod
    def validate_schema(cls, value: Any) -> dict[str, Any]:
        schema = copy_durable_json_object(value, "task type schema")
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError:
            raise ValueError("Task input schema must be a valid Draft 2020-12 schema.") from None
        pending: list[Any] = [schema]
        while pending:
            item = pending.pop()
            if type(item) is dict:
                if any(
                    key in {"$ref", "$dynamicRef"}
                    and (type(value) is not str or not value.startswith("#"))
                    for key, value in item.items()
                ):
                    raise ValueError("Task input schemas must use local references only.")
                if "$schema" in item and item["$schema"] not in {
                    "https://json-schema.org/draft/2020-12/schema",
                    "https://json-schema.org/draft/2020-12/schema#",
                }:
                    raise ValueError("Task input schemas must use Draft 2020-12.")
                pending.extend(DRAFT202012.subresources_of(item))
        return schema


def task_input_validator(spec: TaskTypeSpec) -> Validator:
    """Never retrieve remote schema resources during input validation."""
    return Draft202012Validator(spec.input_schema, registry=Registry())


def require_declared_task_input(spec: TaskTypeSpec, task_input: dict[str, Any]) -> None:
    """Raise ``ValueError`` unless ``task_input`` matches the type's schema."""

    try:
        valid = task_input_validator(spec).is_valid(task_input)
    except Exception:
        raise ValueError("Task input schema cannot validate this input.") from None
    if not valid:
        raise ValueError("Task input does not match its declared schema.")


def copy_task_type(spec: TaskTypeSpec) -> TaskTypeSpec:
    if type(spec) is not TaskTypeSpec:
        raise TypeError("Task type registration requires a TaskTypeSpec.")
    return TaskTypeSpec(
        name=spec.name,
        description=spec.description,
        agent_name=spec.agent_name,
        input_schema=spec.input_schema,
        creation=(
            None
            if spec.creation is None
            else TaskCreationDefaults.model_validate(spec.creation.model_dump())
        ),
    )


def declared_concurrency_key(spec: TaskTypeSpec, task_input: dict[str, Any]) -> str | None:
    """The concurrency key ``spec`` gives a task with ``task_input``, or ``None``.

    Raises ``ValueError`` when the declared input field can't complete the key. The
    message names the field and never its value.
    """

    return _declared_key(spec, task_input, "concurrency_key")


def declared_retry_key(spec: TaskTypeSpec, task_input: dict[str, Any]) -> str | None:
    """The retry key ``spec`` gives a task with ``task_input``, or ``None``.

    Raises ``ValueError`` as ``declared_concurrency_key`` does.
    """

    return _declared_key(spec, task_input, "retry_key")


def _declared_key(
    spec: TaskTypeSpec,
    task_input: dict[str, Any],
    name: Literal["concurrency_key", "retry_key"],
) -> str | None:
    creation = spec.creation
    beginning = None if creation is None else getattr(creation, name)
    if beginning is None:
        return None
    field = getattr(creation, f"{name}_input")
    if field is None:
        return beginning
    label = name.replace("_", " ")
    value = task_input.get(field)
    if type(value) not in (str, int) or value == "":
        raise ValueError(
            f"Task input field {field!r} must be a nonempty string or "
            f"an integer: the task type's {label} needs it."
        )
    try:
        # The finished key passes the same validation as a declared one.
        key = TaskCreationDefaults.model_validate({name: f"{beginning}{value}"})
    except ValidationError:
        raise ValueError(f"Task input field {field!r} doesn't make a valid {label}.") from None
    return getattr(key, name)


def apply_creation_defaults(
    request: TaskCreate, spec: TaskTypeSpec, *, graph_member: bool = False
) -> TaskCreate:
    """``request`` with the creation fields ``spec`` declares; a title it has is kept.

    The keys come from ``request.input``, so call this once the input is final. A graph
    member stays not restartable, since no task of a graph can be, and a type with a
    ``retry_key`` can't be one: a graph's tasks are always its own.
    """

    from cayu.tasks.creation import copy_task_create

    creation = spec.creation
    if creation is None:
        return request
    if graph_member and creation.retry_key is not None:
        raise ValueError("A task type that declares a retry_key can't be used in a task graph.")
    restartable = creation.restartable and not graph_member
    created = copy_task_create(
        request.model_copy(
            update={
                "title": creation.title if request.title is None else request.title,
                "concurrency_key": declared_concurrency_key(spec, request.input),
                "retry_key": declared_retry_key(spec, request.input),
                "restartable": restartable,
                "max_restarts": creation.max_restarts if restartable else None,
            }
        )
    )
    # Every way of queueing it takes one task at a time, a plain ``create_task`` too.
    created._one_task_per_retry_key = creation.retry_key is not None
    return created


def task_create_for(
    spec: TaskTypeSpec, task_input: dict[str, Any], *, task_id: str | None = None
) -> TaskCreate:
    """The ``TaskCreate`` every path makes for a task of type ``spec`` with ``task_input``.

    Use it in the application's own code and for a ``TaskSeries`` template, so those
    tasks get the same agent, title, keys and restart settings as ones made
    with ``cayu task create`` or ``POST /api/tasks``. Raises ``ValueError`` when the
    input doesn't match the type's schema or can't complete one of its keys.

    Queue a type that declares a ``retry_key`` with ``create_task_once``, which returns
    the key's task when it has one: ``create_task`` raises ``TaskRetryKeyHeld`` while that
    task is queued or running. A series can't use such a type.
    """

    from cayu.tasks.creation import TaskCreate

    spec = copy_task_type(spec)
    request = TaskCreate(
        task_id=task_id,
        type=spec.name,
        assigned_agent_name=spec.agent_name,
        input=task_input,
    )
    require_declared_task_input(spec, request.input)
    return apply_creation_defaults(request, spec)
