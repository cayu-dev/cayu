"""Check replay rules independently of test ordering and shard assignment."""

import ast
import inspect
import sys
from functools import cache
from pathlib import Path

import pytest
import test_metric_binding as b
import test_metric_comparison as c
import test_metric_qualification as q
import test_metric_replay_inputs as inputs
import test_metric_timeline as timeline
import test_metric_verification as verification

from cayu import evals as ev
from cayu.evals import metric_exact


@cache
def analysis_trees():
    # Follow reverse imports, including future consumers of analysis documents.
    root = Path(metric_exact.__file__).parent
    trees = {p.stem: ast.parse(p.read_text(encoding="utf-8")) for p in root.glob("*.py")}
    modules = {"metric_exact"}
    while True:
        before = len(modules)
        for name, tree in trees.items():
            for stmt in tree.body:
                for node in ast.walk(stmt):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        imports = {a.name for a in node.names}
                        if isinstance(node, ast.ImportFrom) and node.module:
                            imports.add(node.module)
                        if {i.split(".")[-1] for i in imports} & modules:
                            modules.add(name)
        if before == len(modules):
            return {name: trees[name] for name in sorted(modules)}


def scalar(expr):
    # Unknown operands require classification, even if they are aliases.
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.Attribute):
        return expr.attr in {
            "run",
            "partition",
            "unit",
            "group",
            "cell",
            "observer",
            "direction",
            "correctness_direction",
            "id",
            "role",
            "name",
            "kind",
            "basis",
            "arm",
            "release",
            "start",
            "end",
            "serving_scope",
            "artifact",
            "exposure",
            "min",
            "max",
            "mode",
            "fingerprint",
            "purpose",
            "cohort",
            "currency",
            "status",
            "verdict",
            "groups",
            "missing_evidence",
            "trial",
            "qualification_digest",
            "plan_digest",
            "digest",
            "proof_digest",
            "result",
            "sample_id",
            "sample_digest",
            "previous_sample_digest",
            "sample",
            "live_parity",
            "trial_parity",
            "score_digest",
        }
    if isinstance(expr, ast.Name):
        return expr.id in {
            "assignment",
            "kind",
            "reason",
            "cell",
            "endpoint",
            "experiment",
            "k",
            "relation",
            "value",
            "actual",
            "expected",
            "cases",
            "keys",
            "role",
            "name",
            "i",
            "currency",
            "direction",
            "loss",
            "trial",
        }
    if isinstance(expr, ast.Tuple):
        return all(map(scalar, expr.elts))
    if isinstance(expr, ast.Call):
        return call_name(expr) in {
            "len",
            "bool",
            "set",
            "sum",
            "F",
            "_direction",
            "_seed",
            "keys",
            "setdefault",
        } or ast.unparse(expr) in {
            "getattr(intended.definition.source, kind + '_observer')",
            "str(scale)",
            "getattr(protocol, term)",
            "getattr(metric, term)",
            "getattr(protocol.decision, term)",
            "getattr(metric.decision, term)",
            "ctx.definition.baseline.model_dump()",
            "intended.definition.baseline.model_dump()",
        }
    if isinstance(expr, ast.Subscript):
        return ast.unparse(expr) in {
            "a[name]",
            "b[name]",
            "grades[k][0]",
            "labels[k]",
            "('incumbent', 'candidate', 'seed')[i]",
            "_ROLES[slot.role][3]",
        }
    if isinstance(expr, ast.IfExp):
        return scalar(expr.body) and scalar(expr.orelse)
    return isinstance(expr, (ast.Compare, ast.BoolOp, ast.SetComp, ast.BinOp))


def resolves_to_record(tree, parameters=()):
    # Resolve aliases in each lexical scope, including chained assignment
    # and tuple unpacking. A local scalar spelling conveys no type guarantee.
    origins = {key: [ast.Attribute(value=ast.Name(id="arg"), attr="context")] for key in parameters}

    def bind(target, value):
        if isinstance(target, ast.Name):
            origins.setdefault(target.id, []).append(value)
        elif isinstance(target, (ast.List, ast.Tuple)):
            values = (
                value.elts
                if isinstance(value, (ast.List, ast.Tuple))
                else [value] * len(target.elts)
            )
            for child, source in zip(target.elts, values, strict=True):
                bind(child, source)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
            bind(node.target, node.value)
        if isinstance(node, ast.For):
            if isinstance(node.iter, (ast.Tuple, ast.List)):
                for item in node.iter.elts:
                    bind(node.target, item)
            else:
                bind(node.target, node.iter)

    def record(expr, seen=frozenset()):
        if isinstance(expr, ast.Name) and expr.id not in seen:
            return any(record(v, seen | {expr.id}) for v in origins.get(expr.id, ()))
        if isinstance(expr, ast.Attribute):
            return expr.attr in {
                "context",
                "subject",
                "scope",
                "roster",
                "intended",
                "reference",
                "stronger",
                "objective",
                "correctness",
            }
        if isinstance(expr, ast.Subscript):
            return record(expr.value, seen)
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set, ast.BoolOp, ast.IfExp)):
            return any(record(child, seen) for child in ast.iter_child_nodes(expr))
        if isinstance(expr, ast.Call):
            if call_name(expr) in {"set", "frozenset", "list", "tuple"}:
                return any(record(arg, seen) for arg in expr.args)
            return call_name(expr) in {
                "MetricContextV1",
                "MetricDesignContextV1",
                "MetricSubjectV1",
                "MetricProfileV1",
                "MetricRosterV1",
                "MetricScopeV1",
                "from_context",
                "freeze",
                "model_validate",
                "model_copy",
                "model_dump",
            } and not scalar(expr)
        return False

    return record


def test_records_have_no_implicit_equality_or_identity():
    for expr in ("a", "p.context", "s.subject", "x.scope", "m.roster", "rows[i]", "p.model_dump()"):
        assert not scalar(ast.parse(expr, mode="eval").body)
    for assignment in (
        "actual = p.context",
        "value = p.subject; actual = value",
        "actual, expected = p.scope, q.scope",
        "actual: object = a.roster",
    ):
        assert resolves_to_record(ast.parse(assignment))(ast.Name(id="actual"))
    for stmt in (
        "def same(actual, expected): return actual == expected\ndef use(): return same(a.context,b.context)",
        "def use(): return left.subject.__eq__(right.subject)",
        "def use(): return left.subject.__ne__(right.subject)",
        "def use(): return a.context in (b.context,)",
        "def use(): return a.context is b.context",
        "def use(): return set([a.scope]) == set([b.scope])",
        "def use(): self._one(k, a.subject, code, path)",
    ):
        assert violations_in({"test": ast.parse(stmt)}), stmt
    assert not (violations := violations_in(analysis_trees())), violations


def violations_in(trees):
    violations = []
    for module, tree in trees.items():
        permitted = {
            node
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            for node in ast.walk(fn)
            if isinstance(node, ast.Attribute)
            and (module, fn.name, ast.unparse(node))
            in {
                ("metric_binding", "intact", "self._index.fingerprint"),
                ("metric_binding", "intact", "self.fingerprint"),
                ("metric_binding", "_from_index", "index.fingerprint"),
            }
        }
        scopes = {
            node: fn
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            for node in ast.walk(fn)
        }
        # Propagate actual arguments into helpers until alias chains stabilize.
        functions = {fn.name: fn for fn in scopes.values()}
        parameters = {fn: set() for fn in scopes.values()}
        while True:
            resolve = {fn: resolves_to_record(fn, args) for fn, args in parameters.items()}
            previous = sum(map(len, parameters.values()))
            for call, caller in scopes.items():
                if (
                    not isinstance(call, ast.Call)
                    or (target := functions.get(call_name(call))) is None
                ):
                    continue
                formals = [p.arg for p in target.args.args if p.arg not in ("self", "cls")]
                for name, value in [
                    *zip(formals, call.args, strict=False),
                    *((kw.arg, kw.value) for kw in call.keywords if kw.arg),
                ]:
                    if resolve[caller](value):
                        parameters[target].add(name)
            if previous == sum(map(len, parameters.values())):
                break
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr in ("execution_revision", "fingerprint")
                and node not in permitted
            ):
                violations.append((module, node.lineno, ast.unparse(node)))
            if (
                isinstance(node, ast.Call)
                and call_name(node) == "_one"
                and any(
                    resolve[scopes[node]](a)
                    for a in (*node.args, *(kw.value for kw in node.keywords))
                )
            ):
                violations.append((module, node.lineno, ast.unparse(node)))
            if isinstance(node, ast.Call) and call_name(node) in ("__eq__", "__ne__"):
                violations.append((module, node.lineno, ast.unparse(node)))
            if isinstance(node, ast.Compare):
                if (
                    len(node.ops) == 1
                    and isinstance(node.ops[0], (ast.Is, ast.IsNot))
                    and any(
                        isinstance(x, ast.Constant) and x.value is None
                        for x in (node.left, *node.comparators)
                    )
                ):
                    continue
                equality = any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops)
                for expr in (node.left, *node.comparators):
                    if (equality and not scalar(expr)) or (
                        node in scopes and resolve[scopes[node]](expr)
                    ):
                        violations.append((module, node.lineno, ast.unparse(node)))
    return violations


def call_name(node):
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    raise AssertionError(f"Classify indirect call {ast.unparse(node)}")


def evidence_functions(trees):
    """Follow calls into evidence plus validators installed on embedded model types."""
    from importlib import import_module
    from typing import get_args

    from pydantic import BaseModel

    from cayu.evals import metric_evidence as evidence

    tree = ast.parse(Path(evidence.__file__).read_text(encoding="utf-8"))
    functions = {}
    roots = {
        call_name(call)
        for t in trees.values()
        for call in ast.walk(t)
        if isinstance(call, ast.Call)
    }
    seen = set()

    def visit(cls):
        if not isinstance(cls, type) or not issubclass(cls, BaseModel):
            for arg in get_args(cls):
                visit(arg)
        elif cls not in seen:
            seen.add(cls)
            for info in cls.model_fields.values():
                visit(info.annotation)

    for name in trees:
        mod = import_module("cayu.evals." + name)
        for obj in vars(mod).values():
            if (
                isinstance(obj, type)
                and issubclass(obj, BaseModel)
                and obj.__module__ == mod.__name__
            ):
                visit(obj)
    models = {base.__name__ for cls in seen for base in cls.__mro__}
    for owner in [tree, *(node for node in tree.body if isinstance(node, ast.ClassDef))]:
        for fn in owner.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            key = owner.name if fn.name == "__init__" else fn.name
            if key in {"_require", "_public", "_diagnose", "_at", "MetricEvidenceError"}:
                continue  # Exception construction, translation and prefixing.
            functions.setdefault(key, []).append(fn)
            if (
                isinstance(owner, ast.ClassDef)
                and owner.name in models
                and (
                    fn.name == "model_validate_json"
                    or any(
                        isinstance(d, ast.Call)
                        and call_name(d) in ("field_validator", "model_validator")
                        for d in fn.decorator_list
                    )
                )
            ):
                roots.add(key)
    reached = set()
    while roots:
        name = roots.pop()
        for fn in functions.get(name, ()):
            if fn not in reached:
                reached.add(fn)
                roots.update(
                    call_name(call)
                    for call in ast.walk(fn)
                    if isinstance(call, ast.Call)
                    and isinstance(call.func, (ast.Attribute, ast.Name))
                )
    return reached, tree


def refusal_sites(trees):
    # A call into a helper that can reject is itself a separate obligation.
    # Work backwards to a fixed point, including methods and constructors.
    calls = []
    evidence = set()
    if "metric_binding" in trees:
        evidence, helpers = evidence_functions(trees)
        trees = trees | {"metric_evidence": helpers}
    for module, tree in trees.items():
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if module == "metric_evidence":
                scope = node
                while scope in parents and scope not in evidence:
                    scope = parents[scope]
                if scope not in evidence:
                    continue
                if isinstance(node, ast.Raise) and (
                    node.exc is None
                    or isinstance(node.exc, ast.Name)
                    or (isinstance(node.exc, ast.Call) and call_name(node.exc) == "dispute")
                ):
                    continue
            if isinstance(node, ast.alias):
                assert not node.asname or node.name == "Fraction", ast.unparse(node)
            if isinstance(node, ast.Raise):
                assert (
                    isinstance(node.exc, ast.Call) and call_name(node.exc) == "MetricEvidenceError"
                ), ast.unparse(node)
            assert not isinstance(node, (ast.Assert, ast.AsyncFunctionDef)), ast.unparse(node)
            if not isinstance(node, ast.Call):
                continue
            owner = parents[node]
            while owner in parents and not isinstance(owner, ast.FunctionDef):
                owner = parents[owner]
            caller = owner.name if isinstance(owner, ast.FunctionDef) else None
            if caller == "__init__":
                caller = parents[owner].name
            elif isinstance(parents.get(owner), ast.ClassDef):
                caller = "." + caller
            # A local function and a validator method can have the same name.
            target = ("." if isinstance(node.func, ast.Attribute) else "") + call_name(node)
            calls.append((caller, target, module, node.lineno, node.end_lineno))
    reaches = {"_require", "MetricEvidenceError"}
    while True:
        added = {owner for owner, name, *_ in calls if name in reaches} - reaches
        assert None not in added, "A refusal outside a function has no replay witness"
        if not added:
            for name, tree in trees.items():
                if name == "metric_evidence":
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value:
                        target = ast.unparse(node.value).split(".")[-1]
                        assert reaches.isdisjoint({target, "." + target}), ast.unparse(node)
            sites = [(m, start, end, name) for _, name, m, start, end in calls if name in reaches]
            assert len({(m, start) for m, start, _, _ in sites}) == len(sites), (
                "Separate ambiguous refusal sites",
                [i for i in sites if sum(s[:2] == i[:2] for s in sites) > 1],
            )
            return set(sites)
        reaches.update(added)


def stack():
    frame = sys._getframe(1)
    while frame is not None:
        yield frame.f_globals.get("__name__", "").split(".")[-1], frame.f_lineno
        frame = frame.f_back


def finding_sites(trees):
    """Literals and closed, independently checked dynamic reason families."""
    shapes = {
        node.value.value
        for tree in trees.values()
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "_shape"
        for node in ast.walk(fn)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Constant)
        and node.value.value
    }
    assert shapes == {
        "ambiguous_origin",
        "missing_stratum",
        "calculation_budget",
        "grouped_method_required",
    }
    reasons = {
        "reason": shapes,
        "baseline.status": {
            "unknown_coverage",
            "incomplete",
            "outside_metric_domain",
            "no_eligible_work",
            "zero_denominator",
        },
        "report.status": {"unknown_coverage"},
        "p.checks[key]": {"floor", "control"},
        "name": {"quality", "agreement", "disagreement"},
    }
    for module, tree in trees.items():
        forwarding = {
            call
            for fn in tree.body
            if isinstance(fn, ast.FunctionDef) and fn.name == "_stop"
            for call in ast.walk(fn)
            if isinstance(call, ast.Call) and call_name(call) == "MetricGateV1"
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = call_name(node)
            if name == "append" and ast.unparse(node.func) != "reasons.append":
                assert ast.unparse(node.func.value) in {
                    "slots",
                    "cells",
                    "arrays",
                    "terms",
                    "target_values",
                    "targets",
                    "checks",
                    "guards if slot.role == 'guard' else arms",
                    "cases[entry.row.stratum, entry.row.group_id]",
                    "agreement[cell]",
                    "disagreement[cell]",
                    "totals[base.cells[g.evidence.deduplication_key]]",
                }, ast.unparse(node)
            if any(k.arg == "reason" for k in node.keywords):
                assert name == "MetricGateV1", ast.unparse(node)
            assert not (ast.unparse(node.func).startswith("reasons.") and name != "append"), (
                ast.unparse(node)
            )
            if name == "_stop" or (name == "append" and ast.unparse(node.func) == "reasons.append"):
                expr = node.args[0]
            elif name == "MetricGateV1":
                expr = next(k.value for k in node.keywords if k.arg == "reason")
                if isinstance(expr, ast.Name) and expr.id == "reason":
                    assert node in forwarding, ast.unparse(node)
                    continue  # The forwarding constructor is covered at each _stop call.
            else:
                continue
            if isinstance(expr, ast.Constant):
                options = {expr.value}
            else:
                assert ast.unparse(expr) in reasons, ast.unparse(node)
                options = reasons[ast.unparse(expr)]
            yield module, node.lineno, node.end_lineno, name, options


def test_ledger_follows_new_helpers_and_rejects_unknown_sites():
    tree = ast.parse("def reject(): _require(False)\ndef link(): reject()\ndef run(): link()")
    assert {name for *_, name in refusal_sites({"added": tree})} == {"_require", "reject", "link"}
    methods = ast.parse(
        "class Record:\n def complete(self): _require(False)\n"
        "def complete(): return True\ndef use(x): complete(); x.complete()"
    )
    assert {s[-1] for s in refusal_sites({"added": methods})} == {"_require", ".complete"}
    for unknown in ["raise ValueError()", "indirect = _require", "choose()()"]:
        with pytest.raises(AssertionError):
            refusal_sites({"added": ast.parse("def run(): " + unknown)})
    for unknown in [
        "reasons.append(dynamic)",
        "MetricGateV1(reason=reason)",
        "findings.append('extra')",
    ]:
        with pytest.raises(AssertionError):
            list(finding_sites({**analysis_trees(), "added": ast.parse(unknown)}))


def test_source_derived_ledger(monkeypatch):
    trees = analysis_trees()
    sites = refusal_sites(trees)
    findings = list(finding_sites(trees))
    covered = set()
    pending = []
    original = ev.MetricEvidenceError.__init__
    check = c.check_error
    seen = set()
    gate_sites = set()

    def observe(self, *args, **kwargs):
        original(self, *args, **kwargs)
        pending.append((self.code, self.field, tuple(stack())))

    def witness(code, field, fn):
        pending.clear()
        # First check the public exception, code, full field, message and fix.
        error = check(code, field, fn)
        for origin, leaf, frames in pending:
            if origin == code and (field == leaf or field.endswith("." + leaf)):
                covered.update(
                    site
                    for site in sites
                    if any(m == site[0] and site[1] <= line <= site[2] for m, line in frames)
                )
        return error

    def record(fn):
        def replay(*args, **kw):
            result = fn(*args, **kw)
            data = result.model_dump()
            seen.update(data.get("reasons", ()))
            for value in data.values():
                for item in value if isinstance(value, (list, tuple)) else (value,):
                    if isinstance(item, dict) and "reason" in item:
                        seen.add(item["reason"])
            return result

        return replay

    init = ev.MetricGateV1.__init__

    def observe_gate(self, **kw):
        init(self, **kw)
        gate_sites.update((m, line, self.reason) for m, line in stack() if m in trees)

    monkeypatch.setattr(ev.MetricGateV1, "__init__", observe_gate)
    monkeypatch.setattr(ev.MetricEvidenceError, "__init__", observe)
    for name in ("qualify_metric", "compare_metrics"):
        monkeypatch.setattr(ev, name, record(getattr(ev, name)))
    for mod in (b, c, q, timeline, inputs, verification):
        monkeypatch.setattr(mod, "check_error", witness)
    # Replay the same independently specified witnesses even if this is the
    # only test collected. A missing witness cannot be supplied by a sibling shard.
    for mod in (b, c, q, timeline, inputs, verification):
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if (
                name.startswith("test_")
                and not inspect.signature(fn).parameters
                and (
                    mod in (timeline, inputs)
                    or {"check_error", "check_gate", "reasons"} & set(fn.__code__.co_names)
                )
            ):
                fn()
    missed = sorted(sites - covered)
    missing = []
    appended = set()
    for module, start, end, name, options in findings:
        if name == "append":
            # Each returned reason identifies a unique append site.
            assert not appended & options
            appended.update(options)
            emitted = seen
        else:
            emitted = {
                reason for m, line, reason in gate_sites if m == module and start <= line <= end
            } & seen
        if not options & emitted:
            missing.append((module, start, options))
    required = set().union(*(options for *_, options in findings))
    assert not missed and not missing and required <= seen, (missed, missing, required - seen)
