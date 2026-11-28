"""Static fitness tests that run without importing VideoWipe or its backends."""

import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
PACKAGE = SOURCE / "videowipe"

# Phase 3 empties this allowlist. Every edge in a larger cycle still fails.
ALLOWED_CYCLES = {frozenset({"videowipe.plan", "videowipe.planning"})}

COMMAND_MODULES = {"videowipe.cli", "videowipe.propainter_wipe"}
# Phase 2 empties this set as library output moves to logging and progress events.
LIBRARY_PRINT_DEBT = {
    "videowipe.detect",
    "videowipe.engine",
    "videowipe.inpainters.sttn",
    "videowipe.models.sttn",
    "videowipe.tasks.base",
    "videowipe.weights",
}
# Phase 4 removes the server's direct imports from inpainter implementations.
SERVER_INPAINTER_DEBT = {
    ("videowipe.server.app", "videowipe.inpainters.sttn.get_inpaint_mode"): 1,
}
# Phase 5 removes private engine access. Counts block new uses of existing exceptions.
SERVER_ENGINE_DEBT = {
    ("videowipe.server.app", "_refine_review"): 1,
    ("videowipe.server.app", "_task_impl"): 4,
    ("videowipe.server.app", "_trial_identity"): 2,
}

MODULES = {}
PACKAGES = {}
for path in sorted(PACKAGE.rglob("*.py")):
    relative = path.relative_to(SOURCE)
    is_package = path.name == "__init__.py"
    name = ".".join(relative.parent.parts if is_package else relative.with_suffix("").parts)
    MODULES[name] = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    PACKAGES[name] = name if is_package else name.rpartition(".")[0]


def _under(name, namespace):
    return name == namespace or name.startswith(namespace + ".")


def _internal_imports(tree, package):
    """Yield the qualified name, local reference, and line for each static import."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [(alias.name, alias.asname or alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                if node.level > len(parts):
                    continue
                base = ".".join([*parts[:len(parts) + 1 - node.level], base]).rstrip(".")
            names = [(f"{base}.{alias.name}", alias.asname or alias.name) for alias in node.names]
        else:
            continue
        for qualified, reference in names:
            if _under(qualified, "videowipe"):
                yield qualified, reference, node.lineno


def _import_target(qualified):
    # A from-import can name a module or a member. Resolve to the closest module.
    while qualified not in MODULES and "." in qualified:
        qualified = qualified.rpartition(".")[0]
    return qualified


def _path_to(graph, start, target):
    pending = [(start,)]
    visited = set()
    while pending:
        path = pending.pop()
        last = path[-1]
        if last == target:
            return path
        if last not in visited:
            visited.add(last)
            pending.extend((*path, neighbor) for neighbor in sorted(graph.get(last, ())))
    return None


def test_legacy_packages_stay_deleted():
    forbidden = (ROOT / "core", ROOT / "model", ROOT / "demo.py", PACKAGE / "core", PACKAGE / "core.py")
    assert not [path for path in forbidden if path.exists() or path.is_symlink()]
    sources = [(module, tree, PACKAGES[module]) for module, tree in MODULES.items()]
    for folder in ("tests", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            sources.append((str(path.relative_to(ROOT)), ast.parse(path.read_bytes(), filename=str(path)), ""))
    legacy = [
        f"{source}:{line} imports {target}"
        for source, tree, package in sources
        for target, _, line in _internal_imports(tree, package)
        if _under(target, "videowipe.core")
    ]
    assert not legacy, "\n".join(legacy)


def test_import_graph_has_no_new_cycles():
    graph = {
        module: {_import_target(target) for target, _, _ in _internal_imports(tree, PACKAGES[module])}
        for module, tree in MODULES.items()
    }
    for pair in ALLOWED_CYCLES:
        first, second = sorted(pair)
        assert second in graph.get(first, ()) and first in graph.get(second, ()), f"Remove stale cycle debt: {pair}"
    for source, targets in graph.items():
        for target in sorted(targets):
            if frozenset({source, target}) in ALLOWED_CYCLES:
                continue
            # Search the full graph, including the allowed pair, for a return path.
            if path := _path_to(graph, target, source):
                raise AssertionError("Import cycle: " + " -> ".join((source, *path)))


def test_layer_boundaries():
    allowed = {
        "videowipe.errors": set(),
        "videowipe.api": {"videowipe.errors"},
        "videowipe.plan": {"videowipe.errors", "videowipe.planning"},  # Phase 3 removes planning.
    }
    forbidden = {
        "videowipe.models": {"engine", "server", "cli", "plan", "planning", "detect", "inpainters", "tasks"},
        "videowipe.inpainters": {"engine", "server", "cli"},
    }
    violations = []
    for source, tree in MODULES.items():
        for qualified, _, line in _internal_imports(tree, PACKAGES[source]):
            target = _import_target(qualified)
            detail = f"{source}:{line} imports {qualified}"
            if source in allowed and target not in allowed[source]:
                violations.append(detail)
            for layer, blocked in forbidden.items():
                if _under(source, layer) and (target == "videowipe" or target.split(".")[1] in blocked):
                    violations.append(detail)
    assert not violations, "\n".join(violations)


def test_library_print_debt_only_shrinks():
    printers = {
        module
        for module, tree in MODULES.items()
        if any(
            isinstance(node, ast.Call) and _reference(node.func) in {"print", "builtins.print"}
            for node in ast.walk(tree)
        )
    }
    debt = printers - COMMAND_MODULES
    assert debt <= LIBRARY_PRINT_DEBT, f"Library print() added in {sorted(debt - LIBRARY_PRINT_DEBT)}"
    assert debt >= LIBRARY_PRINT_DEBT, f"Remove stale print debt: {sorted(LIBRARY_PRINT_DEBT - debt)}"


def _reference(node):
    if isinstance(node, ast.Call):
        node = node.func
    return ast.unparse(node) if isinstance(node, (ast.Name, ast.Attribute)) else None


def _private_engine_accesses(tree, imports):
    """Find private imports and member access through static engine references."""
    engine_module = "videowipe.engine"
    engine_class = f"{engine_module}.WipeEngine"
    constructors = {"videowipe.WipeEngine", engine_class}
    receivers = {engine_module}
    for target, reference, _ in imports:
        if target in {engine_class, "videowipe.WipeEngine"}:
            constructors.add(reference)
        elif target == engine_module:
            receivers.add(reference)
            constructors.add(f"{reference}.WipeEngine")
        elif target == "videowipe":
            receivers.add(f"{reference}.engine")
            constructors.update({f"{reference}.WipeEngine", f"{reference}.engine.WipeEngine"})
        elif target.startswith(f"{engine_module}._"):
            yield target.split(".")[2]

    def annotated_engine(annotation):
        return annotation is not None and any(
            _reference(part) in constructors for part in ast.walk(annotation)
        )

    assignments = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and annotated_engine(node.returns):
            receivers.add(node.name)
        elif isinstance(node, ast.arg) and annotated_engine(node.annotation):
            receivers.add(node.arg)
        elif isinstance(node, ast.AnnAssign):
            if annotated_engine(node.annotation):
                receivers.add(_reference(node.target))
            elif node.value is not None:
                assignments.append((node.target, node.value))
        elif isinstance(node, ast.Assign):
            assignments.extend((target, node.value) for target in node.targets)

    while True:
        aliases = {
            _reference(target)
            for target, value in assignments
            if _reference(target) is not None and _reference(value) in constructors | receivers
        }
        if aliases <= receivers:
            break
        receivers.update(aliases)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            owner, member = node.value, node.attr
        elif (isinstance(node, ast.Call) and _reference(node.func) in {"getattr", "setattr", "hasattr", "delattr"}
              and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
              and isinstance(node.args[1].value, str)):
            owner, member = node.args[0], node.args[1].value
        else:
            continue
        if member.startswith("_") and _reference(owner) in constructors | receivers:
            yield member


def test_server_coupling_debt_only_shrinks():
    inpainter_imports = Counter()
    private_accesses = Counter()
    for module, tree in MODULES.items():
        if not _under(module, "videowipe.server"):
            continue
        imports = list(_internal_imports(tree, PACKAGES[module]))
        inpainter_imports.update(
            (module, target) for target, _, _ in imports if _under(target, "videowipe.inpainters")
        )
        private_accesses.update((module, member) for member in _private_engine_accesses(tree, imports))
    assert dict(inpainter_imports) == SERVER_INPAINTER_DEBT, f"Update server inpainter debt: {dict(inpainter_imports)}"
    assert dict(private_accesses) == SERVER_ENGINE_DEBT, f"Update server engine debt: {dict(private_accesses)}"
