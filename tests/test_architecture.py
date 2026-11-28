"""Static fitness tests that run without importing VideoWipe or its backends."""

import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
PACKAGE = SOURCE / "videowipe"

ALLOWED_CYCLES = set()

COMMAND_MODULES = {"videowipe.cli", "videowipe.propainter_wipe"}
SERVER_INPAINTER_DEBT = {}
SERVER_ENGINE_DEBT = {}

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
    forbidden = (
        ROOT / "core", ROOT / "model", ROOT / "demo.py",
        PACKAGE / "core", PACKAGE / "core.py", PACKAGE / "tasks",
    )
    assert not [path for path in forbidden if path.exists() or path.is_symlink()]
    sources = [(module, tree, PACKAGES[module]) for module, tree in MODULES.items()]
    for folder in ("src", "tests", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            if path.is_relative_to(PACKAGE):
                continue
            sources.append((str(path.relative_to(ROOT)), ast.parse(path.read_bytes(), filename=str(path)), ""))
    legacy = [
        f"{source}:{line} imports {target}"
        for source, tree, package in sources
        for target, _, line in _internal_imports(tree, package)
        if any(_under(target, namespace) for namespace in ("videowipe.core", "videowipe.tasks"))
    ]
    assert not legacy, "\n".join(legacy)


def test_import_graph_has_no_cycles():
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
            if path := _path_to(graph, target, source):
                raise AssertionError("Import cycle: " + " -> ".join((source, *path)))


def test_layer_boundaries():
    allowed = {
        "videowipe._config": set(),
        "videowipe._infra": set(),
        "videowipe._media": {"videowipe._config", "videowipe._infra", "videowipe.errors"},
        "videowipe.errors": set(),
        "videowipe.api": {"videowipe.errors"},
        "videowipe.plan": {"videowipe._config", "videowipe._infra", "videowipe.errors"},
        "videowipe.server.schemas": set(),
        "videowipe.server.review": {"videowipe._config", "videowipe.errors", "videowipe.plan"},
    }
    server_leaves = {f"videowipe.server.{name}" for name in ("jobs", "media", "trial_cache")}
    server_adapters = {"videowipe.server.app", "videowipe.server.service"}
    forbidden = {
        "videowipe.models": {"engine", "server", "cli", "plan", "planning", "detect", "detection", "inpainters", "tasks"},
        "videowipe.detection": {"engine", "server", "cli", "plan", "planning", "inpainters", "tasks"},
        "videowipe.inpainters": {"engine", "server", "cli"},
    }
    violations = []
    for source, tree in MODULES.items():
        for qualified, _, line in _internal_imports(tree, PACKAGES[source]):
            target = _import_target(qualified)
            detail = f"{source}:{line} imports {qualified}"
            if source in allowed and target not in allowed[source]:
                violations.append(detail)
            if source in server_leaves and target in server_adapters:
                violations.append(detail)
            for layer, blocked in forbidden.items():
                if _under(source, layer) and (target == "videowipe" or target.split(".")[1] in blocked):
                    violations.append(detail)
    assert not violations, "\n".join(violations)


def test_print_only_in_command_modules_and_confirmation_prompt():
    engine = MODULES["videowipe.engine"]
    prompt_nodes = {
        node
        for cls in engine.body if isinstance(cls, ast.ClassDef) and cls.name == "WipeEngine"
        for method in cls.body if isinstance(method, ast.FunctionDef) and method.name == "_confirm_candidates"
        for statement in method.body
        for node in ast.walk(statement)
    }
    violations = [
        f"{module}:{node.lineno} uses print"
        for module, tree in MODULES.items() if module not in COMMAND_MODULES
        for node in ast.walk(tree)
        if node not in prompt_nodes and _is_print_reference(node)
    ]
    assert not violations, "\n".join(violations)


def _is_print_reference(node):
    if isinstance(node, ast.ImportFrom) and node.module == "builtins":
        return any(alias.name == "print" for alias in node.names)
    return (
        isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load)
        and _reference(node) in {"print", "builtins.print"}
    )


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


def test_server_uses_public_engine_interfaces():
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
    assert dict(inpainter_imports) == SERVER_INPAINTER_DEBT, f"Server imports inpainters: {dict(inpainter_imports)}"
    assert dict(private_accesses) == SERVER_ENGINE_DEBT, f"Server accesses private engine members: {dict(private_accesses)}"
