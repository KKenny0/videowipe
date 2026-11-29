"""Static fitness tests that run without importing VideoWipe or its backends."""

import ast
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
PACKAGE = SOURCE / "videowipe"

COMMAND_MODULES = {"videowipe.cli", "videowipe.propainter_wipe"}

# Keys and dependency names are relative to videowipe. A wildcard covers a
# subpackage's members. Per-module cycle checks also apply within each group.
LAYER_IMPORTS = {
    "videowipe": {"api", "detection", "engine", "errors", "inpainters", "plan"},
    "_config": set(),
    "_infra": set(),
    "_media": {"_config", "_infra", "errors"},
    "errors": set(),
    "api": {"errors"},
    "weights": {"_config", "_infra"},
    "models.*": {"models.*"},
    "backends": {"_infra", "models.*"},
    "detection.*": {"_config", "_infra", "_media", "errors", "weights", "detection.*"},
    "detect": {"detection.*"},
    "ocr": set(),
    "agent": {"_infra", "detection.types"},
    "plan": {"_config", "_infra", "errors"},
    "planning": {"_config", "agent", "detection.*", "errors", "ocr", "plan"},
    "inpainters": {"external", "inpainters.base", "inpainters.registry", "inpainters.sttn"},
    "inpainters.base": set(),
    "inpainters.prediction_cache": {"_config", "_infra"},
    "inpainters.registry": {"inpainters.base"},
    "inpainters.sttn": {"_config", "_infra", "_media", "backends", "inpainters.base", "inpainters.prediction_cache"},
    "external": {"_infra", "inpainters.base"},
    "engine": {"_config", "_infra", "_media", "agent", "api", "detection.*", "errors", "external", "inpainters.*", "plan", "planning", "weights"},
    "cli": {"engine"},
    "propainter_wipe": {"_config"},
    "server": set(),
    "server.errors": set(),
    "server.schemas": set(),
    "server.review": {"_config", "errors", "plan"},
    "server.jobs": {"_config", "_infra", "api", "plan", "server.review"},
    "server.media": {"_config", "_infra", "_media", "errors", "plan", "server.errors", "server.jobs"},
    "server.trial_cache": {"_config", "_infra", "errors", "plan", "server.errors", "server.jobs", "server.media", "server.review"},
    "server.service": {
        "_config", "_infra", "api", "engine", "errors", "plan", "server.errors",
        "server.jobs", "server.media", "server.review", "server.schemas", "server.trial_cache",
    },
    "server.app": {"engine", "errors", "server.errors", "server.jobs", "server.schemas", "server.service"},
    "web": set(),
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


def _static_imports(tree, package):
    """Yield the qualified name, local reference, and line for each static import."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, alias.asname or alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                if not package or node.level > len(package.split(".")):
                    continue
                base = resolve_name("." * node.level + base, package)
            for alias in node.names:
                yield f"{base}.{alias.name}", alias.asname or alias.name, node.lineno


def _internal_imports(module):
    return (
        entry for entry in _static_imports(MODULES[module], PACKAGES[module])
        if _under(entry[0], "videowipe")
    )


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
        PACKAGE / "core", PACKAGE / "core.py", PACKAGE / "tasks", PACKAGE / "tasks.py",
    )
    present = [str(path.relative_to(ROOT)) for path in forbidden if path.exists() or path.is_symlink()]
    assert not present, f"Legacy paths still present: {present}"
    sources = [(module, tree, PACKAGES[module]) for module, tree in MODULES.items()]
    for folder in ("src", "tests", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            if path.is_relative_to(PACKAGE):
                continue
            sources.append((str(path.relative_to(ROOT)), ast.parse(path.read_bytes(), filename=str(path)), ""))
    namespaces = ("core", "model", "demo", "videowipe.core", "videowipe.tasks")
    violations = [
        f"{source}:{line} imports {target}"
        for source, tree, package in sources
        for target, _, line in _static_imports(tree, package)
        if any(_under(target, namespace) for namespace in namespaces)
    ]
    assert not violations, "\n".join(violations)


def test_import_graph_has_no_cycles():
    graph = {
        module: {_import_target(target) for target, _, _ in _internal_imports(module)}
        for module in MODULES
    }
    for source, targets in graph.items():
        for target in sorted(targets):
            if path := _path_to(graph, target, source):
                raise AssertionError("Import cycle: " + " -> ".join((source, *path)))


def _matches_layer(module, layer):
    return _under(module, layer.removesuffix(".*")) if layer.endswith(".*") else module == layer


def test_layer_boundaries():
    violations = []
    for source in MODULES:
        name = source.removeprefix("videowipe.")
        layers = [layer for layer in LAYER_IMPORTS if _matches_layer(name, layer)]
        assert len(layers) == 1, f"{source} must have one layer rule, found {layers}"
        allowed = LAYER_IMPORTS[layers[0]]
        for qualified, _, line in _internal_imports(source):
            target = _import_target(qualified).removeprefix("videowipe.")
            if not any(_matches_layer(target, layer) for layer in allowed):
                violations.append(f"{source}:{line} imports {qualified}")
    assert not violations, "\n".join(violations)


def test_detect_facade_only_reexports():
    facade = MODULES["videowipe.detect"]
    body = facade.body[1:] if ast.get_docstring(facade) is not None else facade.body
    reexports = []
    violations = []
    for node in body:
        # Preserve the original module's cv2 attribute for compatibility.
        if isinstance(node, ast.Import) and [(a.name, a.asname) for a in node.names] == [("cv2", "cv2")]:
            continue
        if isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), "videowipe")
            if source.startswith("videowipe.detection.") and all(alias.name != "*" for alias in node.names):
                reexports.append(source)
                continue
        violations.append(f"videowipe.detect:{node.lineno} contains {ast.unparse(node)}")
    assert not violations, "\n".join(violations)
    assert reexports, "videowipe.detect must re-export detection members"


def test_print_only_in_command_modules_and_confirmation_prompt():
    engine = MODULES["videowipe.engine"]
    prompt_nodes = {
        node
        for cls in engine.body if isinstance(cls, ast.ClassDef) and cls.name == "WipeEngine"
        for method in cls.body if isinstance(method, ast.FunctionDef) and method.name == "_confirm_candidates"
        for statement in method.body
        for node in ast.walk(statement)
    }
    violations = []
    for module, tree in MODULES.items():
        if module in COMMAND_MODULES:
            continue
        builtins_names = {"builtins"} | {
            reference for target, reference, _ in _static_imports(tree, PACKAGES[module])
            if target == "builtins"
        }
        violations.extend(
            f"{module}:{node.lineno} uses print"
            for node in ast.walk(tree)
            if node not in prompt_nodes and _is_print_reference(node, builtins_names)
        )
    assert not violations, "\n".join(violations)


def _is_print_reference(node, builtins_names):
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "builtins":
        return any(alias.name == "print" for alias in node.names)
    if isinstance(node, ast.Name):
        return isinstance(node.ctx, ast.Load) and node.id == "print"
    if access := _attribute_access(node):
        owner, member = access
        return member == "print" and _reference(owner) in builtins_names
    return False


def _reference(node):
    if isinstance(node, ast.Call):
        node = node.func
    return ast.unparse(node) if isinstance(node, (ast.Name, ast.Attribute)) else None


def _attribute_access(node):
    if isinstance(node, ast.Attribute):
        return node.value, node.attr
    if (
        isinstance(node, ast.Call)
        and _reference(node.func) in {"getattr", "setattr", "hasattr", "delattr"}
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    ):
        return node.args[0], node.args[1].value
    return None


def _private_engine_accesses(tree, imports):
    """Find private imports and member access through static engine references."""
    engine_module = "videowipe.engine"
    engine_class = f"{engine_module}.WipeEngine"
    constructors = {"videowipe.WipeEngine", engine_class}
    receivers = {engine_module}
    for target, reference, line in imports:
        if target in {engine_class, "videowipe.WipeEngine"}:
            constructors.add(reference)
        elif target == engine_module:
            receivers.add(reference)
            constructors.add(f"{reference}.WipeEngine")
        elif target == "videowipe":
            receivers.add(f"{reference}.engine")
            constructors.update({f"{reference}.WipeEngine", f"{reference}.engine.WipeEngine"})
        elif target.startswith(f"{engine_module}._"):
            yield target.split(".")[2], line

    def annotated_engine(annotation):
        return annotation is not None and any(
            _reference(part) in constructors for part in ast.walk(annotation)
        )

    assignments = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and annotated_engine(node.returns):
            receivers.update({node.name, f"self.{node.name}", f"cls.{node.name}"})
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
        if access := _attribute_access(node):
            owner, member = access
            if member.startswith("_") and _reference(owner) in constructors | receivers:
                yield member, node.lineno


def test_server_uses_public_engine_interfaces():
    inpainter_imports = []
    private_accesses = []
    for module, tree in MODULES.items():
        if not _under(module, "videowipe.server"):
            continue
        imports = list(_internal_imports(module))
        inpainter_imports.extend(
            f"{module}:{line} imports {target}"
            for target, _, line in imports if _under(target, "videowipe.inpainters")
        )
        private_accesses.extend(
            f"{module}:{line} accesses {member}"
            for member, line in _private_engine_accesses(tree, imports)
        )
    assert not inpainter_imports + private_accesses, "\n".join(inpainter_imports + private_accesses)
