#!/usr/bin/env python3
"""Generate the standalone Triton/TileLang kernel package from SGLang sources.

kernels/specs/python_kernel_modules.json names, per source module, the kernel
definitions the AOT packages compile. This tool reads those modules from the
downloaded release, keeps each named definition verbatim together with
the module-level helpers, constants and imports it references (following
`from sglang... import` across modules), and writes them as the package
`qvac_grid_triton_kernels` (sglang.X -> qvac_grid_triton_kernels.X). The result imports
triton, tilelang and the standard library, plus explicitly overridden Torch
pointer annotations, so the build tools need no installed release.

Values the source modules choose at import time from the environment or the
local GPU cannot be extracted verbatim; the spec's `overrides` pin them to the
build target as literal source. First-party kernels
(kernels/build/python_kernels) are copied into the package unchanged.

Usage:
  extract_python_kernels.py --sglang-root <sglang release tree> --output <dir>
"""

from __future__ import annotations

import kernel_specs

import argparse
import ast
import builtins
import hashlib
import json
import os
import shutil
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = kernel_specs.directory() / "python_kernel_modules.json"
FIRST_PARTY = REPO / "kernels" / "build" / "python_kernels"
PACKAGE = "qvac_grid_triton_kernels"
# Written last into a generated package; a package without it is partial.
COMPLETE_MARKER = ".complete"

# Third-party modules the extracted kernels may import.
ALLOWED_IMPORTS = ("triton", "tilelang", "math", "typing", "functools")
BUILTINS = set(dir(builtins))


class ExtractError(RuntimeError):
    pass


@dataclass
class Binding:
    """A module-level name and the statement that defines it."""

    name: str
    node: ast.stmt
    kind: str  # "def", "assign" or "import"
    module: str | None = None  # for imports: the imported module
    attr: str | None = None  # for from-imports: the imported attribute
    conditional: bool = False
    branches: int = 1


@dataclass
class Module:
    name: str  # dotted source module name, e.g. sglang.kernels.ops.x
    path: Path
    source: str
    tree: ast.Module
    bindings: dict[str, Binding] = field(default_factory=dict)


def allowed(module: str) -> bool:
    return any(module == a or module.startswith(a + ".") for a in ALLOWED_IMPORTS)


def module_path(root: Path, name: str) -> Path:
    base = root / "python" / Path(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.exists():
            return candidate
    raise ExtractError(f"SGLang has no module {name} ({base})")


def absolute_import(module: Module, node: ast.ImportFrom) -> str:
    """Resolve a `from ... import` to an absolute module name.

    Resolve `from .x import y` against the importing package, as Python does.
    """
    if not node.level:
        return node.module or ""
    package = module.name.split(".")
    if module.path.name != "__init__.py":
        package = package[:-1]
    if node.level - 1 > len(package) - 1:
        raise ExtractError(f"{module.name}: relative import beyond the top-level package")
    base = package[:len(package) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def collect_bindings(module: Module) -> None:
    seen_in_branches: dict[str, int] = {}

    fallback_depth = 0

    def bind(name: str, node: ast.stmt, kind: str, conditional: bool, **extra):
        # `except ImportError:` fallbacks only apply when the import fails; the
        # build environment has every allowed package installed, so the `try`
        # binding is the one Python would use.
        if fallback_depth and name in module.bindings:
            return
        if conditional:
            seen_in_branches[name] = seen_in_branches.get(name, 0) + 1
        module.bindings[name] = Binding(name, node, kind, conditional=conditional, **extra)

    def visit(body: list[ast.stmt], conditional: bool) -> None:
        nonlocal fallback_depth
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bind(node.name, node, "def", conditional)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for leaf in ast.walk(target):
                        if isinstance(leaf, ast.Name):
                            bind(leaf.id, node, "assign", conditional)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".")[0]
                    target = alias.name if alias.asname else alias.name.split(".")[0]
                    bind(local, node, "import", conditional, module=target)
            elif isinstance(node, ast.ImportFrom):
                target = absolute_import(module, node)
                for alias in node.names:
                    bind(alias.asname or alias.name, node, "import", conditional,
                         module=target, attr=alias.name)
            elif isinstance(node, ast.If):
                visit(node.body, True)
                visit(node.orelse, True)
            elif isinstance(node, ast.Try):
                visit(node.body, True)
                fallback_depth += 1
                for handler in node.handlers:
                    visit(handler.body, True)
                fallback_depth -= 1

    visit(module.tree.body, False)
    for name, count in seen_in_branches.items():
        module.bindings[name].branches = count


def free_names(node: ast.AST) -> set[str]:
    """Names a definition reads that are not bound inside it."""
    loads: set[str] = set()
    local: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            (loads if isinstance(child.ctx, ast.Load) else local).add(child.id)
        elif isinstance(child, ast.arg):
            local.add(child.arg)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if child is not node:
                local.add(child.name)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        # Decorators and defaults are evaluated in module scope.
        outer = list(node.decorator_list)
        if not isinstance(node, ast.ClassDef):
            outer += node.args.defaults + node.args.kw_defaults
        for expr in outer:
            if expr is not None:
                loads |= {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}
        local.discard(node.name)
    return (loads - local) - BUILTINS


def statement_text(module: Module, node: ast.stmt) -> str:
    first = node.lineno
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.decorator_list:
        first = min(d.lineno for d in node.decorator_list)
    lines = module.source.splitlines()[first - 1:node.end_lineno]
    return textwrap.dedent("\n".join(lines))


class Extractor:
    def __init__(self, root: Path, spec: dict):
        self.root = root
        self.overrides: dict[str, dict] = spec.get("overrides", {})
        self.modules: dict[str, Module] = {}
        # module -> names requested (definitions to keep)
        self.wanted: dict[str, set[str]] = {}
        # module -> import statements (canonical text)
        self.imports: dict[str, set[str]] = {}

    def load(self, name: str) -> Module:
        if name not in self.modules:
            path = module_path(self.root, name)
            source = path.read_text()
            module = Module(name, path, source, ast.parse(source, str(path)))
            collect_bindings(module)
            self.modules[name] = module
        return self.modules[name]

    def request(self, module_name: str, names: list[str]) -> None:
        pending = [(module_name, n) for n in names]
        while pending:
            mod_name, name = pending.pop()
            wanted = self.wanted.setdefault(mod_name, set())
            if name in wanted:
                continue
            wanted.add(name)
            module = self.load(mod_name)
            override = self.overrides.get(mod_name, {}).get(name)
            if override is not None:
                for line in override.get("imports", []):
                    self.imports.setdefault(mod_name, set()).add(line)
                continue
            binding = module.bindings.get(name)
            if binding is None:
                raise ExtractError(f"{mod_name}: no module-level definition of {name!r}")
            if binding.branches > 1:
                raise ExtractError(
                    f"{mod_name}: {name!r} is defined in {binding.branches} branches; "
                    "pin it with an override")
            if binding.kind == "import":
                wanted.discard(name)
                pending.extend(self.resolve_import(mod_name, binding))
                continue
            for free in sorted(free_names(binding.node)):
                if free in module.bindings or free in self.overrides.get(mod_name, {}):
                    pending.append((mod_name, free))
                else:
                    raise ExtractError(f"{mod_name}.{name}: unresolved name {free!r}")

    def resolve_import(self, mod_name: str, binding: Binding) -> list[tuple[str, str]]:
        imports = self.imports.setdefault(mod_name, set())
        target = binding.module or ""
        if target == "sglang" or target.startswith("sglang."):
            if binding.attr is None:
                raise ExtractError(f"{mod_name}: `import {target}` is not supported")
            local = PACKAGE + target[len("sglang"):]
            alias = f" as {binding.name}" if binding.name != binding.attr else ""
            imports.add(f"from {local} import {binding.attr}{alias}")
            return [(target, binding.attr)]
        if not allowed(target):
            raise ExtractError(
                f"{mod_name}: {binding.name!r} comes from {target!r}, which the "
                "standalone kernels may not import; pin it with an override")
        if binding.attr is None:
            local_root = target.split(".")[0]
            if binding.name == local_root:
                imports.add(f"import {target}")
            else:
                imports.add(f"import {target} as {binding.name}")
        else:
            alias = f" as {binding.name}" if binding.name != binding.attr else ""
            imports.add(f"from {target} import {binding.attr}{alias}")
        return []

    def render(self, mod_name: str) -> str:
        module = self.modules[mod_name]
        wanted = self.wanted.get(mod_name, set())
        overrides = self.overrides.get(mod_name, {})
        blocks: list[tuple[int, str]] = []
        emitted: set[int] = set()
        for name in wanted:
            if name in overrides:
                text = overrides[name]["source"].rstrip()
                if text:  # an import-only override emits no statement
                    line = module.bindings[name].node.lineno if name in module.bindings else 0
                    blocks.append((line, text))
                continue
            node = module.bindings[name].node
            if id(node) in emitted:
                continue
            emitted.add(id(node))
            blocks.append((node.lineno, statement_text(module, node)))
        rel = module.path.relative_to(self.root / "python").as_posix()
        header = (
            f"# Generated from SGLang {rel} by tools/aot/extract_python_kernels.py.\n"
            "# Kernel definitions are verbatim; values SGLang chooses at import\n"
            "# time are pinned by kernels/specs/python_kernel_modules.json.\n")
        imports = sorted(self.imports.get(mod_name, set()),
                         key=lambda s: (s.startswith("from "), s))
        body = "\n\n\n".join(text for _, text in sorted(blocks, key=lambda b: b[0]))
        return header + "\n" + "\n".join(imports) + "\n\n\n" + body + "\n"


def output_path(output: Path, mod_name: str) -> Path:
    parts = mod_name.split(".")[1:]
    return output / PACKAGE / Path(*parts).with_suffix(".py")


def write_package(extractor: "Extractor", output: Path) -> list:
    """Writes the package under `output`; COMPLETE_MARKER is written last."""
    package = output / PACKAGE
    written = []
    for mod_name in sorted(extractor.wanted):
        if not extractor.wanted[mod_name] and mod_name not in extractor.imports:
            continue
        path = output_path(output, mod_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(extractor.render(mod_name))
        written.append(path)
    for src in sorted(FIRST_PARTY.rglob("*.py")):
        if src.name.startswith("."):
            continue
        dst = package / src.relative_to(FIRST_PARTY)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        written.append(dst)
    for directory in {p.parent for p in written} | {package}:
        while directory != output and directory.is_relative_to(package):
            (directory / "__init__.py").touch()
            directory = directory.parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(output).as_posix().encode())
        digest.update(path.read_bytes())
    (package / "SOURCES_SHA256").write_text(digest.hexdigest() + "\n")
    # Triton records each kernel source file's mtime in the cubin's
    # .debug_line, so a regenerated package would otherwise change every
    # cubin's bytes. (Stale bytecode cannot match: the package is recreated.)
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))
    for path in package.rglob("*"):
        os.utime(path, (epoch, epoch))
    (package / COMPLETE_MARKER).write_text(digest.hexdigest() + "\n")
    for path in (package / COMPLETE_MARKER, package):
        os.utime(path, (epoch, epoch))
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="directory receiving the qvac_grid_triton_kernels package")
    parser.add_argument("--spec", type=Path, default=SPEC)
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text())
    extractor = Extractor(args.sglang_root, spec)
    try:
        for entry in spec["modules"]:
            extractor.request(entry["module"], entry["kernels"])
    except ExtractError as error:
        print(f"extract_python_kernels: {error}", file=sys.stderr)
        return 1

    # Generate into a staging directory next to the target, mark it complete
    # last, then move it into place: a reader never sees a partial package,
    # and a package without COMPLETE_MARKER is known to be partial.
    args.output.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{PACKAGE}.", dir=args.output))
    try:
        written = write_package(extractor, staging)
        final = args.output / PACKAGE
        if final.exists():
            # Replace the previous package: move it aside, then rename.
            stale = Path(tempfile.mkdtemp(prefix=f".{PACKAGE}.stale.", dir=args.output))
            try:
                final.rename(stale / PACKAGE)
            except FileNotFoundError:
                pass
            (staging / PACKAGE).rename(final)
            shutil.rmtree(stale, ignore_errors=True)
        else:
            (staging / PACKAGE).rename(final)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    package = final
    print(f"extract_python_kernels: {len(written)} modules -> {package}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
