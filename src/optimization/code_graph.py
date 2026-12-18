"""Codebase graph index (AST map): module -> imports / classes / functions, used during development to
load only the files a change touches instead of stuffing whole files into LLM context.

    python -m src.optimization.code_graph            # writes docs/code_graph.json
    python -m src.optimization.code_graph --deps src.graph.builder   # prints transitive internal deps
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


def _module_name(root: Path, path: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def build_index(root: str = ".", package: str = "src") -> dict:
    rootp = Path(root).resolve()
    mods: dict[str, dict] = {}
    for path in sorted((rootp / package).rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imports |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                imports.add(n.module)
                imports |= {f"{n.module}.{a.name}" for a in n.names}
        mods[_module_name(rootp, path)] = {
            "file": path.relative_to(rootp).as_posix(),
            "lines": len(path.read_text(encoding="utf-8").splitlines()),
            "classes": [n.name for n in tree.body if isinstance(n, ast.ClassDef)],
            "functions": [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))],
            "imports": sorted(imports),
        }
    names = set(mods)
    for m in mods.values():                                   # keep only internal edges
        m["internal_imports"] = sorted({i for i in m["imports"] if i in names})
        del m["imports"]
    return {"package": package, "modules": mods}


def dependencies(index: dict, module: str) -> list[str]:
    """Transitive internal dependencies of `module` (what to read before editing it)."""
    seen, stack = set(), [module]
    while stack:
        for d in index["modules"].get(stack.pop(), {}).get("internal_imports", []):
            if d not in seen:
                seen.add(d)
                stack.append(d)
    return sorted(seen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/code_graph.json")
    ap.add_argument("--deps")
    a = ap.parse_args()
    idx = build_index()
    if a.deps:
        print("\n".join(dependencies(idx, a.deps)))
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(idx, indent=1))
    print(f"[code_graph] {len(idx['modules'])} modules -> {a.out}")


if __name__ == "__main__":
    main()
