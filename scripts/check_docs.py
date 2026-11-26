"""Check public API coverage and parameter documentation without network access."""

import inspect
import re
from pathlib import Path

import dspy_structure

METHODS = {
    "ComponentRegistry": ("register", "register_module", "find", "get", "snapshot", "clear"),
    "ComponentSpec": ("instantiate",),
    "StructuralOptimizer": ("compile", "reconstruct"),
    "DecisionContext": ("with_extension", "to_json"),
    "ScoringStrategy": ("estimate_metric_calls", "score"),
    "ProgramScoring": ("estimate_metric_calls", "score"),
    "ContextMiddleware": ("__call__",),
}


def main() -> None:
    """Fail if an exported class/function or its parameters lack documentation."""
    root = Path(__file__).resolve().parents[1]
    reference = "\n".join(path.read_text(encoding="utf-8") for path in (root / "docs/reference").glob("*.rst"))
    failures = []
    checked = 0
    for name in dspy_structure.__all__:
        exported = getattr(dspy_structure, name)
        if inspect.isclass(exported):
            directive = "autoexception" if issubclass(exported, BaseException) else "autoclass"
        else:
            directive = "autofunction"
        if f".. {directive}:: dspy_structure.{name}\n" not in reference:
            failures.append(f"Missing API reference for {name}")
        targets = [(name, exported)] + [
            (f"{name}.{method}", getattr(exported, method)) for method in METHODS.get(name, ())
        ]
        for label, target in targets:
            doc = inspect.getdoc(target) or ""
            parameters = inspect.signature(target).parameters.values()
            if isinstance(target, type) and all(
                param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) for param in parameters
            ):
                # Native generic module classes may expose a variadic __new__
                # while retaining explicit parameters on their inherited init.
                parameters = inspect.signature(target.__init__).parameters.values()
            for param in parameters:
                if param.name in ("self", "cls") or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                    continue
                checked += 1
                if re.search(rf"^\s+{re.escape(param.name)}(?:\s*\([^\n]*\))?:", doc, re.MULTILINE) is None:
                    failures.append(f"{label}: undocumented parameter {param.name}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Documented {len(dspy_structure.__all__)} public exports and {checked} parameters.")


if __name__ == "__main__":
    main()
