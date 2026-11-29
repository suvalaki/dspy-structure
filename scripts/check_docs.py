"""Check the small public API and supported argument documentation offline."""

import inspect
import re
from pathlib import Path

import dspy_structure

METHODS = {"Registry": ("register", "dependency", "adapter", "candidates", "build"), "Build": ("child", "shared")}
CONSTRUCTORS = {"Registry", "DecisionSampler"}


def main() -> None:
    """Require references and argument docs for every supported public boundary."""
    root = Path(__file__).resolve().parents[1]
    reference = "\n".join(path.read_text(encoding="utf-8") for path in (root / "docs/reference").glob("*.rst"))
    failures, checked = [], 0
    for name in dspy_structure.__all__:
        exported = getattr(dspy_structure, name)
        if f".. autoclass:: dspy_structure.{name}\n" not in reference:
            failures.append(f"Missing API reference for {name}")
        targets = ([(name, exported)] if name in CONSTRUCTORS else []) + [
            (f"{name}.{method}", getattr(exported, method)) for method in METHODS.get(name, ())
        ]
        for label, target in targets:
            doc = inspect.getdoc(target) or ""
            for parameter in inspect.signature(target).parameters.values():
                if parameter.name in {"self", "cls"}:
                    continue
                if parameter.kind == parameter.VAR_POSITIONAL:
                    continue
                checked += 1
                if re.search(rf"^\s+\*?\*?{re.escape(parameter.name)}(?:\s*\([^\n]*\))?:", doc, re.MULTILINE) is None:
                    failures.append(f"{label}: undocumented parameter {parameter.name}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Documented {len(dspy_structure.__all__)} public exports and {checked} supported parameters.")


if __name__ == "__main__":
    main()
