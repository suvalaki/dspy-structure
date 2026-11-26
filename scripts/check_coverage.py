"""Enforce independent statement, branch and substantive-module coverage floors."""

import json
import sys
from pathlib import Path


def check(path: Path) -> dict:
    """Read coverage.py JSON and fail if any mandatory threshold is missed."""
    report = json.loads(path.read_text(encoding="utf-8"))
    totals = report["totals"]
    statements = 100 * totals["covered_lines"] / totals["num_statements"]
    branches = 100 * totals["covered_branches"] / totals["num_branches"]
    modules = {
        name: 100 * info["summary"]["covered_lines"] / info["summary"]["num_statements"]
        for name, info in report["files"].items()
        if info["summary"]["num_statements"]
    }
    result = {"statement_percent": statements, "branch_percent": branches, "module_statement_percent": modules}
    failures = []
    if statements < 90:
        failures.append(f"Overall statements {statements:.2f}% < 90%")
    if branches < 85:
        failures.append(f"Overall branches {branches:.2f}% < 85%")
    failures.extend(f"{name}: statements {percent:.2f}% < 85%" for name, percent in modules.items() if percent < 85)
    if failures:
        raise SystemExit("\n".join(failures))
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1] if len(sys.argv) > 1 else "evidence/coverage.json")), indent=2))
