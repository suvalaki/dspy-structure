"""Verify installed cookbook wheels outside the checkout with provider calls blocked.

Usage: python scripts/check_cookbook_install.py INSTALLED_PYTHON OUTPUT_JSON
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

GUARDS = """
import atexit
import os
import socket
import urllib.request
import dotenv
import dotenv.main

def forbidden(*args, **kwargs):
    raise AssertionError("Installed inspection must not access network or dotenv")

socket.socket.connect = forbidden
socket.socket.connect_ex = forbidden
socket.create_connection = forbidden
urllib.request.urlopen = forbidden
dotenv.dotenv_values = forbidden
dotenv.main.dotenv_values = forbidden
dotenv.find_dotenv = forbidden
dotenv.main.find_dotenv = forbidden
before = dict(os.environ)

def check_environment():
    if dict(os.environ) != before:
        os._exit(99)

atexit.register(check_environment)
"""

REFERENCES = """
import importlib
import json
import sys
import optuna
name = sys.argv[1]
module = importlib.import_module("dspy_structure_cookbook_" + name)
first, second = module.build(), module.build()
assert first.registry is not second.registry
for params in first.references.values():
    first.registry.build(first.root_signature, optuna.trial.FixedTrial(params))
print(json.dumps({"recipe": name, "references": len(first.references), "source": module.__file__}))
"""

COMPARISON_REFERENCES = """
import json
import optuna
from dspy_structure_cookbook_ag_news.comparison import build_comparison
portfolio = build_comparison()
for params in portfolio.configurations:
    portfolio.registry.build(portfolio.root_signature, optuna.trial.FixedTrial(dict(params)))
print(json.dumps({"recipe": "sampler_comparison", "configurations": len(portfolio.configurations)}))
"""


HOTPOTQA_REFERENCES = """
import json
import optuna
from dspy_structure_cookbook_hotpotqa.portfolio import architecture_catalog, build_comparison
portfolio = build_comparison()
for identifier in architecture_catalog():
    portfolio.registry.build(portfolio.root_signature, optuna.trial.FixedTrial({"root": identifier}))
print(json.dumps({"recipe": "hotpotqa", "configurations": len(architecture_catalog())}))
"""


def check(python: Path) -> dict:
    """Run actual installed modules, console scripts and scorer-free references."""
    python = python.resolve()
    records = []
    with tempfile.TemporaryDirectory(prefix="cookbook-installed-") as temporary:
        directory = Path(temporary)
        (directory / "sitecustomize.py").write_text(GUARDS, encoding="utf-8")
        environment = dict(os.environ, PYTHONPATH=str(directory))

        def run(arguments):
            completed = subprocess.run(
                [str(item) for item in arguments],
                cwd=directory,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
                timeout=45,
            )
            return completed.stdout

        for name in ("sst2", "ag_news", "boolq", "gsm8k", "squad", "decision", "sampler_comparison", "hotpotqa"):
            module = "dspy_structure_cookbook_" + name
            console_name = name.replace("_", "-") if name == "sampler_comparison" else name
            console = python.parent / ("dspy-cookbook-" + console_name + (".exe" if os.name == "nt" else ""))
            help_text = run([python, "-m", module, "--help"])
            assert "--task.model" in help_text and "--run" in help_text
            assert "--task.model" in run([console, "--help"])
            for arguments in ([python, "-m", module], [console]):
                inspection = json.loads(run(arguments))
                if name == "sampler_comparison":
                    assert len(inspection["configurations"]) == 39 and inspection["target_percent"] is None
                elif name == "hotpotqa":
                    assert inspection["settings"]["run"] is False and inspection["architecture_count"] == 192
                    assert len(inspection["architectures"]) == 192
                else:
                    assert inspection["settings"]["run"] is False
            record = {
                "recipe": name,
                "module_and_console": "passed",
                "help_sha256": hashlib.sha256(help_text.encode()).hexdigest(),
            }
            if name == "sampler_comparison":
                record.update(json.loads(run([python, "-c", COMPARISON_REFERENCES])))
            elif name == "hotpotqa":
                record.update(json.loads(run([python, "-c", HOTPOTQA_REFERENCES])))
            elif name != "decision":
                assert run([console, "--list"]).strip() == name
                record.update(json.loads(run([python, "-c", REFERENCES, name])))
            records.append(record)
        assert sorted(path.name for path in directory.iterdir()) == ["__pycache__", "sitecustomize.py"]
    return {"python": str(python), "outside_checkout": True, "network_and_dotenv": "blocked", "records": records}


if __name__ == "__main__":
    output = Path(sys.argv[2])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(check(Path(sys.argv[1])), indent=2) + "\n", encoding="utf-8")
    print("Installed cookbook module, console and reference checks passed.")
