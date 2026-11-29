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
import warnings
from dspy_structure import get_default_registry, resolve_program
from dspy_structure.errors import LegacyAPIWarning

warnings.simplefilter("error", LegacyAPIWarning)
name = sys.argv[1]
module = importlib.import_module("dspy_structure_cookbook_" + name)
before = get_default_registry().components
first, second = module.build(), module.build()
assert first.registry is not second.registry
assert get_default_registry().components == before
for params in first.references.values():
    resolve_program(first.student, registry=first.registry, params=params)
print(json.dumps({"recipe": name, "references": len(first.references), "source": module.__file__}))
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
            assert "LegacyAPIWarning" not in completed.stderr
            return completed.stdout

        for name in ("sst2", "ag_news", "boolq", "gsm8k", "squad", "decision"):
            module = "dspy_structure_cookbook_" + name
            console = python.parent / ("dspy-cookbook-" + name + (".exe" if os.name == "nt" else ""))
            help_text = run([python, "-m", module, "--help"])
            assert "--task.model" in help_text and "--run" in help_text
            assert "--task.model" in run([console, "--help"])
            inspection = run([python, "-m", module])
            assert json.loads(inspection)["settings"]["run"] is False
            assert json.loads(run([console]))["settings"]["run"] is False
            record = {
                "recipe": name,
                "module_and_console": "passed",
                "help_sha256": hashlib.sha256(help_text.encode()).hexdigest(),
            }
            if name != "decision":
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
