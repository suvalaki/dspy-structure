"""The optional shared catalog stays lazy without installed recipes."""

import subprocess
import sys


def test_shared_catalog_import_does_not_import_recipe_packages_or_optional_data():
    script = """
import sys
from dspy_structure_cookbook import catalog
assert len(catalog.TASK_NAMES) == 5
assert not any(name.startswith('dspy_structure_cookbook_') for name in sys.modules)
assert 'datasets' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=30)
