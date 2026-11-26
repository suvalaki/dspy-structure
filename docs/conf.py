"""Offline Sphinx configuration for API references and executable recipes."""

import sys
from importlib.metadata import version as distribution_version
from pathlib import Path

repository = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repository / "src"))
sys.path.insert(0, str(repository))

project = "DSPy Structure"
release = distribution_version("dspy-structure")
version = release
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.doctest",
]
html_theme = "furo"
html_title = f"DSPy Structure {release}"
exclude_patterns = ["_build"]
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_inherit_docstrings = False
napoleon_numpy_docstring = False
napoleon_use_ivar = True
doctest_global_setup = """
import logging
import dspy
import optuna
optuna.logging.set_verbosity(optuna.logging.ERROR)
logging.getLogger("dspy.evaluate.evaluate").setLevel(logging.ERROR)
dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
from examples.conditional import (PairProgram, Transform, Adjust, Identity, Double,
    Staged, Offset, make_registry, dataset, metric)
from dspy_structure import (ComponentRegistry, ModuleChoice, StructuralOptimizer,
    DecisionSampler, ProgramScoring, ScoringResult, EvaluationContext)
"""
doctest_global_cleanup = "dspy.cache.memory_cache.clear()"
