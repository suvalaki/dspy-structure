"""Offline Sphinx configuration for explicit construction and native search."""

import sys
from pathlib import Path

import tomllib

repository = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repository / "src"))
sys.path.insert(0, str(repository))
sys.path.insert(0, str(repository / "cookbook/sampler_comparison/src"))
sys.path.insert(0, str(repository / "cookbook/hotpotqa/src"))
project = "DSPy Structure"
release = tomllib.loads((repository / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
version = release
extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode", "sphinx.ext.doctest"]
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
"""
