Build and maintain documentation
================================

Run these commands from the repository root:

.. code-block:: console

   uv sync --locked --extra dev --extra docs

   uv run --locked --extra docs sphinx-build -W --keep-going -b html docs docs/_build/html

   uv run --locked --extra docs sphinx-build -W --keep-going -b doctest docs docs/_build/doctest

   uv run --locked --extra dev --extra docs python scripts/check_docs.py

   uv run --locked --extra dev python scripts/check_canonical_examples.py

HTML builds treat warnings as errors, including broken internal document links
and autodoc import errors. Doctests execute offline recipes against the pinned
DSPy and Optuna packages. The reference checker verifies that every public export
has an API directive and that documented public parameter names agree with the
actual signatures. CI runs all three checks and retains the HTML and doctest
artifacts. Docs and canonical examples treat ``LegacyAPIWarning`` as an error;
the :doc:`guides/migration` guide captures expected warnings explicitly.
No automatic public documentation deployment is configured for this
private repository.

Documentation uses Sphinx autodoc, Napoleon for Google Python docstrings, MyST
for existing Markdown, and the Furo theme. These are pinned in the ``docs`` extra
and ``uv.lock``. Generated output belongs under ``docs/_build`` and is ignored.
No external intersphinx inventories are fetched during the build.

Standard Python terminal documentation also works:

.. code-block:: console

   uv run python -m pydoc dspy_structure

   uv run python -m pydoc dspy_structure.StructuralOptimizer

Public exports are visible through ``dir`` and ``help`` while imports remain lazy.

When changing a public signature, update its Google-style docstring and
:doc:`reference/parameters`, add a relevant executable guide example, then run
the complete quality suite. Live-provider examples must use literal code blocks
and explicit opt-in instructions; never put paid requests in executable doctests.

Upstream build references:

* `Sphinx autodoc <https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html>`_
* `Sphinx doctest <https://www.sphinx-doc.org/en/master/usage/extensions/doctest.html>`_
* `MyST integration <https://myst-parser.readthedocs.io/en/latest/intro.html>`_
