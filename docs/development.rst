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

Publish the Python documentation
--------------------------------

The public site is `DSPy Structure documentation
<https://suvalaki.github.io/dspy-structure/>`_. The ``Python docs`` workflow in
``.github/workflows/docs.yml`` builds and deploys the Sphinx API reference,
parameter guide, examples and cookbook through GitHub Pages. It runs on
relevant ``main`` changes, published releases (including prereleases), and
manual dispatch. A release event checks out its tag; other runs use their
selected ref. The site serves the most recently completed deployment.

The build uses Python 3.12 and the locked ``dev``/``docs`` dependencies. It checks
API coverage, executes offline documentation examples, and builds HTML with
warnings treated as errors before uploading only the generated HTML directory.
Doctree caches stay outside that directory. It does not use model credentials
or download datasets or model weights. Deployment runs in a separate job with
``pages: write`` and ``id-token: write`` permissions and the ``github-pages``
environment. No personal access token or publishing branch is needed.

For a fork, enable **Settings → Pages → Source → GitHub Actions** and allow
``main`` branches plus ``v*`` tags in the ``github-pages`` environment's deployment
policies. GitHub Pages hosting must be available under the repository's plan.
The original repository is public, following the owner's visibility change.
Manual deployment from the CLI is:

.. code-block:: console

   gh workflow run docs.yml --ref main

Local documentation tools
-------------------------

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
