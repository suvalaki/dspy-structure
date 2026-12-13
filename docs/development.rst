Development and quality checks
===============================

Use Python 3.12 and 3.13 with the existing lock. Runtime dependency versions remain
DSPy 3.5.0, Optuna 5.1.0 and NumPy 2.5.5. Ruff's lint families, ignores, 120-column
formatting, double quotes, indentation and Python target mirror the pinned DSPy
revision; extension paths and first-party package names are the scoped adaptation.
Retained upstream settings live under ``evidence/upstream``.

.. code-block:: powershell

   uv sync --locked --extra dev --extra docs
   uv run --locked ruff check .
   uv run --locked ruff format --check .
   uv run --locked pre-commit run --all-files
   uv run --locked ty check
   uv run --locked python -m coverage run -m pytest -q
   uv run --locked python -m coverage json -o evidence/coverage.json
   uv run --locked python -m coverage report -m
   uv run --locked python scripts/check_coverage.py evidence/coverage.json
   uv run --locked python scripts/check_docs.py
   uv run --locked sphinx-build -W --keep-going -b html docs docs/_build/html
   uv run --locked sphinx-build -W --keep-going -b doctest docs docs/_build/doctest
   uv run --locked python scripts/check_canonical_examples.py
   uv run --locked python -m benchmarks.run --seeds 0 1 --budget 6 --output build/benchmark-complete-architectures.json

Coverage uses branch measurement, includes import-time code and measures core plus
cookbook implementation modules. The separate checker enforces at least 90%
statements and 85% branches overall, and at least 85% statements per substantive
module. No weakened exclusions, implementation-mirroring tests or omitted failure
paths substitute for these gates. Retain machine-readable reports and inspect
uncovered branches. ``ty`` checks only its explicit configured scope; it is not a
claim of whole-project static verification.

Each cookbook project owns its tests and pytest configuration. Check package-local
collection before aggregate coverage:

.. code-block:: powershell

   uv run --locked --directory cookbook/shared --group test python -m pytest --collect-only -qq
   uv run --locked --directory cookbook/boolq --group test python -m pytest --collect-only -qq

Repeat for ``sst2``, ``ag_news``, ``gsm8k``, ``squad``, ``decision`` and
``sampler_comparison`` and ``hotpotqa``. Root pytest collects all nine cookbook suites plus
core/integration tests. Offline tests use
synthetic rows and deterministic modules or mock only provider boundaries. They
must not load actual dotenv files, download datasets, contact providers or read
credentials. Library imports must install no logging handlers.

DecisionSampler boundary tests must exercise native System One requests and
probability responses. Ordinary chat models are rejection cases, not alternative
semantic-sampler fixtures. Keep task chat mocks independent from native decision
models so a passing test cannot hide a transport mismatch.

Sampler-comparison tests exercise optional-target/full-budget execution and
first-target accounting, including repeated/failed/pruned attempts, nonhits,
null targetless metrics, omitted targetless attainment rows, best-score
progression and separate heldout assessment. Data tests verify
pairing with one effective data seed per sampler block, per-seed schema-5 hashes
and row IDs, reproducible variation, modulo wrapping and selection/heldout
disjointness. Cached-pool tests preserve reserved calibration rows, stratify only
eligible rows and prove inspect mode reads no data file. Official partition
sampling and cached role reshuffling remain distinct conditions. Callback tests check lifecycle
context and one campaign study parent with direct trial/assessment/optimization
children, sampler/seed parameters and preserved caller-owned scopes. Terminal
reports and enabled plots belong to the study parent rather than model traces.
Native MLflow/DSPy integration tests use local tracking storage and mocked model
transport, including native decision responses. They must not infer sampler
quality from mocked traces or restore deleted benchmark timing machinery.

Plot checks use recorded one-based attempts with dynamic seeds and budgets,
explicit aggregate support, null scores and early-stopped/missing runs. Verify
that explicit ``StudyArtifactsCallback`` generates terminal local plots without
MLflow, including honest empty/failed campaigns. Empty callback defaults and
inspection create no plots. Verify once-only campaign-end invocation, reverse
ordering that prepares artifacts before upload, detached snapshots, all terminal
hooks attempted on failure and preservation of the original exception. Reuse the pinned Matplotlib
dependency; rendering performs no model calls or extra evaluations.

Trace-grouping checks retain native DSPy roots and their active child runs. Verify
separate native session paths for trial decisions, trial selection articles and
heldout assessment, with identity/split tags and reference/metric assessments
preserved. Group metadata must not create wrapper spans, annotate unrelated
calls or leak beyond the runner's lifecycle. Disabled tracing remains inert.

``scripts/check_docs.py`` verifies that all four exports and supported argument
boundaries are documented. ``scripts/check_canonical_examples.py`` executes the
seven learning commands in fresh processes. Sphinx doctests exercise explicit
construction, native objectives, replay, mocked semantic evidence and cookbook
reference materialization. Live commands are examples for explicit opt-in only,
never executed by doctests.

Middleware tests must verify the native structured ``state.inputs.evidence``,
changed question/criteria content, immutable action-contract checks, stage order,
fresh call state, minimization-aware history and explicit code/summarization
paths. Complete-architecture checks verify identical native categorical domains,
initial full-catalog requests, completed-only exclusion, all-history defaults,
remaining-singleton selection without another model call and clean exhaustion.
Compact-context tests inspect the actual native request: no candidate metadata
copy in evidence, generic descriptions/direct children once in criteria,
architecture criteria referencing full shared catalogs and one referenced source
record per class. Canonical IDs, replay maps, bound prompts and all requested
score history must survive that removal of duplication.
Forced/enqueued native values keep their normal Optuna behavior. Native Random
and TPE repeat policies must remain intact and recorded separately from decision
exclusion. Replay must preserve original nested classes and behavior.
The complete middleware lesson runs through the same native mocked
provider boundary as the simpler decision lesson.

The CI workflows run matching quality/docs commands on both supported Python
versions. Consult ``IMPLEMENTATION_STATUS.md`` for actual outcomes and blockers;
a documented command is not evidence that it passed. This breaking prerelease
updates local metadata and documentation only; tagging, publishing and pushing
require separate authorization.
