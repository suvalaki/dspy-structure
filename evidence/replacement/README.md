# 0.2.0rc1 replacement validation — 2026-11-29

This is new offline engineering evidence for the breaking explicit-construction replacement, based on HEAD 126e1dc4e7069167070e3b064ff957b8b17c5847. The replacement remains uncommitted/unpushed. Earlier evidence outside this directory describes its original 0.1 implementation.

## Results

- Python 3.12.14: **546 passed**, no failures/skips, 82.12 seconds.
- Python 3.13.18: **546 passed**, no failures/skips, 73.28 seconds, ResourceWarning treated as error.
- Both branch measurements: **2,059/2,070 statements (99.4686%)** and **351/362 branches (96.9613%)**. Lowest module statement result **91.6667%**. Existing thresholds/exclusions are unchanged.
- Core: four modules, 476 lines including docstrings/comments, compared with nineteen modules/4,222 lines at the baseline. Public exports: Registry, Build, TypedModule, DecisionSampler. This size comparison describes the breaking scope reduction; it is not a quality metric.
- Package-local collection on both interpreters: shared 134, sst2 29, ag_news 22, boolq 23, gsm8k 36, squad 35, decision 130; **409 cookbook cases**, also included in the aggregate suites. Root adds 130 core/native cases and seven historical-preservation integration cases.
- Ruff lint/format (130 Python files), configured ty scope, all eight pre-commit hooks, lock check and git diff whitespace check pass. Local hooks used a temporary Git index; the real index hash remained unchanged. No staging/commit/push/tag occurred.
- Strict fresh HTML builds on both interpreters: 23 Sphinx sources, no Sphinx warnings. All **14 doctest blocks** pass on both, and four lessons execute in fresh processes on both. API drift check covers four exports/eighteen supported parameters.
- Synthetic mock benchmark: eleven exhaustive reference architectures, ten runs across two seeds/five sampler modes, sixty trials; each run uses thirty metric calls. Forty semantic requests correspond to forty mocked HTTP responses. This verifies mechanics, not model/search-policy superiority. Historical measurements are untouched.
- All eight 0.2.0rc1 sdists build offline. All eight wheels were rebuilt from those sdists in short temporary paths and their Python files exactly match the final source, with no old removed modules or stale internal pins.
- All eight project wheels install offline into an ignored isolated environment. Module/console help/default inspection and all recipe references execute outside the checkout with network/dotenv blocked. All installed project versions are 0.2.0rc1; pinned native versions and 173 applicable dependency requirements validate through importlib.metadata/packaging.

## Qualification: dependency bootstrap and Windows tooling

A fully fresh offline third-party dependency install could not resolve missing cached native wheels (including aiohttp and NumPy). No network acquisition or environment upgrade was authorized or performed. The isolated project-wheel checks therefore reused the existing unchanged pinned dependency installation via an explicit read-only .pth path. uv pip check scans only the isolated environment's eight local distributions and reports those external dependencies absent; it is **not** claimed as passing. The separate runtime metadata check verifies the actual dependency pool and all project versions. A clean dependency bootstrap should be repeated in CI/a suitably provisioned environment.

The first no-build-isolation invocation lacked the backend in its selected environment. Explicit pinned-interpreter cached build isolation resolved that. Deep Windows paths also caused a recipe sdist-to-wheel build failure; extracting each sdist into a short temporary directory and rebuilding serially succeeded. No package-source workaround or dependency upgrade was introduced.

## Commands and retained evidence

The commands match CI operations; explicit existing interpreter paths and separate coverage-data/output paths avoid changing the shared environment or overwriting historical reports.

```powershell
.venv/Scripts/python.exe -m coverage run --data-file=build/replacement-final-312.coverage -m pytest -q --junitxml=build/replacement-final-pytest312.xml
.venv-313/Scripts/python.exe -m coverage run --data-file=build/replacement-final-313.coverage -m pytest -q -W error::ResourceWarning --junitxml=build/replacement-final-pytest313.xml
.venv/Scripts/python.exe -m coverage json --data-file=build/replacement-final-312.coverage -o build/replacement-final-312.json
.venv/Scripts/python.exe scripts/check_coverage.py build/replacement-final-312.json
.venv/Scripts/python.exe scripts/check_coverage.py build/replacement-final-313.json
.venv/Scripts/ruff.exe check .
.venv/Scripts/ruff.exe format --check .
.venv/Scripts/ty.exe check
.venv/Scripts/python.exe -m uv lock --offline --check
.venv/Scripts/python.exe scripts/check_docs.py
.venv/Scripts/python.exe scripts/check_canonical_examples.py
.venv-313/Scripts/python.exe scripts/check_canonical_examples.py
.venv/Scripts/python.exe -m sphinx -W --keep-going -E -b html -d build/replacement-docs312/doctrees docs build/replacement-docs312/html
.venv/Scripts/python.exe -m sphinx -W --keep-going -E -b doctest -d build/replacement-docs312/test-doctrees docs build/replacement-docs312/doctest
.venv-313/Scripts/python.exe -m sphinx -W --keep-going -E -b html -d build/replacement-docs313/doctrees docs build/replacement-docs313/html
.venv-313/Scripts/python.exe -m sphinx -W --keep-going -E -b doctest -d build/replacement-docs313/test-doctrees docs build/replacement-docs313/doctest
.venv/Scripts/python.exe -m benchmarks.run --seeds 0 1 --budget 6 --output build/replacement-guides-benchmark.json
.venv/Scripts/python.exe scripts/check_cookbook_install.py build/replacement-install/Scripts/python.exe build/replacement-installed.json
```

For each cookbook package, collection used its own directory/configuration with each existing interpreter: python -m pytest --collect-only -q -p no:cacheprovider. CI uses the equivalent uv --directory/package test group commands.

Serial builds used python -m uv build --offline --sdist --package PACKAGE --python INTERPRETER --cache-dir .uv-cache --out-dir build/replacement-dist. Each trusted sdist was extracted with tarfile's data filter into a short temporary path; uv build EXTRACTED --offline --wheel with the same interpreter/cache produced the final wheel. Archive audit records hashes and exact source-byte equality. Project-wheel installation used uv pip install --offline --no-deps --python build/replacement-install/Scripts/python.exe WHEELS; its dependency-pool qualification is explicit above.

Retained files include both full coverage JSON reports/separate gates/JUnit XML/doctest outputs, package collection, archive/source audit, installed-wheel inspection, dependency verification, and synthetic mock outputs. Build caches, distributions and environment directories remain ignored.

## Uncovered-path review and limits

No exclusions were added. Native Trial/FixedTrial already reject an ineligible category before Registry's defensive final selection guard (registry.py line 221); real invalid replay tests cover the native failure. Remaining misses are existing optional CLI/loader/strategy defensive paths and the decision entry-point exit branch, visible in the complete coverage reports. Key new construction, callback, contract, probability, failure-accounting and persistence paths have direct positive/negative tests.

Builders remain trusted application code and must construct fresh equivalent state without retaining Build/trial contexts. Runtime checks establish selected nominal declarations and construction interfaces, not behavioral equivalence or arbitrary dependency wiring. Replay recreates initialization, not mutated winning state. Native trial/time limits are boundary checks; the old hard metric reservation framework is removed intentionally. No live/paid calls, actual credentials/dotenv reads, real dataset downloads, untrusted generated code execution, fresh model experiments or remote CI run occurred.
