# 0.2.0rc2 adapter replacement validation — 2026-11-29

This is fresh offline engineering evidence for the declared-dependency/constructor-adapter amendment. The preceding unstaged rc1 replacement was preserved as the base, with HEAD still 126e1dc4e7069167070e3b064ff957b8b17c5847. Earlier evidence/replacement reports describe rc1, not this validation. No commit/push/tag/release is authorized.

## Supported semantics

Registry.register declares pre-existing classes and fixed direct nominal dependency contracts; callable factory registration is removed. Registry.adapter accepts canonical IDs or uniquely registered implementation types. In child patterns, omitted/exact Signature entries mean contract fallback; implementation types/IDs mean exact component selection. Type references normalize immediately to actual registered IDs, including explicit overrides. Duplicate IDs/patterns and unknown/ambiguous/wrong-contract references fail.

Dispatch is componentwise partial-order specificity, never registration order or number of exact slots. Native trials select parent, all direct child roots, resolve parent dispatch, then recurse. All active selection/dispatch finishes before application adapters/constructors. Build.child(name, **kwargs) constructs the preselected child once. Unknown/repeated/unconsumed requests fail; caught child failures are not successful consumption. Return class and nominal contract must match exactly. Argument binding occurs normally after parents derive child inputs; constructor failure never retries fallback adapters.

## Actual results

- Python 3.12.14: **596 passed**, zero failures/errors/skips, 92.63 seconds.
- Python 3.13.18: **596 passed**, zero failures/errors/skips, 83.11 seconds; ResourceWarning treated as error.
- Both branch measurements: **2,277/2,288 statements (99.5192%)** and **397/408 branches (97.3039%)**. Minimum module statements **91.6667%**, zero excluded lines. Thresholds/exclusions are unchanged.
- Root contributes 173 core/native cases plus seven historical-preservation integration cases; cookbook contributes 416 cases. Package-local collection on both interpreters: shared134, sst2 31, ag_news23, boolq25, gsm8k37, squad36, decision130.
- Four core modules, four top-level exports, 628 lines including docstrings/comments. The adapter semantics replace factory construction; no old overload/shim, new optimizer facade or persistent execution IR exists.
- Ruff lint/format (130 Python files), configured ty scope, API documentation check (four exports/twenty parameters), lock and whitespace checks pass. Final pre-commit results are retained separately.
- Strict fresh Sphinx HTML on both interpreters: 24 sources, no Sphinx warnings. All14 doctest blocks and all four fresh-process lessons pass on both.
- Rich Before/After construction covers differing parent-derived values, Add/Subtract/Fancy heterogeneous leaf arguments, contract fallbacks/exact specialisations, default/explicit IDs and equivalent class/string references, native optimization and scorer-free replay. Declared slot shift is intentionally stored as operation in the application class.
- Native mock benchmark: eleven exhaustive reference architectures; ten runs/sixty trials; thirty metric calls per run; forty selector calls match forty mocked HTTP responses. Exhaustive params/scores and all sixty seeded policy/seed/params/score rows match the prior rc1 smoke exactly. This is mechanics/initialization evidence, not live model or search-superiority evidence.
- All eight rc2 sdists build offline, with wheels rebuilt from fresh short-path extracted sdists. Python payloads match final active source exactly; internal pins/installed versions are 0.2.0rc2 and removed modules are absent.
- All eight project wheels install separately into an ignored isolated environment. Module/console help/default inspection and fifteen recipe reference constructions pass outside checkout with network/dotenv blocked. Runtime metadata validates the actual native pins and 173 applicable dependency requirements.
- Final independent source/artifact/G14 review found no actionable findings or remaining required work. It reconciled source semantics, test/coverage totals, all eight wheel payloads/hashes, benchmark equivalence, documentation, package collection and hook evidence; see [final-review.md](final-review.md).

## Environment qualification

New project-wheel installation and runtime/import checks use the unchanged pinned third-party installation read-only through an explicit .pth path. This is not fresh third-party dependency bootstrapping. The previously reviewed offline native-wheel cache limitation remains; no new bootstrap attempt, dependency download/shared upgrade or claim that uv pip check passes was made. This distinction does not leave current bounded G01/G14 unmet.

DSPy3.5.0, Optuna5.1.0, NumPy2.5.5 and GEPA0.1.4 remain unchanged. GEPA is not used as this implementation's search engine. Native trial/time caps do not hard-cancel running work; argument/resource stability and behavioral correctness remain application responsibilities.

## Reproducible operations

Commands use existing pinned interpreters and separate outputs so historical evidence/environments stay intact. They perform the same operations as CI's uv wrappers.

```powershell
.venv/Scripts/python.exe -m coverage run --data-file=build/adapters-312.coverage -m pytest -q --junitxml=build/adapters-pytest312.xml
.venv-313/Scripts/python.exe -m coverage run --data-file=build/adapters-313.coverage -m pytest -q -W error::ResourceWarning --junitxml=build/adapters-pytest313.xml
.venv/Scripts/python.exe -m coverage json --data-file=build/adapters-312.coverage -o evidence/adapters/coverage-python312.json
.venv/Scripts/python.exe -m coverage json --data-file=build/adapters-313.coverage -o evidence/adapters/coverage-python313.json
.venv/Scripts/python.exe scripts/check_coverage.py evidence/adapters/coverage-python312.json
.venv/Scripts/python.exe scripts/check_coverage.py evidence/adapters/coverage-python313.json
.venv/Scripts/ruff.exe check .
.venv/Scripts/ruff.exe format --check .
.venv/Scripts/ty.exe check
.venv/Scripts/python.exe -m uv lock --offline --check
.venv/Scripts/python.exe scripts/check_docs.py
.venv/Scripts/python.exe scripts/check_canonical_examples.py
.venv-313/Scripts/python.exe scripts/check_canonical_examples.py
.venv/Scripts/python.exe -m sphinx -W --keep-going -E -b html -d build/adapters-docs312/html-trees docs build/adapters-docs312/html
.venv/Scripts/python.exe -m sphinx -W --keep-going -E -b doctest -d build/adapters-docs312/doctest-trees docs build/adapters-docs312/doctest
.venv-313/Scripts/python.exe -m sphinx -W --keep-going -E -b html -d build/adapters-docs313/html-trees docs build/adapters-docs313/html
.venv-313/Scripts/python.exe -m sphinx -W --keep-going -E -b doctest -d build/adapters-docs313/doctest-trees docs build/adapters-docs313/doctest
.venv/Scripts/python.exe -m benchmarks.run --seeds 0 1 --budget 6 --output build/adapter-guides-benchmark.json
.venv/Scripts/python.exe scripts/check_cookbook_install.py build/adapters-install/Scripts/python.exe build/adapters-installed.json
```

Each cookbook package was collected from its own directory/configuration with both existing interpreters: python -m pytest --collect-only -q -p no:cacheprovider. The same cases run in aggregate coverage.

Serial package builds used python -m uv build --offline --sdist --package PACKAGE --python INTERPRETER --cache-dir .uv-cache --out-dir build/adapters-dist. Trusted generated source archives were extracted using tarfile's data filter into short temporary paths, then uv build EXTRACTED --offline --wheel produced final wheels with the same interpreter/cache. Archive audit retains exact hashes/source-byte comparisons. Isolated installation used uv pip install --offline --no-deps --python build/adapters-install/Scripts/python.exe WHEELS, followed by the explicitly qualified read-only dependency pool.

## Review of misses and remaining limits

No coverage exclusions were added. Native Trial/FixedTrial reject ineligible categorical values before the registry's final defensive guard (registry.py351); invalid replay is directly tested. Other misses are existing optional CLI/loader/strategy defensive cases and entry-point exit paths, visible in full reports. New identity, dispatch, bounds, consumption, class/contract, exception, semantic probability and persistence failure paths have direct tests.

No real credentials/dotenv reads, dataset downloads, live/paid calls, generated untrusted code execution, remote CI, commit/push/tag/publication or fresh model experiment occurred. Historical tracked reports and earlier rc1 evidence were not rewritten. Build caches, distributions and isolated environments remain ignored.

Final Git state: `main` at `126e1dc4e7069167070e3b064ff957b8b17c5847`, empty real index, 79 modified tracked paths, 71 tracked deletions and 12 untracked entries. The preceding rc1 work remains preserved. See [git-state.json](git-state.json).

The subsequent user-requested [obsolete API/runtime audit](post-implementation-audit.md)
found no retained factory/legacy structural execution or compatibility shims.
Three isolated source/installed probes, 130 focused tests per supported
interpreter, exact eight-package artifact inventories/hashes and a separate
consumer review passed. Runtime and test source remained unchanged.
