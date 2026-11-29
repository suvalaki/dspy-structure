# 0.2.0rc3 named lazy dependency validation — 2026-11-29

Fresh offline engineering evidence for the named shared-dependency amendment.
All preceding unstaged rc1/rc2 work is preserved; base HEAD remains
126e1dc4e7069167070e3b064ff957b8b17c5847. Earlier evidence/adapters and
evidence/replacement records retain their original versions/results.

## Supported behavior

Registry.dependency(Type, id=...) declares one named ordinary-class target, with
stable module/qualified-name default IDs and a global component/dependency ID
namespace. Registry.adapter supplies the provider. Build.shared(type_or_id) has
no per-request arguments and memoizes a validated isinstance result by ID for
one build. Distinct names of one class stay distinct; type shorthand requires a
unique dependency, honoring explicit IDs. No declaration is auto-enrolled.

Every build owns fresh value/failure/in-progress state. Providers run only on
demand, may request other shared targets, and cannot consume structural child
slots. Cycle paths fail and poison involved keys; caught provider failures are
retained without retry. Module/provider contexts expire on return/errors.
Providers receive no injected root arguments. All active structural selection
and dispatch still finishes first, with choices nested at their original owners.
No resource IDs, values or configuration are automatically added to native trial
params, semantic labels or metadata.

Application code owns cleanup, including failed builds and the inference period.
There is no auto-close, ancestor scope, contextvar/global cache, resource manager
or runtime router. Fresh caches do not make actual pools/connections serializable.
Returned programs retain explicit injected references, not a package-attached
Build/cache/Registry; trusted application code can still retain contexts against
the authoring rule.

## Actual results

- Python 3.12.14: **640 passed**, zero failures/errors/skips, 85.94 seconds.
- Python 3.13.18: **640 passed**, zero failures/errors/skips, 77.51 seconds,
  ResourceWarning treated as error.
- Both branch measurements: **2,343/2,354 statements (99.5327%)** and
  **419/430 branches (97.4419%)**. Minimum module statements **91.6667%**,
  all 47 implementation files measured, zero excluded lines. Thresholds and
  coverage settings are unchanged. Forty-four new dependency cases exercise
  names/kinds/laziness/identity/independent caches/chains/cycles/failures/context
  expiry/metadata/native replay/serialization and application-owned cleanup.
- Ruff lint/format (132 Python files), configured ty, lock and exact applicable
  upstream style settings pass. Final eight-hook results are recorded separately.
- Both interpreters: five fresh-process lessons; API docs cover four exports and
  23 parameters; strict HTML covers 26 sources; all 17 doctest blocks pass with
  no Sphinx warnings/failures. Raw generated logs stay ignored; retained text
  copies trim trailing whitespace only.
- Cookbook-local collection on each interpreter equals aggregate discovery:
  shared134, sst2 31, ag_news23, boolq25, gsm8k37, squad36, decision130 (416 total).
  Existing portfolios/settings/endpoints/report lifecycle require no resource
  abstraction or unrelated refactor.
- Synthetic mock benchmark: eleven exhaustive architectures, ten runs and sixty
  seeded trial rows. All reference params/scores and seeded policy/params/scores/
  cost rows match rc2. Thirty metric calls per run; forty selector calls equal
  forty mocked HTTP requests. This is mechanics evidence, not live superiority.
- All eight rc3 sdists build offline; wheels rebuilt from trusted extracted
  sdists match all 47 final runtime Python files exactly. Versions/internal pins
  match rc3; removed runtime modules/bytecode are absent. Hashes are retained.
- All eight new project wheels install in an isolated ignored environment.
  Outside-checkout module/console inspection and fifteen recipe reference builds
  pass with network/dotenv blocked. An additional installed probe verifies named
  lazy identity/fresh replay/no extra choices, eight rc3 versions and 169 unique
  applicable dependency requirements, propagating transitive local/http2 extras.
- The installed removed-API probe still rejects seven obsolete call shapes,
  finds fifteen old modules nonimportable and twenty-three old exports absent.
  No old factory registration/child-Signature/graph/overlay shim was restored.
- Final independent source/artifact/evidence review found no actionable findings
  or remaining required work. It reconciled source semantics, all tests/coverage,
  archive/source/installed bytes, metadata/extras, docs, hooks and benchmark rows;
  see [final-review.md](final-review.md).

## Reproducible checks

```powershell
.venv/Scripts/python.exe -m coverage run --data-file=build/dependencies-312.coverage -m pytest -q --junitxml=build/dependencies-pytest312.xml
.venv-313/Scripts/python.exe -m coverage run --data-file=build/dependencies-313.coverage -m pytest -q -W error::ResourceWarning --junitxml=build/dependencies-pytest313.xml
.venv/Scripts/python.exe -m coverage json --data-file=build/dependencies-312.coverage -o evidence/dependencies/coverage-python312.json
.venv/Scripts/python.exe -m coverage json --data-file=build/dependencies-313.coverage -o evidence/dependencies/coverage-python313.json
.venv/Scripts/python.exe scripts/check_coverage.py evidence/dependencies/coverage-python312.json
.venv/Scripts/python.exe scripts/check_coverage.py evidence/dependencies/coverage-python313.json
.venv/Scripts/ruff.exe check .
.venv/Scripts/ruff.exe format --check .
.venv/Scripts/ty.exe check
.venv/Scripts/python.exe -m uv lock --offline --check
.venv/Scripts/python.exe -B scripts/check_docs.py
.venv/Scripts/python.exe -B scripts/check_canonical_examples.py
.venv-313/Scripts/python.exe -B scripts/check_docs.py
.venv-313/Scripts/python.exe -B scripts/check_canonical_examples.py
.venv/Scripts/python.exe -B -m sphinx -W --keep-going -b html docs docs/_build/dependency-html
.venv/Scripts/python.exe -B -m sphinx -W --keep-going -b doctest docs docs/_build/dependency-doctest
.venv-313/Scripts/python.exe -B -m sphinx -W --keep-going -b html docs docs/_build/dependency-html-313
.venv-313/Scripts/python.exe -B -m sphinx -W --keep-going -b doctest docs docs/_build/dependency-doctest-313
.venv/Scripts/python.exe -m benchmarks.run --seeds 0 1 --budget 6 --output build/dependencies-benchmark.json
.venv/Scripts/python.exe scripts/check_cookbook_install.py build/dependencies-install/Scripts/python.exe build/dependencies-installed.json
```

Each cookbook package was collected from its own directory/configuration with
both pinned interpreters using pytest --collect-only -q -p no:cacheprovider.
CI's uv wrappers run the same source checks; no remote CI is claimed here.

Serial package builds used python -m uv build --offline --sdist --package PACKAGE
--python INTERPRETER --cache-dir .uv-cache --out-dir build/dependencies-dist.
Trusted generated archives were extracted with tarfile's data filter to short
temporary paths, then uv build EXTRACTED --offline --wheel rebuilt each wheel.
An ignored isolated venv installed these eight wheels via uv pip install
--offline --no-deps. Explicit read-only pinned dependency reuse is qualified below.

## Environment qualification and honest limits

Installed-new-project checks reuse unchanged third-party dependencies read-only
through an explicit .pth file. This is not fresh third-party bootstrap or a claim
that uv pip check passed. The earlier offline native-wheel cache limitation is
unchanged; the reviewed bounded G01/G14 gate does not require a new dependency
download. DSPy3.5.0, Optuna5.1.0, NumPy2.5.5 and GEPA0.1.4 remain unchanged.
169 counts unique active owner/requirement edges, including requested extras;
earlier reports used their own measurement and were not rewritten.

No exclusions were added. The sole uncovered core branch is the existing
ineligible native-trial guard; native Trial/FixedTrial reject those values first.
Remaining misses are visible optional cookbook defensive/entry-point cases.
Dependency functional failure paths have direct tests, without forced internal
states or implementation-mirroring assertions to improve percentages.

Provider code is trusted synchronous application code. Independent builds have
isolated caches; adapters/closures still own their external thread/resource
behavior. Native trial/time caps do not hard-cancel running providers or inference.
Replay recreates initialization/resources, not evaluated winning state. Application
serialization and resource lifetime limitations remain explicit.

No credentials/real dotenv reads, live/paid calls, dataset downloads, dependency
upgrades, untrusted generated source execution, remote CI, commit/push/tag or
publication occurred. Historical tracked evidence and prior rc1/rc2 outcomes
remain unchanged. Temporary logs/builds/caches/environments remain ignored.

Final Git: main at 126e1dc4e7069167070e3b064ff957b8b17c5847, empty real index,
79 modified tracked paths, 71 tracked deletions and 17 untracked entries. See
[git-state.json](git-state.json). No source fix or further validation remains.
