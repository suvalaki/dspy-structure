# Cookbook test ownership — 2026-11-29

Baseline: `ce305d01c2bd3082376b5d97ef7f680a656d411d`. This follow-up changes test
ownership and ordinary pytest/uv/CI configuration. It changes no core or cookbook
library runtime source, experiment protocol, coverage exclusion or threshold.
Historical sources and report hashes remain protected by the integration suite.
No live/paid model calls, dataset downloads or real dotenv reads were performed.

## Ownership and collection

| Suite | Passed cases |
|---|---:|
| Core, `tests/test_*.py` | 767 |
| Repository preservation, `tests/integration/` | 7 |
| `cookbook/shared/tests/` | 133 |
| `cookbook/sst2/tests/` | 29 |
| `cookbook/ag_news/tests/` | 22 |
| `cookbook/boolq/tests/` | 23 |
| `cookbook/gsm8k/tests/` | 36 |
| `cookbook/squad/tests/` | 35 |
| `cookbook/decision/tests/` | 140 |
| Aggregate | **1,192** |

The 418 package-local JUnit cases exactly match the aggregate cookbook cases.
Both supported Python interpreters collect and pass the same aggregate cases,
with no skips or duplicate node IDs. See [collection.json](collection.json),
[complete collection](collection.log), and the local/aggregate JUnit files.

All prior test-function case counts are preserved except these explicit splits:
one combined classification optional-import case becomes three independent
package checks (+2); one combined BoolQ/SQuAD missing-answer case becomes two
checks (+1). Two new shared-loader cases cover explicit synthetic contracts
with distinct versus shared source splits (+2). Thus 1,187 + 5 = 1,192.

The former classification/reasoning suites now belong to their respective three
and two recipe projects. Recipe data/metric/row/partition cases belong with each
recipe. Generic loader failures and synthetic-contract checks, native evaluation,
driver, settings, summary and lazy catalog tests belong to shared support.
Decision context/provider/runtime cases belong to decision; SQuAD-specific
secondary-evaluation cases belong to SQuAD. Independent build/CLI/module guards
belong to each recipe. Seven checks requiring archived repository evidence or
several recipe contracts together remain explicit repository integration tests.

Every project declares `testpaths = ["tests"]`, its local `src` Python path, and
a pinned pytest `test` dependency group. The workspace lock adds only those test
group declarations, with no new package versions or runtime requirements. Root
testpaths list the core and all seven cookbook suites explicitly. Small local
conftests isolate native DSPy settings/caches. Shared deterministic portfolio and
provider helpers are test-only and no component suite imports core test modules
or another recipe's tests. Production packages never import test helpers.

## Actual commands and results

Pinned tools: uv 0.13.10, pytest 9.2.0, coverage.py 7.17.5, Ruff 0.15.0 and ty
0.0.89. Interpreters: Python 3.12.14 and 3.13.18. Validation processes set
`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, and `LITELLM_MODE=PRODUCTION`.
Model-facing tests use DummyLM, deterministic task modules, or intercepted native
provider boundaries with inert fixture credentials.

For every `NAME` in `shared sst2 ag_news boolq gsm8k squad decision`, executed:

```sh
uv run --locked --offline --directory cookbook/NAME --group test python -m pytest -W error::dspy_structure.errors.LegacyAPIWarning -q --junitxml=../../evidence/cookbook-test-ownership/NAME.xml
```

All seven pass; the per-project `.log` and `.xml` files retain actual results.
SST-2 was repeated after creating its ignored pytest cache directory to resolve
an initial Windows cache-directory creation warning; its retained result is
29 passed without warnings.

Aggregate Python 3.12 used the locked dev environment; Python 3.13 used the
existing pinned `.venv-313/Scripts/python.exe` environment. `COVERAGE_FILE` pointed
to a separate ignored `python312/.coverage` or `python313/.coverage` database:

```sh
uv run --locked --offline --extra dev python -m coverage run -m pytest -W error::dspy_structure.errors.LegacyAPIWarning -q --junitxml=evidence/cookbook-test-ownership/pytest-312.xml
uv run --locked --extra dev python -m coverage json -o evidence/cookbook-test-ownership/coverage-312.json
uv run --locked --extra dev python -m coverage report -m
uv run --locked --extra dev python scripts/check_coverage.py evidence/cookbook-test-ownership/coverage-312.json
```

Equivalent commands produced the `313` reports. Both runs pass **1,192 cases**;
the only aggregate warning is Optuna's existing experimental grouped-TPE warning.
Both coverage gates pass **98.914482% statements / 96.601073% branches**, with a
**91.780822%** lowest module statement result. Python 3.12 statement/branch totals
exactly match the baseline checkpoint. Missing-line reports and independent
overall/per-module gate JSON are retained for both interpreters. Thresholds remain
90% overall statements, 85% overall branches and 85% statements per module.

Additional executed checks pass:

- `uv lock --check --offline`; the lock was refreshed with `uv lock --offline`.
- `ruff check .`, `ruff format --check .` (184 Python files), and `ty check`.
- All eight configured pre-commit hooks with `--all-files`, plus explicit
  `--files` coverage of new cookbook/integration Python files. This shell's
  inherited Git-config count caused an initial hook subprocess error; setting
  `GIT_CONFIG_COUNT=0` for the validation process resolved it. No Git configuration
  or staging was changed.
- `scripts/check_docs.py`: 24 public exports and 102 parameters.
- Strict Sphinx HTML and doctest builds: **362 doctests**, zero failures.
- `scripts/check_canonical_examples.py`: six canonical offline CLI examples.
- The unchanged synthetic CI benchmark command, `python -m benchmarks.run --seeds
  0 1 --budget 6`: 14 mechanical runs over an 11-architecture reference. Its
  semantic probabilities are mocked; it is not a model-quality measurement.
- `git diff --check`; no production library source diffs.

CI keeps the aggregate coverage invocation and separately collects each package
from its own working directory using ordinary pytest and its test group. Local
commands and ownership are documented in `docs/development.rst` and linked from
the README validation section. No custom runner/discovery framework is added.

No unresolved blockers. This task did not stage, commit or push. The already
staged current-wrapper deletions and other agent's canonical-link edits remain
separate concurrent work for the Git-owning agent to integrate.
