# Independent cookbook refactor — 2026-11-29

The five task libraries own their pinned datasets, Pydantic source-row contracts,
conversion/metrics, portfolios, settings and native `CliApp` entry points. The
decision library explicitly composes BoolQ with independently configured task and
selector endpoints. Shared support owns generic partitioning, native evaluation,
typed settings/LM construction, atomic artifacts and the small experiment driver.
The core optimizer source is unchanged.

`ExperimentDriver.run()` visibly calls configure, select, finalize, assess and
verify_replay. Strategies supply native samplers. A small public Optuna Study
subclass adds ordinary optimize callbacks to the compiler-owned invocation;
Optuna still owns scheduling, trial commitment and sampling. Lifecycle callbacks
receive detached observations and do not control search. Schema-1 TypedDicts
describe progress, complete and failed reports. Diagnostic logging is separate
from optional ecosystem tracking; MLflow compatibility with this custom optimizer
was not tested and no tracking dependency/server was added.

## Final checks

| Check | Actual result | Evidence |
|---|---|---|
| Python 3.12.14 offline suite | 1,187 passed; LegacyAPIWarning errors | [log](pytest-312.log), [JUnit](pytest-312.xml) |
| Python 3.13.18 offline suite | 1,187 passed; LegacyAPIWarning and ResourceWarning errors | [log](pytest-313.log), [JUnit](pytest-313.xml) |
| Separate coverage floors, both interpreters | 3,736/3,777 statements = 98.9145%; 1,080/1,118 branches = 96.6011%; minimum module 91.7808% | [3.12 gates](coverage-gates-312.json), [3.13 gates](coverage-gates-313.json), [raw 3.12 JSON](coverage-312.json), [raw 3.13 JSON](coverage-313.json) |
| Scope of coverage | Core plus all seven cookbook packages; 62 nonempty modules; zero exclusions | [3.12 text](coverage-312.txt), [3.13 text](coverage-313.txt) |
| DSPy-aligned Ruff lint/format | Passed, 170 formatted files | [lint](ruff-check.txt), [format](ruff-format.txt), [upstream/API audit](api-style-audit.json) |
| Scoped typing | Passed, including shared and decision settings/driver/report boundaries | [output](typing.txt) |
| Applicable pre-commit hooks | All eight passed; real staging index unchanged | [output](pre-commit.txt) |
| Strict Sphinx HTML | Passed on both interpreters | [3.12](docs-html-312.txt), [3.13](docs-html-313.txt) |
| Sphinx executable docs | 293 tests, zero failures per interpreter | [3.12](docs-doctest-312.txt), [3.13](docs-doctest-313.txt) |
| Public API / canonical examples | 24 exports, 102 parameters; six CLI examples passed without legacy APIs | [API](api-docs.txt), [examples](canonical-examples.txt) |
| Serial independent builds | All eight sdists and their rebuilt wheels passed | [build log](build-final.log), [archive/source hashes](archive-audit.json) |
| Fresh noneditable install | All installed dependencies compatible | [install](install.log), [dependency check](dependency-check.txt) |
| Installed execution outside checkout | Six module/console help and default inspections; five list CLIs and 15 reference graphs; network/dotenv blocked | [result](installed-smoke.json), [checker](../../scripts/check_cookbook_install.py) |
| Historical preservation | 35 pre-refactor source blobs and 66 historical evidence files verified | [manifest](preservation.json), [source snapshot](historical-source/) |
| Existing offline benchmark mechanics | 14 runs, 11 exhaustive architectures, seeds 0/1, budget 6 | [JSON](benchmark.json), [output](benchmark.txt) |

Each suite emits the existing native Optuna experimental `group` warning in the
mock benchmark test. It is not a legacy API or ResourceWarning failure.

Checkpoint readiness added canonical Git-blob hashes to the preservation
manifest alongside its unchanged original checkout hashes. Thirty-six existing
text artifacts retained CRLF in the Windows checkout while Git stores LF; only
those two captured byte fingerprints are accepted. Historical files and the
35 protected source snapshots were not changed. This keeps preservation checks
valid after a normal Linux checkout without accepting other content changes.

## Acceptance mapping

| Gates | Result and evidence |
|---|---|
| F01 | Pass: independent/sibling-free imports, repeated isolated builds, all reference materializations, identical historical partitions/provenance, recipe-owned row contracts/metrics/settings. |
| F02 | Pass: actual pinned Pydantic Settings CliApp/source APIs, nested CLI/default precedence, explicit environment/dotenv loading, secret exclusion and failure paths. |
| F03 | Pass offline: native LM15 Chat Completions provider-boundary tests verify endpoint/model/auth/generation and task/decision isolation. Ollama digest verification and OpenRouter catalog are explicit optional operations. |
| F04 | Pass: offline imports/help/inspection/list, scoped cache/context restoration, disk-cache close, exclusive artifact locks, refusal to overwrite by default, explicit overwrite and fresh studies. |
| F05 | Pass: both suites, expanded G14 coverage, documentation, types/hooks, sixteen archive audits, clean installed execution. |
| F06 | Pass: preservation manifest and exact historical provenance regressions; historical portfolios, sizes, objective/reference order and held-out policy unchanged. |
| F07 | Pass: explicit driver/strategy/callback/report interfaces; tests cover lifecycle ordering, native committed trials, callback isolation, failure checkpoints, budget, frozen portfolios, held-out isolation and replay. |
| G01 | Pass: pinned dependencies, fresh install/imports and installed execution. |
| G02–G04 | Pass: complete registry/resolver/isolation regressions, plus independent cookbook registries. |
| G05 | Pass: native Random/TPE/Decision study integration; no new search loop. |
| G06–G07 | Pass offline: real native adapters/Choice through mocked provider boundaries, context/history and independent task/selector LMs. |
| G08–G09 | Pass: native evaluation/custom scoring and exact metric-budget regressions retained. |
| G10 | Pass: native persistence/reconstruction regressions and scorer-free reference/winner replay. |
| G11 | Pass: strict/executable documentation, six canonical CLI examples and cookbook setup/parameter/driver guide. |
| G12 | Pass: existing deterministic exhaustive/native sampler benchmark smoke; no quality-superiority claim. |
| G13 | Pass: reviewed application boundaries; no core optimizer changes, execution IR, portfolio scanner, routing or prompt/weight optimization. |
| G14 | Pass: unchanged 90% statement / 85% branch / 85% per-module floors, expanded measured scope, zero coverage exclusions, pinned upstream style and matching local/CI quality commands. |

## Commands and intermediate results

The repository README and `.github/workflows/quality.yml` share Ruff, typing,
pre-commit, coverage/threshold, documentation and canonical-example checks. This
record uses CI's six-trial benchmark smoke budget. Coverage starts before pytest
imports the warning category.
This run retained separate reports rather than overwriting older evidence:

```powershell
.venv/Scripts/python.exe -m coverage run --data-file=evidence/cookbook-refactor/python312/.coverage -m pytest -W error::dspy_structure.errors.LegacyAPIWarning -q --junitxml=evidence/cookbook-refactor/pytest-312.xml
.venv/Scripts/python.exe -m coverage json --data-file=evidence/cookbook-refactor/python312/.coverage -o evidence/cookbook-refactor/coverage-312.json
.venv/Scripts/python.exe scripts/check_coverage.py evidence/cookbook-refactor/coverage-312.json
.venv-313/Scripts/python.exe -m coverage run --data-file=evidence/cookbook-refactor/python313/.coverage -m pytest -W error::dspy_structure.errors.LegacyAPIWarning -W error::ResourceWarning -q --junitxml=evidence/cookbook-refactor/pytest-313.xml
.venv-313/Scripts/python.exe -m coverage json --data-file=evidence/cookbook-refactor/python313/.coverage -o evidence/cookbook-refactor/coverage-313.json
.venv-313/Scripts/python.exe scripts/check_coverage.py evidence/cookbook-refactor/coverage-313.json
.venv/Scripts/uv.exe build --offline --package PACKAGE --out-dir dist/cookbook-refactor
.venv/Scripts/uv.exe venv --offline --python .venv/Scripts/python.exe .venv-clean/cookbook-refactor
$taskWheels = @(Get-ChildItem dist/cookbook-refactor -Filter *.whl | ForEach-Object { $_.FullName })
.venv/Scripts/uv.exe pip install --offline --python .venv-clean/cookbook-refactor/Scripts/python.exe @taskWheels
.venv/Scripts/python.exe scripts/check_cookbook_install.py .venv-clean/cookbook-refactor/Scripts/python.exe evidence/cookbook-refactor/installed-smoke.json
```

The build command was run serially for core, shared and each of the six recipes.
Installed checks use a fresh venv, local wheels and temporary external CWD, with
guards against network/dotenv reads and environment mutation. Archives are local
under ignored `dist/cookbook-refactor`; no commit, push or deployment was made.

An intermediate full run, collected during integration, retained a superseded
settings assertion: [log](pytest-312-initial.log), [JUnit](pytest-312-initial.xml).
Its expanded coverage also exposed uncovered CLI guards and summary entry points;
real in-process module execution tests now cover those paths. Neither thresholds
nor exclusions changed. The two final full suites above are clean.

The first pre-commit attempt inherited a Windows Git command-line configuration
that hook subprocesses could not parse; its [transcript](pre-commit-initial.txt)
is retained. The successful run scoped `GIT_CONFIG_COUNT=0`, `UV_OFFLINE=1`, PATH
and PRE_COMMIT_HOME, restored them afterward, and used a temporary index inside
`.git` with logs written outside the working tree during hooks. This avoided both
the inherited Git issue and temporary-index/log churn; the real index hash was
unchanged. It did not alter hook definitions or skip checks.

## Limits

No new dataset downloads, provider administration, live model inference, paid
requests or MLflow service were run for this refactor. The generic native LM15
route is tested offline; it is not fresh evidence of remote quality or exact
output equivalence with the historical LiteLLM/Ollama route. The historical BoolQ
comparison remains one seed, 8 selection / 16 held-out rows and 8 trials including
three enqueued references; its first enqueued winner does not demonstrate search
efficiency superiority. Existing artifacts remain unchanged.
