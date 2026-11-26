# Implementation evidence and acceptance report

## Latest user amendment: TypedModule and multilevel alternatives

Implemented public `TypedModule[Signature]` as a thin native DSPy module generic.
Standard `get_original_bases`, `get_origin` and `get_args` inspection resolves
concrete nominal contracts from class definitions, inherited generic bindings,
type-variable rebinding and compatible diamonds. No metaclass, attribute hook,
signature synthesis, forward probing or instance `__orig_class__` recovery is
used. Native execution, callbacks, copying and serialization remain inherited.
Unbound/invalid/conflicting generic contracts fail explicitly; other declaration
channels must agree. A selected typed factory's declaration must match its
registered contract, including through the manual lower-level API.

The existing discovery prepass and resolver now consume generic contracts.
Every active nested level in supported attributes/lists/dictionaries/tuples can
select its registered alternatives; selected roots are fulfilled once while
their children remain discoverable. Unregistered contracts stay fixed. Review
found and fixed eligible typed/native modules hidden inside unsupported custom
holders escaping selection: these now raise TypeError before scoring. No global
implementation scanning, new engine or deferred feature was introduced. Study
identity schema 3 remains appropriate because it already records the established
nominal contracts, independent of their declaration syntax.

Added 26 generic/native compatibility cases and 30 multilevel integration cases.
They validate three active choice levels, both extraction implementations and
tokenization branches, inactive factories, aliases/independence, native Random
and TPE, real DSPy decision adapters with offline provider mocking, exact replay,
prototype isolation, contract conflicts and no-work unbound-generic preflight.
Native whole-program and state-only save/load pass. Fresh-process deployment
loads the saved three-level graph while blocking Optuna, optimizer, sampler and
test-module imports. Typed subclasses retain the normal deployment dependency
on the `TypedModule` base package. Registry/choice/typed imports remain Optuna-free.

Added `examples/typed_nested.py`: `Pipeline` contains interchangeable
`Impl1`/`Impl2` for `ExtractionSignature`; their native/typed descendants introduce
additional conditional choices. Actual offline run with budget 4 and seed 7
replayed both branches, ran four trials/12 metric calls and scored 100 with the
explicitly enqueued reference architecture. This is a mechanics demonstration,
not a search-performance claim. README, quickstart, guides, API and parameter
references use/document the generic interface while retaining prior declarations
and manual ModuleChoice. API drift checks now inspect inherited constructors
when native class signatures are variadic.

Validation on Python **3.12.14 and 3.13.18**: **421 pytest tests pass** on each;
the 3.13 run treats ResourceWarning as an error. **1197/1217 statements = 98.3566%**
and **513/528 branches = 97.1591%** on both interpreters; every substantive module
passes its floor and `typed_module.py` has 100% statements/branches. Thresholds
and exclusions are unchanged. Strict fresh Sphinx HTML builds and **198 executable
documentation checks** pass; doctests pass on both interpreters. Drift checks
cover **16 public exports and 82 parameters**. Ruff lint/format and scoped ty,
now including the generic helper, and all applicable pre-commit hooks pass.
Refreshed reports remain in `evidence/`,
including `typed-nested-example.json` and standard pydoc output. No paid/live
provider request or remote CI execution is claimed. The existing Optuna group
experimental warning remains visible. G01–G14 remain satisfied.

Delivered v0.1.0 on 2026-11-26. **G01–G14 pass** on the local Windows environments described below. No required implementation remains stubbed. Live requests, live research results and remote GitHub Actions execution are not claimed. The initial baseline is retained in Git commit `03de528`; the typed-discovery and Python-documentation update below records the current local implementation and refreshed evidence.

## User amendment: typed discovery and robust Python documentation

### Subsequent restricted static-inference update

The user explicitly requested restricted static inference and an error when an
automatic program cannot be determined. Added `static_inference.py` and public
`StaticInferenceError(path, reason)`. Automatic compile/replay now requires a
nominal contract for every native-discoverable module. Native signatures,
class-level occurrence declarations and `Annotated[dspy.Prediction, Signature]`
forward return annotations take precedence. Undeclared composites must have
inspectable source proving an unchanged direct delegated return or one assigned
delegated result returned unchanged. Named keyword inputs must match the exact
delegate fields; a sole unchanged kwargs mapping is also supported. No model,
forward method, property or dynamic delegate lookup is executed for inference.

Branches, loops, output rewrites, changed inputs, defaults, positional delegation,
decorators, async/dynamic methods, unavailable source and conflicting input
annotations fail explicitly with module location, reason and declaration/manual
mode recovery. Inference cycles also fail. Signature properties are inspected
statically rather than invoked. Inherited return annotations resolve in the
declaring class namespace. There is no runtime probing, source execution,
replacement evaluator or new execution representation.

An inferred source wrapper may itself become a registered choice, including at
`root`; conditional nested identities follow that root. Selected candidate roots
use the contract asserted by registration and are not re-inferred/reselected;
their children are analyzed normally before scoring. Initial student ambiguity
fails before study creation, factory invocation, selector calls or metric work.
Ambiguity in a selected factory's child fails that native trial before scoring,
with zero metric calls; inactive factories remain uninstantiated.

Manual `auto_discover=False` retains explicit-only behavior. The legacy optimizer
test suite explicitly selects that mode, while new dedicated tests cover strict
automatic behavior. The paired example now declares a distinct, unregistered
outer PairContract so its shared child choices retain their intended structure.
Study identity schema 3 records all established contracts, including fixed
unregistered ones; incompatible older schemas fail rather than migrate silently.

Validation: **365 pytest tests pass on Python 3.12.14 and 3.13.18**; strict Sphinx
HTML builds and **177 executable documentation checks** pass. API drift checks
cover 15 public exports and 78 parameters. Statement coverage is **1136/1156 =
98.2699%**, branch coverage **483/496 = 97.3790%**; every module remains above the
required floor, with no threshold/exclusion changes. New direct tests cover
accepted syntax, error cases, source availability, annotations, properties,
aliases/cycles, root choices/replay, native samplers, precompiled prototypes and
no-forward/no-provider/no-scorer preflight. Ruff lint/format, scoped ty (including
the static matcher) and pre-commit pass. Existing Optuna's experimental group
warning remains visible. Reports under evidence/ are refreshed for this update;
the earlier typed-discovery report below describes its historical baseline.

Final review also rejects custom module attribute lookup/state descriptors before
native traversal or copying in automatic compile and replay. Regressions assert
those application hooks are never invoked, rather than merely checking the final
exception. Supported source-backed wrappers and pinned native DSPy lookup continue
to pass. The original student's forward is not probed to infer its contract.

Remaining uncovered lines are defensive source/AST validation, annotation carrier
function bodies and previously documented protocol/TYPE_CHECKING/guard paths;
critical rejection paths have direct tests. No live provider call was made. The
validation results were recorded before committing and publishing this update.

The user clarified after initial delivery that ordinary DSPy programs must be the primary input and ModuleChoice is a lower-level API. The user explicitly selected native signatures plus explicitly typed composite contracts. This supersedes the placeholder-only baseline; explicit acquisition of a fixed registry remains unchanged.

Implemented `discovery.py`, default `StructuralOptimizer(auto_discover=True)`, and integration with the existing resolver/reconstruction lifecycle. Native `Predict.signature` and composite `signature` attributes use exact class identity. Class-level `Annotated[dspy.Module, Signature]` declarations express external composite contracts. A prepass merges alias contracts before replacement; contradictory contracts fail. Unrelated unresolved typing-only annotations do not block discovery. Selected candidate roots are already fulfilled while their ordinary typed children can introduce conditional choices. Native ChainOfThought discards the original nominal contract when extending its internal signature, so a containing attribute annotation is required to replace the whole composite under that original contract. No guessing from schemas or internal predictors is introduced.

`auto_discover=False` preserves fully manual placeholder control. Unregistered contracts remain fixed; the original source module is not implicitly added to the registered portfolio. Discovery mode and discovered source contracts are recorded in study identity schema 2. Old schema-1 studies reject resumption explicitly; unchanged architecture can be rebuilt in a new study or replayed from trusted params before binding a study. No automatic migration or external factory fingerprinting is claimed.

Added `examples/automatic.py`, which contains ordinary native predictors throughout the student and selected hierarchy. Actual run selected staged → plus_one, scored 100, and returned 21 for input 10 without provider requests. New regressions cover automatic native/typed/root/container/conditional choices, later alias annotations, selected-root termination, recursive bounds, preserved prototype state, exact nominal matching, schema compatibility, manual opt-out and real semantic provider-boundary integration. Review found and fixed typed choices being skipped inside plain tuples and unsupported tuple subclasses escaping explicit failure.

Added Sphinx 9.1.1, MyST 5.2.0 and Furo 2025.12.19 in a separate pinned `docs` extra. The generated site has searchable guides, API indexes and source links; all 14 public exports and 76 public parameters are checked against runtime signatures/docstrings. Guides cover ordinary and explicit composition, hierarchical choices, sharing, restrictions, Random/TPE configuration, semantic mock/live setup, history/context ablations, custom middleware, scoring, all budgets, replay, native save/load, SQLite resume and troubleshooting. Public docstrings now include Google-style arguments, returns, errors and relevant defaults/attributes. Standard `pydoc`/`help` can discover lazy exports through `__dir__` without changing normal lazy-import behavior.

Validation for this update:

- **282 pytest tests pass on both Python 3.12.14 and 3.13.18**, including resource-warning-as-error execution on 3.13. No core skips/xfails. The existing native Optuna group experimental warning remains visible.
- **943/958 statements = 98.4342%; 376/384 branches = 97.9167%**. Each module exceeds the 85% statement floor; new discovery.py has 93.9759% statements. Separate coverage checks pass on both interpreters with no exclusions/threshold changes. Refreshed machine-readable reports remain in evidence/.
- Strict fresh HTML documentation build passes without Sphinx warnings. **163 executable documentation checks pass on both interpreters**, including setup/cleanup; provider requests are mocked or excluded from executable live snippets. Search index, API index and source links were checked in 27 generated HTML pages.
- API/parameter drift checker, Ruff lint/format, scoped ty (now including discovery), standard pydoc export rendering and pre-commit pass. CI installs the docs extra, runs API coverage plus strict HTML/doctest builds, and uploads generated docs alongside quality evidence. No public docs hosting is configured.

Reproduction from the repository root:

```sh
uv sync --locked --extra dev --extra docs
uv run --locked --extra docs sphinx-build -W --keep-going -E -b html docs docs/_build/html
uv run --locked --extra docs sphinx-build -W --keep-going -E -b doctest docs docs/_build/doctest
uv run --locked --extra dev --extra docs python scripts/check_docs.py
uv run --locked --extra dev --extra docs pytest -q --cov=dspy_structure --cov-branch --cov-report=term-missing --cov-report=json:evidence/coverage.json
uv run --locked --extra dev --extra docs python scripts/check_coverage.py evidence/coverage.json
uv run python -m examples.automatic
uv run python -m pydoc dspy_structure.StructuralOptimizer
```

Open `docs/_build/html/index.html` locally. Documentation evidence is retained in `evidence/docs-html.txt`, `docs-doctest.txt`, `docs-doctest-python313.txt` and `docs-api.txt`. The original baseline milestone narrative below is historical; current numerical evidence is in this update and the refreshed reports.

Documentation readability follow-up: reformatted quickstart, all six guides and README examples with separated definitions/steps, vertical configuration arguments and expanded dictionaries. Added spacing between shell commands. Formatting preserved parsed Python syntax trees and every doctest's expected output/options. Strict HTML and all 163 executable documentation checks pass; the public API/parameter regression and Ruff checks also pass. Rebuilt local HTML and refreshed documentation evidence. No runtime code changed in this follow-up.

## Baseline and upstream audit

Extracted the six supplied design files into the existing empty `dspy-structure` Git repository. Read all five governing documents in full before implementation. No existing implementation or unrelated user changes were present. Used the parallel ownership requested in AGENTS/PLAN; integration and independent review were completed locally. This report records implementation validation before the initial GitHub publication.

Tested dependency pins: DSPy **3.5.0**, Optuna **5.1.0**, NumPy **2.5.5**, uv **0.13.10**. Full locked dependencies are in [uv.lock](uv.lock). Both Python **3.12.14** and **3.13.18** run the complete offline suite; supported Python range is 3.12–3.13. See [versions](evidence/versions.txt) and [secondary versions](evidence/versions-python313.txt).

Audited DSPy release tag `3.5.0`, commit `4e9db7a83e71e4c36315a2402ae7ffd0c6493404` (annotated tag object `c1c498fae08a331fd2057c1d68869d7ca2f94056`). Retained CONTRIBUTING, pyproject, pre-commit and relevant CI files in [evidence/upstream](evidence/upstream). The release process assigns wheel versions; tagged pyproject reads 3.4.1, while the installed wheel reports 3.5.0 and exposes native rich Choice. Source: [immutable release revision](https://github.com/stanfordnlp/dspy/tree/4e9db7a83e71e4c36315a2402ae7ffd0c6493404).

Copied exact Ruff selection, ignores, formatting, Python 3.10 Ruff target and applicable per-file conventions. Adapted paths and first-party identity; omitted irrelevant vendor/release settings. Added the required format hook. Pinned upstream Ruff 0.15.0, hooks v5.0.0 and ty 0.0.89; package-level pre-commit is 4.7.0. Coverage inherits **none** of upstream's broad exclusions. Scoped typing covers registry, budget and scoring, with upstream's three strict rules; dynamic DSPy signatures are outside that claim. CI uses these same commands/tools on Python 3.12 and 3.13 and uploads evidence.

## Milestone execution

| Milestone | Result | Executed evidence |
|---|---|---|
| M0 upstream validation | Passed | Retained `test_upstream_*` tests: native copy/traversal/serialization, Evaluate/errors/threads, Jev and generative HTTP adapters, Optuna hook order/storage/FixedTrial. Composition 4, evaluation 5 and decision 3 spikes passed before their workstream implementation; Optuna integration spike 5 passed before compile integration validation. |
| M1 composition | Passed | Initial 46 registry/resolver/native tests, later expanded to 71 composition/persistence checks after independent review; nominal identity, copy isolation, lazy factories, root/nested/container resolution, sharing, bounded recursion and exact replay. |
| M2 evaluation/compile | Passed | Initial 50 budget/scoring tests; 61 optimizer/upstream Optuna tests after integration. Real Random/TPE, enqueued optimum, native errors, SQLite resume, variable reservations, stopping, no-choice path and winner state. |
| M3 semantic/context | Passed | 38 targeted tests: both real native adapter routes with provider-HTTP mocks, 300 weighted draws, malformed evidence, history/context, middleware immutability, isolation and session teardown. |
| M4 persistence | Passed | Native full-program save/load in fresh process with Optuna/extension imports forbidden, selector-free inference, JSON state load after replay, real BootstrapFewShot on eligible uncompiled result, precompiled demos/flags. |
| M5 examples/benchmark | Passed | 7 example/harness tests; actual CLI output in `evidence/example.json`; measured 14-run benchmark in JSON/CSV with exhaustive reference and context ablations. |
| M6 review/quality | Passed | Full 234-test suites on both interpreters, separate coverage gates, Ruff lint/format, scoped ty, pre-commit and clean installation. Findings below have direct regressions. |

## Acceptance matrix

| Gate | Result | Evidence |
|---|---|---|
| G01 install/imports | PASS | `uv sync --locked --extra dev` into fresh `.venv-clean`; [install/import transcript](evidence/clean-install.txt), [3.13 install](evidence/python313-sync.txt), `test_public_api.py` subprocess proves registry/choice imports do not load Optuna. |
| G02 registration | PASS | `test_registry.py`: exact nominal classes, duplicate IDs, frozen metadata/order, fresh instances, optimized prototypes, factory/result validation and unsafe-copy errors. |
| G03 native resolution | PASS | `test_resolver.py`: root/direct/list/dict/tuple/conditional/recursive choices, escaped branch IDs, inactive factories, bounds and hidden-location errors. |
| G04 sharing/isolation | PASS | Independent occurrences, explicit shared key/separate instances, object alias/same instance, ordinary aliases, unchanged student/prototypes and mutable-state failures. |
| G05 native Optuna | PASS | `test_optimizer.py`, `test_upstream_optuna.py`: actual Random/TPE and SQLite study lifecycle, explicit optimum, conditional params, native winner and custom/default scoring. |
| G06 native decision sampling | PASS | `test_upstream_decision.py`, `test_sampler.py`, integrated optimizer cases: real Choice/Predict/LM/adapter/provider to mocked HTTP bytes for Jev and generative routes; probabilities, malformed evidence and task isolation. |
| G07 middleware | PASS | `test_middleware.py`: bounded native complete-trial history plus best, descriptions/source opt-in, unavailable source, custom enrichment, history disabled and immutable core. |
| G08 scoring | PASS | `test_scoring.py`, integrated custom scorer cases: exact native Evaluate percentage parity, optional trace forwarding, finite scalar/JSON observations, common reservation contract. |
| G09 budgets | PASS | `test_budget.py`, `test_optimizer.py`: all modes, atomic concurrency, exceptions, reserve/release, swallowed breaches, unfunded semantic request bypass, no-valid-trial errors and bounded zero-call attempts. |
| G10 reconstruction/deployment | PASS | `test_persistence.py`, `test_resume.py`: actual current winner state, strict FixedTrial replay, native trusted save/load, search-free fresh-process inference and subsequent BootstrapFewShot. |
| G11 docs/examples | PASS | [README](README.md), [example/live instructions](docs/EXAMPLES.md), executable `examples.conditional`; 7 tests, offline CLI run retained. |
| G12 benchmark | PASS | [raw JSON](evidence/benchmark.json), [CSV](evidence/benchmark.csv): 11 exhaustive architectures, Random/TPE/group TPE and four uniform semantic mock ablations, two seeds, equal budgets and per-trial measurements. |
| G13 final review | PASS | Independent source/spec review, fixes below; no deferred subsystem, custom execution engine, duplicate search lifecycle or production fake provider evidence. |
| G14 engineering quality | PASS | [pytest/JUnit](evidence/pytest.xml), [terminal result](evidence/pytest.txt), [coverage JSON](evidence/coverage.json), [separate threshold report](evidence/coverage-gate.json), [3.13 report](evidence/coverage-gate-python313.json), [Ruff](evidence/ruff-check.txt), [format](evidence/ruff-format.txt), [ty](evidence/ty-check.txt), [pre-commit](evidence/pre-commit.txt). |

## Commands and numerical evidence

Run from this repository with uv on PATH:

```sh
uv sync --locked --extra dev
uv run --locked --extra dev ruff check .
uv run --locked --extra dev ruff format --check .
uv run --locked --extra dev pre-commit run --all-files
uv run --locked --extra dev ty check
uv run --locked --extra dev pytest -q --cov=dspy_structure --cov-branch --cov-report=term-missing --cov-report=json:evidence/coverage.json --junitxml=evidence/pytest.xml
uv run --locked --extra dev python scripts/check_coverage.py evidence/coverage.json
uv run --locked --extra dev python -m examples.conditional --sampler semantic-mock --budget 3 --seed 0
uv run --locked --extra dev python -m benchmarks.run --seeds 0 1 --budget 20 --output evidence/benchmark.json
```

Primary result: **234 passed**, no skipped/xfail core tests. **837/846 statements = 98.9362%; 321/328 branches = 97.8659%**. Every module exceeds 85% statements; minimum is scoring at 96.6102%. Source-only coverage includes constructors, exceptions, imports and protocol declarations. No coverage exclusions or rule relaxations were added. Secondary interpreter runs the same suite and threshold check; its terminal/JUnit/JSON reports are retained separately. The native Optuna experimental group warning is expected and is not filtered.

Uncovered review: two TYPE_CHECKING imports each in sampler/middleware, two Protocol method bodies in scoring, the defensive final unresolved-choice assertion, and an objective-level fixed-cost guard already blocked by sequential precheck/callback. Remaining partial branches include Protocol declarations, a defensive slot-name condition and these guards. Critical invariant failure paths have direct tests; no artificial tests were added for unreachable defensive paths. See machine-readable missing lines/branches for exact locations.

The benchmark actually executed 14 runs × 20 trials = **280 search evaluations**, each 5 calls, totaling **1,400 search metric calls**, plus **55 exhaustive reference calls**. All policies reached the synthetic optimum 100 for seeds 0 and 1. Semantic mock runs each made 36 decision requests (288 total). Mock evidence is uniform and ignores context; prior/history/description/source ablations therefore intentionally produce identical selections. This is mechanics evidence, not semantic superiority. Both TPE policies ran beyond their 10-trial startup period. Elapsed time, best-so-far, unique architectures, native states, params and cumulative calls are retained; real token usage is unavailable for mocked HTTP evidence.

## Architectural decisions and review fixes

- Native DSPy traversal deduplicates aliases; a small alias-aware structural replacement helper supplements it. No new execution representation/runtime exists.
- Native DSPy copy fallback can share mutable state and split aliases. Reuse native copy, then validate isolation; reject unsafe fallback. Tests cover bound methods, inherited/private slots, objects with both dict/slots, container subclass attributes and unsupported mutable unordered state.
- Sets/frozensets in state support immutable builtin scalar atoms and exact tuples/frozensets recursively containing them. Other unordered members fail explicitly because their isolation cannot be validated safely without a separate copying framework.
- Native Jev naming is `typesafe:jev-latest` with `engine="lm15"`, model type auto. Generative decisions use a local native JSONAdapter. Both routes traverse actual rich Choice probability extraction; only HTTP transport bytes are mocked.
- Optuna categorical distributions have no arbitrary weights API; the semantic adapter uses standard NumPy weighted choice. Trial probability attrs are written through the existing live objective trial, avoiding private IDs and extra lifecycle hooks.
- Native Evaluate calls the metric with `(example, prediction)` and uses percentage scores. Program failures before a metric consume zero metric calls; caught metric errors still consume their invocation. Native failure-score/max-error policy is preserved.
- No reusable native reservation utility matched this contract. A small locked reservation counter enforces declarations, counts failed metrics and catches swallowed breaches.
- Revalidate scorer objectives/observations at the native storage boundary because nested dict/list observations can change after dataclass construction. Equivalent reversed/full candidate subsets now share canonical compatibility metadata.
- Current-run budgets on resume, first winner on ties, native trial caps, historical reconstruction and caller-provided revision responsibilities follow SPEC. Actual evaluated current winner state is retained; no program-wide compiled flag is added.
- Tests isolate native DSPy settings and fresh memory-only caches, close LMs and explicitly remove/dispose native SQLite sessions/engines. Python 3.13 exposed resource warnings; cleanup fixes were verified with `-W error::ResourceWarning` without warning filters.

## Environment notes, limits and unexecuted work

Windows `python` initially resolved to an unavailable Store shim and uv was absent. Created `.venv` with the bundled runtime. Sandbox cache permissions, setuptools' brace-containing redirected paths, Git shared-memory startup and Python version-link creation required approved command execution. Clean locked installation succeeded; a second interpreter was installed only inside `.python` with no registry/bin changes.

For local pre-commit, inherited empty Git credential-config values were lost by Windows child-process spawning. The quality invocation set process-local `GIT_CONFIG_COUNT=0` for local checks. Because this new repo's files are untracked, `GIT_INDEX_FILE=.quality-index; git add -A` supplied a temporary index to `pre-commit --all-files`; the user's real Git index was not staged. `PATH` included `.venv/Scripts`, and `UV_CACHE_DIR`/`PRE_COMMIT_HOME` pointed inside the workspace. CI runs ordinary checked-out tracked files and needs neither workaround.

Explicit scope limits: choices in arbitrary custom containers or structural cyclic tuples fail clearly; ordinary supported tuples and nonstructural cycles work. Mutable external resources/closures and arbitrary factory equivalence remain application obligations. Historical study replay preserves architecture, not unsaved evaluation-mutated state. Live providers require explicit authorization and native credentials; use the commands in `docs/EXAMPLES.md`. **No live/paid requests or live semantic benchmark were run.** Remote CI is configured but has not been triggered here. No unresolved mandatory gate blocker remains.
