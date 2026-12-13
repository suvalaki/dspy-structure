# DSPy Structure

Select pre-existing DSPy implementations through explicit declarations and constructor adapters. Start from a root Signature; the constructed program executes ordinary DSPy/Python. DSPy owns evaluation and serialization, while native Optuna owns trials, sampling, storage and history.

Current prerelease: **0.2.0rc3**. Runtime pins: DSPy **3.5.0**, Optuna **5.1.0**, NumPy **2.5.5**; Python 3.12–3.13. The four exports are `Registry`, `Build`, `TypedModule` and `DecisionSampler`. This breaking API replaces the earlier graph-discovery/optimizer surfaces.

Start with a leaf that needs no constructor settings:

```python
import dspy
import optuna
from dspy_structure import Registry, TypedModule

class Transform(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()

class Double(TypedModule[Transform]):
    def forward(self, x):
        return dspy.Prediction(y=2 * x)

registry = Registry()
registry.register(Transform, Double, id="double")

@registry.adapter(Double)
def make_double(build):
    return Double()

program = registry.build(Transform, optuna.trial.FixedTrial({"root": "double"}))
assert program(x=5).y == 10
```

The signature describes runtime inputs/outputs. The adapter constructs the selected class; `x=5` is supplied later during execution. No initial student is needed. `TypedModule[Transform]` does not describe constructor arguments or prove behavior.

## Learn in order

1. [Quickstart](docs/quickstart.rst): no-argument leaf classes, registration, adapters and direct materialisation.
2. [Construction](docs/guides/construction.rst): constants/closures and root kwargs, selected child injection, parent-derived settings, then heterogeneous constructors and adapter specialisation.
3. [Shared dependencies](docs/guides/dependencies.rst): lazy resources requested by their nested consumers, multiple names of one type, fresh per-build caches and caller-owned cleanup.
4. [Native workflow](docs/guides/search.rst) and [persistence](docs/guides/persistence.rst): objective/bounds, actual winner retention, replay and saving. The optional [semantic sampler](docs/guides/semantic.rst) compares decision mechanisms over the same choices.
5. [Decision middleware](docs/guides/middleware.rst): prepare typed evidence, instructions and option descriptions with reusable core stages, including implementation source.

Each stage adds one construction responsibility. Detailed matching/failure rules live in the [API reference](docs/reference/index.rst); [migration notes](docs/guides/migration.rst) explain removed APIs.

## Runnable offline lessons

Run from the checkout with its pinned environment. The [lesson map](docs/EXAMPLES.md) connects the stages to these complete sources:

| Source | Command | Focus |
|---|---|---|
| [basic.py](examples/basic.py) | `uv run --locked python -m examples.basic --budget 4` | Leaf choices and a native objective |
| [construction.py](examples/construction.py) | `uv run --locked python -m examples.construction` | Explicit settings, nested strategies and specialised adapters |
| [nested.py](examples/nested.py) | `uv run --locked python -m examples.nested --sampler tpe --budget 4` | Conditional categorical paths and comparable initialization |
| [dependencies.py](examples/dependencies.py) | `uv run --locked python -m examples.dependencies` | Lazy named pools, nested sharing, lifetime and failure cleanup |
| [semantic.py](examples/semantic.py) | `uv run --locked python -m examples.semantic` | Separate decision LM with a mocked provider boundary |
| [decision_middleware.py](examples/decision_middleware.py) | `uv run --locked python -m examples.decision_middleware` | Typed core preparation, observations, implementation code and a custom callable |

`uv run --locked python scripts/check_canonical_examples.py` executes all six in fresh processes. These examples use deterministic Python/fake pools/synthetic data; the decision lessons mock uniform provider evidence. They read no credentials, dotenv files or external datasets. Uniform evidence demonstrates mechanics, not search quality.

`dspy_structure.decision` packages typed decision-call middleware alongside the four top-level core exports. Defaults exclude completed choices and describe contracts/objectives with all completed score history. Optional stages supply task details, contract examples, selected observations, authored implementation context, registered class source and explicitly configured summarization. Each stage receives an optimization snapshot and returns a prepared native DSPy predictor/evidence pair. Middleware can narrow the native model choices; the sampler rejects additions or reintroduction and preserves the native decision LM and full Optuna domain. The old JSON `context=` callback and sampler `history=` arguments are deleted; see the [middleware API](docs/reference/decision.rst).

Constructor inputs come from ordinary application calls or closures. `Build.child(name, **kwargs)` constructs preselected strategies; `Build.shared(type_or_id)` lazily shares explicitly declared resource objects within one build. Neither infers previous constructor arguments. Applications own resource lifetime and serialization limitations.

## Cookbook and historical measurements

Each cookbook task is an independent library: SST-2, AG News, BoolQ, GSM8K and SQuAD, with a sixth decision-model application using BoolQ. Recipe libraries own data contracts, pinned revisions, metrics, portfolios and Pydantic Settings/CliApp configuration. Shared application code owns generic sampling, native evaluation and typed reports. Task settings use OpenAI-compatible chat; separate decision settings use native System One requests. `DecisionSampler` requires native decision capability and rejects chat clients. Import/help/default inspection are offline; downloads and inference require `--run`, environment/dotenv loading is explicit, and existing artifacts require explicit replacement.

```sh
uv run --locked --project cookbook/boolq python -m dspy_structure_cookbook_boolq --help
uv run --locked --project cookbook/decision python -m dspy_structure_cookbook_decision --help
```

Use absolute project paths outside this checkout. See the [cookbook](docs/cookbook/index.rst). Prior measured reports and content-addressed source snapshots are preserved under `evidence/`. Those results belong to their recorded 0.1 construction API, source and provider environments; this breaking migration adds no live measurements or positive performance claim.

The separate [sampler comparison experiment](docs/cookbook/sampler_comparison.rst) compares Random, grouped TPE and DecisionSampler over a fixed 39-configuration AG News space. All policies select from the same 39 complete architecture IDs. Random/TPE retain native repeat sampling; decision middleware removes completed IDs and stops at full catalog coverage. The default budget is 39 attempted trials per sampler/seed. Its default command only inspects the paired protocol; execution requires explicit model configuration. An optional accuracy target enables early stopping and trials-to-target; omitting it uses the trial budget or decision-catalog exhaustion and leaves target metrics null. Typed reports retain each trial's score, the winner and separate heldout quality. The cookbook's script/CLI explicitly passes `StudyArtifactsCallback()` to save terminal aggregate/per-seed plots and curve data under the output's `plots/` directory, including honest partial or failed results. Programmatic experiments enable it with `execute(settings, callbacks=(StudyArtifactsCallback(),))`; an empty callback tuple generates no plots. With MLflow enabled, the artifact callback uploads its freshly generated plots while the MLflow callback records campaign reports on one study parent; all trial, heldout and optimization records are direct children, with sampler/seed parameters. Native DSPy tracing supplies durations. Earlier results and the running compact campaign retain their original protocol.

The cookbook's [study script](cookbook/sampler_comparison/src/dspy_structure_cookbook_sampler_comparison/study.py) visibly calls native `dspy.configure_cache` before `execute`; this setup is application code. Its typed script inputs select a JSON settings file, cache directory and explicit `--run`. The JSON separately declares `task.cache: true` and `decision.cache: false`. Each sampler-seed block loads one paired split using `(data_seed + sampler_seed) % 2**32`, with actual seeds and per-seed row hashes/IDs recorded in schema 5; all three samplers share that block's rows and fixed task-generation settings. Optional `--data-file` stratifies the cached selection+heldout pool into new roles while keeping calibration reserved; the default loader samples within the official dataset partitions. Overlap across seeds is allowed and does not establish statistical independence. The native cache namespace is shared across blocks for fixed models. Generic `execute` and the core preserve the caller's cache; they do not configure it. Repeated trials still build/evaluate programs, run metrics and produce enabled article traces while matching LM responses can be reused. There is no program-score or subtree cache. The running local study retains its frozen fixed-cohort conditions; this seed-dependent update applies to future runs.

The separate [HotpotQA cookbook](docs/cookbook/hotpotqa.rst) offers 192 fixed nested evidence/answering/verification architectures, native answer/support metrics and paired sampler comparisons. Its default command only inspects the plan; dataset files and live execution are explicit. The small local pilot is separate from the running AG News study and does not establish a sampler advantage. A prospective 35-seed comparison requires its own execution request.

The [synthetic harness](benchmarks/run.py) exhaustively checks eleven supplied behavioral alternatives, then runs native Random/TPE and uniform mocked semantic controls with fresh adapter initialization and matching trial counts:

```sh
uv run --locked python -m benchmarks.run --seeds 0 1 --budget 6 --output build/benchmark-0.2rc3.json
```

Output includes metric invocations, decision requests, configurations and timings. Existing output needs `--overwrite`. Small TPE budgets exercise its startup phase. Metric invocations are not tokens or monetary cost.

## Quality and scope

See [development commands](docs/development.rst) and `IMPLEMENTATION_STATUS.md` for actual results. Mandatory coverage remains at least 90% statements, 85% branches overall and 85% statements in every substantive module, measured independently. Full offline tests, scoped typing, pinned upstream-aligned Ruff/pre-commit, strict docs and both supported interpreters remain required.

0.2 removes the old graph-replacement, constructor-overlay, compatibility and optimizer/scorer APIs rather than retaining aliases. There is no source evolution, automatic portfolio acquisition, prompt optimization, model training or inference-time selection. Native whole-program DSPy serialization is a trusted-artifact deployment path; a `TypedModule` subclass retains its ordinary base-class dependency. Native replay reruns the same selected adapters to reconstruct initialization and cannot recover evaluation-mutated state. Save the actual evaluated winner when that matters.
