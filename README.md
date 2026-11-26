# DSPy Structure

Select explicitly registered implementations inside ordinary native DSPy programs
with Optuna. Choice locations are discovered from native signature types and
explicitly typed composite contracts. Implementations may introduce further choices. Compilation returns the
best evaluated ordinary DSPy module; inference needs no registry or sampler.

Tested pins: DSPy **3.5.0**, Optuna **5.1.0**, NumPy **2.5.5**. Python 3.12–3.13.
The exact environment is recorded in `uv.lock`. This package selects implementation
identity only. It does not change prompts, demos, weights, code or portfolios.

## Install and run

From this repository:

```sh
uv sync --locked --extra dev
uv run python -m examples.conditional --sampler tpe --budget 8
uv run python -m examples.conditional --sampler semantic-mock --budget 8
```

The examples are offline by default. A minimal application also needs no LM:

```python
import dspy
import optuna

from dspy_structure import ComponentRegistry, StructuralOptimizer, TypedModule


class Add(dspy.Signature):
    """Add an offset to an integer."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Offset(TypedModule[Add]):
    def __init__(self, offset):
        super().__init__()
        self.offset = offset

    def forward(self, x):
        return dspy.Prediction(y=x + self.offset)


class Program(TypedModule[Add]):
    def __init__(self):
        super().__init__()
        self.add = dspy.Predict(Add)

    def forward(self, x):
        return self.add(x=x)


registry = ComponentRegistry()

registry.register(
    Add,
    lambda: Offset(1),
    id="plus_one",
)

registry.register(
    Add,
    lambda: Offset(2),
    id="plus_two",
)

examples = [dspy.Example(x=x, y=x + 2).with_inputs("x") for x in range(3)]

optimizer = StructuralOptimizer(
    registry=registry,
    metric=lambda example, prediction: example.y == prediction.y,
    sampler=optuna.samplers.RandomSampler(seed=42),
    max_full_evals=8,
    track_stats=True,
)

compiled = optimizer.compile(
    Program(),
    trainset=examples,
    valset=examples,
)

print(compiled(x=10).y)
print(optimizer.study.best_params, optimizer.study.best_value)
```

For an ordinary program, use ``self.add = dspy.Predict(Add)`` inside your native
module and pass that module to ``compile``. Automatic discovery is enabled by
default when the exact signature class has registered alternatives. Declare
custom composites as ``class Composite(TypedModule[MySignature])``. The generic
contract is available from the class definition, including inherited concrete
bindings. Discovery continues through every selected implementation's nested
modules: registered contracts become choices, and unregistered contracts remain
fixed. A selected root is not immediately selected again. Composite attributes
can also declare ``add: Annotated[dspy.Module, Add]`` at class scope, or the
composite can expose ``signature = Add``. ``ModuleChoice`` remains the
lower-level interface for explicit restrictions/sharing; set
``auto_discover=False`` for fully manual choice placement.

Automatic discovery now fails closed if a composite's contract cannot be
established. With inspectable Python source, a pure forwarding method can inherit
its delegate's exact contract without an extra declaration. Branching, transformed
inputs/results and unavailable source require a declared contract. The generic
declaration above also works when pasted into an interactive session. Discovery
never runs `forward` to guess a contract; failures raise `StaticInferenceError`.

```sh
uv run python -m examples.automatic
uv run python -m examples.typed_nested
```

Full searchable Python documentation, executable use cases and parameter tables
are in [docs/index.rst](docs/index.rst). Build and test them locally:

```sh
uv sync --locked --extra dev --extra docs
uv run --locked --extra docs sphinx-build -W --keep-going -b html docs docs/_build/html
uv run --locked --extra docs sphinx-build -W --keep-going -b doctest docs docs/_build/doctest
uv run --locked --extra dev --extra docs python scripts/check_docs.py
```

Open `docs/_build/html/index.html` for the generated site. Documentation output
is local/CI-only; this private repository has no public documentation deployment.

Applications may register native `Predict`, `ChainOfThought`, composite modules,
or preoptimized prototypes using `register_module`. Registration asserts the
external behavioral contract; it does not infer it from internal predictors.
Signature matching uses exact class identity. Same-schema classes are distinct.
An explicitly declared ``TypedModule`` contract must match its registration;
unbound generic parameters and contradictory declarations fail explicitly.
Factories must return fresh modules with equivalent initial state. Inactive
factories are never invoked. Snapshots freeze portfolios and ordinary metadata,
but cannot freeze closures or external resources. Unsafe native copying fails
explicitly to preserve student and prototype isolation.
Set/frozenset state supports immutable builtin scalar atoms and exact tuples or
frozensets recursively containing them. Mutable unordered members fail explicitly
because copy isolation cannot be verified safely.

## Composition and replay

For explicit control, put `ModuleChoice(Signature, candidates=None, shared_key=None)`
in an ordinary module attribute, list, dictionary or tuple. Unresolved execution fails.
Distinct placeholders select independently. An equal `shared_key` ties candidate
IDs while creating separate instances; exact placeholder aliases produce one
instance. Nested choices in those separate instances remain independent.

Canonical parameter IDs start at `root`: attributes use `.a:name`, list/tuple
indices `.i:0`, and dictionary keys `.k:s:name` or `.k:i:1`. Selected branches
append `::candidate`; shared parameters use `shared::key`. Names, IDs and keys
are percent-escaped, including dots. First depth-first alias occurrence supplies
the canonical name. Eligible subsets use registry order. Structural dictionaries
support string and non-boolean integer keys. Arbitrary custom containers and
tuples with structural cycles fail explicitly. Ordinary aliases and nonstructural
cycles are preserved. Recursive candidate expansion is bounded to depth 32 and
256 choices; overflow is a pruned architecture, never a low score.

```python
replayed = optimizer.reconstruct(
    student,
    trial_number=optimizer.study.best_trial.number,
)
# Or supply params=optimizer.study.best_params, exclusively.

compiled.save("compiled/", save_program=True)
loaded = dspy.load("compiled/", allow_pickle=True)
```

Programs subclassing `TypedModule` retain that base-class dependency when loaded;
install `dspy_structure` in their deployment environment. Inference does not
require a registry, study or decision model.

`student` is the same original architecture used for compilation. Replay uses
native `FixedTrial` and unchanged factories, without sampling or evaluation.
Missing, invalid, extra and inactive parameters fail. State-only native saving
requires replaying the architecture before `load`. Full-program saving preserves
the actual evaluated winner, including mutable evaluation state. Historical
winners resumed from a study are reconstructed and cannot recover such state
without the saved program. Native pickle artifacts execute code: load only
trusted artifacts. No custom serializer is provided.

The result retains existing compilation flags and demos; it is not globally
marked prompt-compiled. Eligible uncompiled predictors can subsequently use a
native optimizer such as `BootstrapFewShot`. Previously compiled submodules keep
their native limitations. Structural reproducibility does not imply identical
stochastic outputs or timing.

## Semantic sampler and context

`DecisionSampler(lm=decision_lm, seed=42)` obtains probabilities from actual native
DSPy `Predict` and rich `Choice`, then uses NumPy's weighted categorical draw.
It supports native Jev (`dspy.LM("typesafe:jev-latest", engine="lm15")`) and
supported generative providers, e.g. `dspy.LM("openai/gpt-4o-mini", engine="lm15")`.
The selector locally uses the native JSON adapter for generative evidence and
leaves the task LM and adapter unchanged. Invalid/missing probability evidence
fails explicitly. Zero-probability candidates cannot be sampled. Singletons need
no decision request. One sampler cannot serve simultaneous compilations.

Default context includes the nominal signature, active candidates, path,
prior selections, visible structure, objective and the latest 20 completed native
Optuna trials plus the best, without duplication. Scores describe whole
configurations; unmeasured implementations remain unknown. Set `history=False`
for a frozen-prior ablation. Add middleware in order:

```python
from dspy_structure import (
    DecisionSampler,
    ProgramDescriptionMiddleware,
    SourceCodeMiddleware,
)

sampler = DecisionSampler(
    lm=decision_lm,
    middleware=[
        ProgramDescriptionMiddleware(),
        SourceCodeMiddleware(max_chars=4000),
    ],
    seed=42,
)
```

Descriptions/docstrings and factory source are opt-in disclosures to the model
provider. Source may omit implementation details. Custom middleware returns a
`DecisionContext` enriched through `context.with_extension(namespace, value)`;
the mandatory core cannot change. Its environment exposes read-only study
history and copied trial data. Middleware must not evaluate, sample or mutate
trials. It is a cooperative Python interface, not a security sandbox. The default
serialized context bound is 65,536 characters; oversized context fails clearly.
Conditioning changes context, not model weights. No semantic superiority is claimed.

Live provider examples require both configured native provider credentials and
`--allow-live`; see [examples and benchmark instructions](docs/EXAMPLES.md).
Live requests and live semantic benchmarks were not run for acceptance.

## Evaluation and budgets

Supply exactly one of `metric` or `scoring`. Default `ProgramScoring` delegates to
native `dspy.Evaluate` and preserves its percentage scale and error policy.
`valset=None` reuses trainset for selection; an external holdout is recommended.
Only architecture trials are sequential; native example-level threads remain
available through `num_threads`.

Choose one budget mode: `max_metric_calls`, `max_full_evals`, or `auto` in
`light/medium/heavy` (20/50/100 full evaluations). All unset means light. A full
evaluation equals `len(valset)` metric calls. These units are not tokens, LM
requests, time or money. Actual started metrics count, including raised metrics.
Native failures before a metric starts consume no metric calls.

A custom `ScoringStrategy` implements `estimate_metric_calls(context) -> int`
and `score(program, context) -> ScoringResult`. It must declare a positive
conservative upper bound, then use `context.budget.wrap(metric)` or call
`context.budget.consume()` before every metric invocation. Uninstrumented calls
cannot be enforced. The context contains trainset, valset, selections and
occurrence mapping. Reservations are atomic, count exceptions, detect swallowed
breaches and release unused capacity. Incomplete/breached scores never complete
a trial. Objectives must be finite scalars; observations must be JSON mappings.

`n_trials` and `timeout` on compile add native stopping limits. Without explicit
`n_trials`, the metric-call limit also caps trial attempts, preventing zero-call
failure loops; failed/pruned attempts count toward this cap. No-choice students
get one evaluation. Unfunded evaluations stop without assigning an objective.
Native timeout operates at trial boundaries, not as hard evaluation cancellation.

Pass an existing maximize `study` to use native storage/resumption; it owns its
sampler. Budget covers additional expenditure in the current compile call.
Compatibility metadata rejects known registry/student/dependency/revision
mismatches. Set `study_identity` to an application revision and keep code,
factories, data, task model and metric unchanged; arbitrary closures are not
hashed. Unmarked historical completed studies are rejected. Optuna owns scores
and history; trial attrs retain metric reservations/actuals, selections and scoring
observations. `track_stats=True` adds probability diagnostics and a small winner
summary; false leaves optimizer stats unset and attaches no winner diagnostics.

## Validation and measured evidence

```sh
uv run --locked --extra dev ruff check .
uv run --locked --extra dev ruff format --check .
uv run --locked --extra dev pre-commit run --all-files
uv run --locked --extra dev ty check
uv run --locked --extra dev pytest -q --cov=dspy_structure --cov-branch --cov-report=term-missing --cov-report=json:evidence/coverage.json --junitxml=evidence/pytest.xml
uv run --locked --extra dev python scripts/check_coverage.py evidence/coverage.json
uv run --locked --extra dev python -m benchmarks.run --seeds 0 1 --budget 20 --output evidence/benchmark.json
```

CI uses the same quality commands and pinned tools. Ruff mirrors the pinned DSPy
release settings; typing covers registry, budget and scoring boundaries, not
dynamic DSPy signatures. Coverage has no exclusions and enforces separate 90%
statement, 85% branch and 85% per-module floors.

See [implementation status and acceptance report](IMPLEMENTATION_STATUS.md),
[coverage evidence](evidence/coverage-gate.json), and [raw benchmark](evidence/benchmark.json).
The benchmark has eleven exhaustive architectures and compares native Random,
TPE, grouped multivariate TPE and four semantic mock ablations under equal metric
budgets. Mock probabilities are uniform and ignore context. They test plumbing,
not semantic quality. TPE's first ten trials use its startup policy.

Deferred: automatic discovery/config loaders, growing portfolios, mutation,
nested prompt optimization, local component scoring/cache, runtime routing,
distributed architecture trials and decision-model training.
