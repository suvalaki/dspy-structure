# DSPy Structure

Select explicitly registered implementations inside ordinary native DSPy programs
with Optuna. Choice locations are discovered from native signature types and
explicitly typed composite contracts. Implementations may introduce further choices. Compilation returns the
best evaluated ordinary DSPy module; inference needs no registry or sampler.

Tested pins: DSPy **3.5.0**, Optuna **5.1.0**, NumPy **2.5.5**. Python 3.12–3.13.
[Read the Python documentation](https://suvalaki.github.io/dspy-structure/),
including the API reference, parameter guide and optimization cookbook.
The exact environment is recorded in `uv.lock`. This package selects implementation
identity only. It does not change prompts, demos, weights, code or portfolios.

## Install and run

For five independent public-dataset libraries with retained local Ollama measurements, see the
[optimization cookbook](docs/cookbook/index.rst). It covers SST-2, AG News, BoolQ,
GSM8K and SQuAD, including flat and hierarchical portfolios, native Random/TPE,
held-out evaluation and quality-versus-model-call costs. Install the optional
dependencies with `uv sync --locked --extra cookbook`; imports and normal tests
do not download data or invoke models. Each task is now an installable project
under `cookbook/<task>/` with its own `pyproject.toml`, depending on this library
and shared cookbook support. Dataset specifications, conversions, metrics and
Pydantic settings live with each recipe; reusable partitioning and native
execution remain shared. For example:

```sh
uv run --locked --project cookbook/sst2 python -m dspy_structure_cookbook_sst2 --list
uv run --locked --project cookbook/sst2 python -m dspy_structure_cookbook_sst2 --help
```

Use an absolute `--project` path to run from another working directory. The uv
workspace deliberately shares its lockfile and environment. Historical measured
sources and environment fingerprints are preserved in
[evidence/cookbook/source-snapshot](evidence/cookbook/source-snapshot/manifest.json);
raw measured reports are unchanged. Import and run the cookbook packages directly.
The former `examples.cookbook.*` forwarding modules have been removed; ordinary
API lessons remain under `examples/`.

An additional [`cookbook/decision`](cookbook/decision/pyproject.toml) project
uses the real `DecisionSampler` with separate task and selector LMs. All recipe
CLIs use Pydantic Settings `CliApp`, describe their configuration offline by
default, and require `--run` for inference. Nested `--task.*` and `--decision.*`
settings configure independent OpenAI-compatible endpoints. Environment/dotenv
loading and overwriting existing artifacts are explicit. See the
[configuration guide](docs/cookbook/configuration.rst) and
[decision-model recipe](docs/cookbook/decision.rst). Optional Ollama provisioning
and pinned GGUF verification remain provider-specific. The refactor made no live
model calls; historical reports retain their exact measured provider protocol.
The small `ExperimentDriver` library object exposes configure, select, finalize,
assess and replay phases, native sampler strategies, ordinary observational
callbacks and typed JSON reports. Standard Python logging supplies diagnostics;
see the same configuration guide for direct library use.

From this repository:

```sh
uv sync --locked --extra dev
uv run python -m examples.conditional --sampler tpe --budget 8
uv run python -m examples.conditional --sampler semantic-mock --budget 8
```

The introductory commands above are offline. A minimal application also needs no LM:

```python
import dspy
import optuna

from dspy_structure import StructuralOptimizer, TypedModule, register


class Add(dspy.Signature):
    """Add an offset to an integer."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


@register(id="plus_one")
class PlusOne(TypedModule[Add]):
    def forward(self, x):
        return dspy.Prediction(y=x + 1)


@register(id="plus_two")
class PlusTwo(TypedModule[Add]):
    def forward(self, x):
        return dspy.Prediction(y=x + 2)


class Program(TypedModule[Add]):
    def __init__(self):
        super().__init__()
        self.add = dspy.Predict(Add)

    def forward(self, x):
        return self.add(x=x)


examples = [dspy.Example(x=x, y=x + 2).with_inputs("x") for x in range(3)]

optimizer = StructuralOptimizer(
    metric=lambda example, prediction: example.y == prediction.y,
    sampler=optuna.samplers.RandomSampler(seed=42),
    max_full_evals=8,
    track_stats=True,
)

compiled = optimizer.compile(
    Program(),
    valset=examples,
)

print(compiled(x=10).y)
print(optimizer.study.best_params, optimizer.study.best_value)
```

`@register` adds a concrete `TypedModule[Signature]` class to the package registry
when Python imports its defining module. The signature comes from the generic
base; no factory runs during registration. Omit `registry` on the optimizer to
use those registrations. Both bare `@register` and `@register(id="stable_name")`
are supported; the default ID is the class's module plus qualified name.
Explicit IDs are useful when the same code runs both as a script and an import.

Import your implementation modules before compiling or reconstructing. Only
decorated classes are enrolled; there is no package scanning or implicit
registration of every subclass. An optimizer freezes its portfolio when first
binding its study and retains it for later compilation and replay.
Duplicate IDs raise an error, including after an explicit module reload. Use
`get_default_registry()` to inspect the registry, and `.clear()` to reset it
between independent sessions. Existing snapshots and compiled programs survive
clearing; existing optimizers retain their bound portfolios too. Create a new
optimizer to use newly registered alternatives. For isolated portfolios, pass an explicit `ComponentRegistry` to the
optimizer; it is used alone. The decorator can also target that registry with
`@register(registry=my_registry)`. Classes needing constructor arguments can bind
them directly on the decorator:

```python
@register(
    id="configured_add",
    init_kwargs={"delta": 3},
)
class ConfiguredAdd(TypedModule[Add]):
    def __init__(self, *, delta):
        super().__init__()
        self.delta = delta

    def forward(self, x):
        return dspy.Prediction(y=x + self.delta)
```

Use `init_args=(...)` for positional arguments. Binding creates a lazy standard
partial factory; it does not change ordinary calls such as `ConfiguredAdd(delta=5)`.
Each registration has fixed configuration, and variants use different IDs.
Argument containers are captured shallowly; keep their referenced values stable
through optimization/replay. Explicit factories remain available when each new
instance needs freshly created dependencies. The [composition guide](docs/guides/composition.rst)
covers both forms and their validation rules.

For different constructor settings at different occurrences, mark ordinary
native module instances with `configure`:

```python
from dspy_structure import configure

self.short = configure(
    dspy.Predict(ExtractionSignature),
    init_kwargs={"limit": 20},
)

self.long = configure(
    dspy.Predict(ExtractionSignature),
    init_kwargs={"limit": 100},
)
```

Place these assignments in your parent module's `__init__`. Automatic discovery
uses the same registered alternatives at both locations, with separate instances
and local settings. Local keywords override decorator defaults; `init_args=None`
retains positional defaults and a supplied sequence replaces them. Required
arguments may be left unbound on `@register` and supplied by each occurrence.
Bindings must be compatible with every eligible class before that occurrence is
sampled. Configurations work with registered module classes/standard partials;
opaque factories and prototypes remain available without local overrides.
`configure` returns the same native object and adds no execution wrapper.
Run `uv run python -m examples.occurrence_config` for a complete offline program.

Scoped setup helpers are also available:

```python
from dspy_structure import constructor_defaults, registry_scope

with registry_scope(my_registry):
    # @register and optimizers created here default to my_registry.
    optimizer = StructuralOptimizer(metric=metric)

with constructor_defaults(init_kwargs={"limit": 20}):
    self.short = configure(dspy.Predict(ExtractionSignature))
    self.backup = configure(dspy.Predict(ExtractionSignature))
```

Nested blocks restore previous defaults, including on exceptions. Constructor
defaults apply to explicit `configure` calls; each object captures its settings
for later compilation outside the block. Registry scopes do not clear entries
on exit. Explicit local arguments take precedence in both APIs.

For an ordinary program, use ``self.add = dspy.Predict(Add)`` inside your native
module and pass that module to ``compile``. Automatic discovery is enabled by
default when the exact signature class has registered alternatives. Declare
custom composites as ``class Composite(TypedModule[MySignature])``. The generic
contract is available from the class definition, including inherited concrete
bindings. Discovery continues through every selected implementation's nested
modules: registered contracts become choices, and unregistered contracts remain
fixed. A selected root is not immediately selected again. ``ModuleChoice`` remains the
lower-level interface for explicit restrictions/sharing; set
``auto_discover=False`` for fully manual choice placement.

Contracts describe compatibility; optional `fixed` controls replacement at a
particular occurrence. `fixed(module)` retains that implementation while allowing
discovery in its children. `fixed(module, descend=False)` keeps the whole subtree
atomic. This is useful for a typed implementation's internal native predictor:

```python
from dspy_structure import fixed


class Direct(TypedModule[Add]):
    def __init__(self):
        super().__init__()
        self.predict = fixed(dspy.Predict(Add))

    def forward(self, x):
        return self.predict(x=x)
```

`fixed` returns the same module, without an inference wrapper. Explicit
`ModuleChoice` restrictions/sharing remain available. The
[API layers guide](docs/guides/api_layers.rst) explains these controls and
`resolve_program(student, params=..., registry=...)`, which materializes an
architecture without requiring a metric or optimizer. Validation-only selection
also works with `optimizer.compile(student, valset=examples)`.

Canonical discovery uses native predictor signatures and `TypedModule` composite
contracts. Unknown active contracts raise `ContractError`; fixed scaffolding can
use `fixed`. Composite `.signature` attributes, `Annotated` contracts, source
forwarding inference and compiler-owned compatibility methods are deprecated.
They emit `LegacyAPIWarning` and are scheduled for removal in the next breaking
release. See the [migration guide](docs/guides/migration.rst). Native predictors,
explicit registries and `ModuleChoice` controls remain fully supported.

```sh
uv run python -m examples.automatic

uv run python -m examples.typed_nested

uv run python -m examples.decorated

uv run python -m examples.document_review --sampler tpe --budget 12
```

The [document-review guide](docs/guides/document_review.rst) demonstrates the full
ReviewDocument → ExtractFacts/AssessRules hierarchy, with two implementations for
each of seven signatures. Fact extraction can select a parser-plus-summarizer
composite or one flat implementation of the same contract. Its runnable example
prints both architectures, optimizer configuration, actual trials and the winner.

Full searchable Python documentation, executable use cases and parameter tables
are in [docs/index.rst](docs/index.rst). Build and test them locally:

```sh
uv sync --locked --extra dev --extra docs
uv run --locked --extra docs sphinx-build -W --keep-going -b html docs docs/_build/html
uv run --locked --extra docs sphinx-build -W --keep-going -b doctest docs docs/_build/doctest
uv run --locked --extra dev --extra docs python scripts/check_docs.py
```

Open `docs/_build/html/index.html` for the local site, or use the
[published Python documentation](https://suvalaki.github.io/dspy-structure/).
The [Python docs workflow](.github/workflows/docs.yml) validates and deploys
Sphinx HTML to GitHub Pages on relevant `main` changes, published releases
(including prereleases), and manual runs. Release builds use the released tag.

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
Contract analysis avoids application annotation expressions and module hooks;
native copying and selected factories still use their normal trusted Python
protocols. Original students must have copyable state, even when some of their
children will be replaced. There is no custom graph copier.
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

The original provider/benchmark examples require configured credentials and
`--allow-live`; see [examples and benchmark instructions](docs/EXAMPLES.md).
Their original core acceptance used mocked provider boundaries. The separate
[decision cookbook](docs/cookbook/decision.rst) retains separate historical
live evidence with a pinned Hugging Face task model and OpenRouter selector;
fresh runs require explicit `--run` and independently configured endpoints.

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

Cookbook component tests live with each library. For example,
`uv run --locked --directory cookbook/sst2 --group test python -m pytest -q`
runs SST-2's suite. Root pytest discovers the core, repository integration tests
and all seven cookbook suites; see the [package testing guide](docs/development.rst).

```sh
uv run --locked --extra dev ruff check .
uv run --locked --extra dev ruff format --check .
uv run --locked --extra dev pre-commit run --all-files
uv run --locked --extra dev ty check
uv run --locked --extra dev python -m coverage run -m pytest -W error::dspy_structure.errors.LegacyAPIWarning -q --junitxml=evidence/pytest.xml
uv run --locked --extra dev python -m coverage json -o evidence/coverage.json
uv run --locked --extra dev python -m coverage report -m
uv run --locked --extra dev python scripts/check_coverage.py evidence/coverage.json
uv run --locked --extra dev python -m benchmarks.run --seeds 0 1 --budget 20 --output evidence/benchmark.json
```

Coverage starts before pytest imports the warning category, so package imports
are measured too. CI uses the same quality commands and pinned tools. Ruff mirrors the pinned DSPy
release settings; typing covers registry, budget, scoring and cookbook
settings/driver/report boundaries, not dynamic DSPy signatures. Coverage includes
the core and all cookbook libraries, has no exclusions, and enforces separate 90%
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
