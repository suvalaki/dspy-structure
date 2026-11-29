# Examples and synthetic benchmark

## Start with the API lessons

Read the [arithmetic quickstart](quickstart.rst), then the
[purpose-based learning route](guides/workflow.rst). The route separates defining
the program/candidate menu, objective, and bounds from running and rerunning
optimization, using the selected native program, and inspecting its study records.
Basic examples are small runnable teaching companions; cookbook libraries assemble
those concepts into complete experiments.

Run `uv run python -m examples.automatic` offline to inspect flat-root, child and
whole-wrapper replacement, then a real compilation between arithmetic alternatives.
Fixed-selection materialization is labeled separately from optimization. Use
`examples.conditional` afterward for arithmetic shared selections and sampler
switching. The typed-nested, decorated, occurrence-configuration and document-review
examples below are optional focused extensions, not prerequisites for the basic loop.

## Cookbook applications

The [dataset-backed cookbook](cookbook/index.rst) adds five independent libraries
with retained local-Ollama measurements and disjoint selection/held-out samples. Run
`uv run --locked --project cookbook/sst2 python -m dspy_structure_cookbook_sst2 --list` to inspect one standalone recipe project
without dataset or model calls. Each task has its own `pyproject.toml` and
installed `dspy_structure_cookbook_<task>` package owning its dataset contract,
conversion, metrics, portfolio and Pydantic settings. Generic native execution
lives in `dspy_structure_cookbook`. All projects depend on `dspy-structure` as a library.
The uv workspace shares one lockfile and environment. Import and run these
packages directly; the former `examples.cookbook.*` forwarding modules are
removed. Ordinary API lessons stay under `examples/`. See the cookbook methodology
before running live examples.

The additional [decision-model recipe](cookbook/decision.rst) is its own project
under `cookbook/decision`. Its default `dspy-cookbook-decision` CLI describes the
experiment offline. All recipe entry points use native Pydantic Settings
`CliApp`, with explicit `--run`, independent OpenAI-compatible task/decision
endpoint settings, opt-in environment/dotenv sources and explicit artifact
replacement. The small `ExperimentDriver` provides visible phases, native sampler
strategies, observational callbacks, standard logging and typed reports. See
[configuration and library use](cookbook/configuration.rst). Ollama provisioning
and pinned GGUF verification remain optional provider-specific setup. This
refactor made no live calls and preserves the historical measured evidence.

## Additional API lessons

For different constructor settings at automatically discovered occurrences, run
`uv run python -m examples.occurrence_config --budget 4`. Two ordinary native
predictors share one signature and the same two implementation IDs. Their local
limits are 2 and 4, supplied through `configure`; neither implementation needs
global constructor defaults. The example optimizes implementation identity,
prints the separate instances/settings and checks exact replay. One reference
architecture is enqueued, and no model is called. It uses ``registry_scope`` for
isolated enrollment/optimizer setup and nested ``constructor_defaults`` for local
limits. Compilation and replay happen after those blocks exit.

For the full seven-contract document-review tree, run
`uv run python -m examples.document_review --budget 12 --seed 7 --sampler tpe`
and read the [document-review guide](guides/document_review.rst). Each signature
has two decorated implementations. Hierarchical extraction uses parser and
summarizer children; flat extraction performs both operations inline under the
same contract, so those child parameters disappear. The JSON report shows both
complete reference replays, their resolved trees and outputs, and actual native
study results. The task uses five deterministic toy text-policy examples and
no LM. Two complete reference architectures are explicitly enqueued for the
demonstration; this is not a claim of unforced search performance.

For the default decorator workflow, run
`uv run python -m examples.decorated --budget 8 --seed 7`. Explicit `@register`
definitions populate the package registry on normal application import; the
optimizer needs no registry argument. The example uses a fixed unregistered
pipeline with conditional typed/native child portfolios, no model calls, and
one clearly labeled enqueued reference architecture. Its lowercasing class has a
required constructor argument bound with ``@register(init_kwargs=...)``; only a
selected instance is constructed. Run it in a fresh process;
reloading decorated definitions with duplicate IDs fails strictly.

For the optional isolated explicit-registry workflow, run
`uv run python -m examples.typed_nested --budget 8 --seed 7` and see the
[typed composition guide](guides/composition.rst). An unregistered typed pipeline
contains two registered typed extraction alternatives, each introducing lower
typed/native choices. The example replays both conditional branches and compiles
with one explicitly enqueued reference architecture, using deterministic task
modules and no LM. `uv run python -m examples.automatic` uses explicit generic
contracts around ordinary native predictors. All public examples are migrated;
`scripts/check_canonical_examples.py` rejects legacy API usage in fresh processes.

The conditional example below demonstrates lower-level `ModuleChoice` controls,
including explicit shared selection with independent nested choices.

Run from the repository root after `uv sync --locked --extra dev`:

```sh
uv run python -m examples.conditional --sampler random --budget 8 --seed 0
uv run python -m examples.conditional --sampler tpe --budget 8 --seed 0
uv run python -m examples.conditional --sampler semantic-mock --budget 8 --seed 0
uv run python -m benchmarks.run --seeds 0 1 --budget 8 --output evidence/benchmark.json
```

The deterministic task returns `4*x+1`. The student sums two integer transforms,
with their outer implementation IDs tied by `shared_key="strategy"`. Shared
selection creates two separate concrete instances. Selecting `staged` introduces
one independent offset choice in each instance. The fixed conditional space has
eleven architectures; two reach the exhaustive optimum of 100 under the native
DSPy evaluation scale. No optimum is enqueued in the benchmark. One full
evaluation costs five metric calls, and all policies receive the same limit.

The semantic mock passes synthetic uniform probability evidence through native
DSPy `Predict`, rich `Choice`, `LM`, Jev provider translation and the Optuna
sampler. A scoped HTTP transport patch intercepts every request and restores the
original transport on exit. This patch is process-wide while active: run these
examples sequentially. No task or decision provider is called by default.

The mock ignores semantic content, descriptions, source and measured history.
Prior-only, history, description and source runs demonstrate that each context
configuration executes; they do not test semantic reasoning or establish search
superiority. Given the same seed, these mock ablations intentionally produce the
same architectures. Default TPE startup is ten trials, so the eight-trial smoke
run primarily exercises its startup sampling. A larger explicit budget tests
post-startup behavior, for example `--budget 20`.

The harness writes raw JSON and adjacent per-trial CSV: best-so-far score versus
cumulative metric calls, native trial state and parameters, unique completed
architectures, decision calls, and elapsed time. Full JSON also contains the
eleven exhaustive reference measurements, run summaries, dependency versions,
seeds, limits and measurement conditions. Timing varies by machine; architecture
reproducibility does not imply identical timing or live model outputs. Mock HTTP
evidence reports no real LM token usage.

Live decision providers are optional and may incur cost. Configure the chosen
provider's credentials using the native DSPy/lm15 environment conventions. For
example, configure `TYPESAFE_API_KEY` for Jev or `OPENAI_API_KEY` for OpenAI. Then
explicitly opt in:

```sh
uv run python -m examples.conditional --sampler semantic-live --decision-model typesafe:jev-latest --allow-live --budget 3
uv run python -m examples.conditional --sampler semantic-live --decision-model openai/gpt-4o-mini --allow-live --budget 3
```

The installed DSPy version uses native Jev naming `typesafe:jev-latest` and
default `model_type="auto"`. For a generative provider, the semantic sampler uses
the native JSONAdapter locally, preserving the application's task LM and
adapter. Live requests have not been run as part of offline acceptance. Context
includes the declared signature, current selections, visible structure and
completed program scores; descriptions and source are only disclosed when their
middleware is explicitly supplied.
