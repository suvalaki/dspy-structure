Semantic decisions and context
==============================

For an installable real-data application with a fixed local Hugging Face model,
an independent OpenRouter selector, bounded task/history middleware and measured
native sampler controls, see :doc:`../cookbook/decision`. Its live requests are
explicitly opted in; this guide's executable examples remain offline.

``DecisionSampler`` connects native DSPy probability evidence to native Optuna
categorical parameters. The registry and the metric stay the same when you
switch between semantic sampling, Random, and TPE. Ordinary typed DSPy modules
are the primary input: the optimizer discovers matching registered portfolios
from their exact nominal signature classes. Composites normally declare that
class with ``TypedModule[Signature]``; eligible nested typed/native children are
discovered recursively within supported structural containers. Explicit ``ModuleChoice``
placeholders remain available for candidate restrictions and shared selections.

For each active structural parameter, the sampler creates a native DSPy
``Predict`` with a rich ``Choice`` output over the eligible implementation IDs.
It uses the output's ``probabilities`` and draws with NumPy's standard weighted
categorical primitive. It does not use the rich value's winning ``value`` as
the selection. Optuna stores the sampled ID in its ordinary trial parameters.
Singleton portfolios need no decision-model request.

The decision LM is separate from the task LM. The selector sets its own LM and
uses native ``JSONAdapter`` locally for generative evidence; native Jev requests
still use DSPy's decision adapter. The application's task LM and adapter are
preserved. Final compiled inference calls only the selected ordinary modules.

An offline semantic compilation
-------------------------------

The following example executes native DSPy ``Predict``, rich ``Choice``, LM,
Jev provider translation, and Optuna. A scoped HTTP transport patch supplies
**synthetic uniform probability evidence**. It ignores semantic content and
does not measure model reasoning or establish an optimization advantage. All
task implementations in this example are deterministic Python DSPy modules.
No live provider request is made.

.. doctest:: semantic_compile

   >>> import dspy
   >>> import optuna
   >>> from dspy_structure import DecisionSampler, StructuralOptimizer
   >>> from examples.conditional import Transform, dataset, make_registry, metric
   >>> from examples.offline_provider import offline_decision_lm

   >>> with offline_decision_lm() as (decision_lm, requests):
   ...     sampler = DecisionSampler(
   ...         lm=decision_lm,
   ...         seed=7,
   ...     )
   ...
   ...     optimizer = StructuralOptimizer(
   ...         registry=make_registry(),
   ...         metric=metric,
   ...         sampler=sampler,
   ...         max_full_evals=2,
   ...         track_stats=True,
   ...     )
   ...
   ...     compiled = optimizer.compile(
   ...         dspy.Predict(Transform),
   ...         trainset=dataset(),
   ...     )
   ...
   ...     output = compiled(x=2).y
   ...     decision_requests = len(requests)

   >>> isinstance(compiled, dspy.Module) and isinstance(output, int)
   True

   >>> len(optimizer.study.trials), optimizer.budget.used
   (2, 10)

   >>> decision_requests > 0
   True

This student is a normal ``dspy.Predict(Transform)``. It requires no explicit
placeholder. Matching uses signature class identity, rather than equal field
schemas or equal names. A composite module must expose its nominal contract
through a supported explicit declaration; do not assume an internal predictor
reveals the composite's external contract. In particular, do not infer the
original contract of ``ChainOfThought`` from its transformed predictor
signature.

The example transport patch is process-wide while active and restored on exit,
including exceptions. Run mock examples sequentially. Production package code
contains no fixed probability responses or mock provider.

How context changes
-------------------

The mandatory context contains the nominal signature name, instructions and
field names, annotations and roles; eligible candidate IDs; the current module path; earlier
selections in the same trial; the visible partial structure; and the supplied
objective description. Factories and live module objects are not serialized.
Nested choices become visible only when their parent implementation is chosen
and instantiated.

By default, ``OptunaHistoryMiddleware(max_trials=20)`` adds recent completed
native Optuna trials, their whole configurations, scalar values, and
``scoring_observations``. It also includes the best completed trial when that
trial is outside the recent window, without duplicating it. Thus a window of
20 may contain 21 records when a separate best record is needed. Failed and
pruned trials are excluded. An unmeasured candidate is unknown; it is not
assigned a score of zero. A whole-program score is not evidence of one
component's independent causal contribution.

The model's weights remain fixed. Later decisions can receive different
probabilities because earlier measured results change the context. This does
not guarantee improvement, monotonic progress, or superiority to native TPE.

Disable or customize history
----------------------------

Use ``history=False`` for a frozen-prior ablation. The mandatory signature,
candidate, path and current-selection context remains present.

.. doctest:: semantic_history

   >>> from dspy_structure import DecisionSampler, OptunaHistoryMiddleware
   >>> from examples.offline_provider import offline_decision_lm

   >>> with offline_decision_lm() as (decision_lm, _):
   ...     prior = DecisionSampler(
   ...         lm=decision_lm,
   ...         history=False,
   ...         seed=11,
   ...     )
   ...
   ...     short_history = DecisionSampler(
   ...         lm=decision_lm,
   ...         history=False,
   ...         middleware=[OptunaHistoryMiddleware(max_trials=3)],
   ...         seed=11,
   ...     )
   ...
   ...     prior_has_no_enrichers = prior.middleware == ()
   ...     history_limit = short_history.middleware[0].max_trials

   >>> prior_has_no_enrichers, history_limit
   (True, 3)

When replacing the default history window, set ``history=False`` and explicitly
add the desired history middleware. Otherwise your supplied middleware runs
after the default 20-trial history enricher. Custom enrichment runs in declared
order.

Write a middleware function
---------------------------

Middleware adds JSON-compatible values under a namespace in ``extensions``.
The decision contract is immutable and checked after each enricher. A
middleware may not change candidate IDs, nominal fields, paths, current
selections or the objective. It must not sample, modify native trials, run
metrics, or make hidden model calls.

.. doctest:: semantic_custom

   >>> import dspy
   >>> from dspy_structure import DecisionSampler, StructuralOptimizer
   >>> from examples.conditional import Transform, dataset, make_registry, metric
   >>> from examples.offline_provider import offline_decision_lm

   >>> def add_application_context(context, environment):
   ...     return context.with_extension(
   ...         "application",
   ...         {
   ...             "criterion": "Prefer simple implementations when evidence ties.",
   ...             "trial_number": environment.trial.number,
   ...         },
   ...     )

   >>> with offline_decision_lm() as (decision_lm, _):
   ...     sampler = DecisionSampler(
   ...         lm=decision_lm,
   ...         middleware=[add_application_context],
   ...         seed=5,
   ...     )
   ...
   ...     optimizer = StructuralOptimizer(
   ...         registry=make_registry(),
   ...         metric=metric,
   ...         sampler=sampler,
   ...         max_full_evals=1,
   ...     )
   ...
   ...     compiled = optimizer.compile(
   ...         dspy.Predict(Transform),
   ...         trainset=dataset(),
   ...     )
   ...
   ...     custom_is_last = sampler.middleware[-1] is add_application_context

   >>> custom_is_last
   True

``environment`` contains an independent native ``FrozenTrial``, a read-only
study-history query facade, the fixed registry snapshot, and the current
decision specification. The query facade returns copied native trials and
exposes no optimization or write methods. This cooperative API boundary is not
a Python security sandbox. Use existing observations for enrichment; scorer
extensions own any additional explicitly budgeted evaluations.

Descriptions, source and disclosure bounds
------------------------------------------

``ProgramDescriptionMiddleware`` optionally adds registered descriptions and
factory docstrings without instantiating inactive alternatives.
``SourceCodeMiddleware`` optionally uses Python inspection to add factory
source. Unavailable source is reported explicitly. Factory source may omit
the actual implementation, especially for wrappers and factories that delegate
elsewhere.

.. doctest:: semantic_disclosure

   >>> import dspy
   >>> from dspy_structure import (
   ...     DecisionSampler,
   ...     ProgramDescriptionMiddleware,
   ...     SourceCodeMiddleware,
   ...     StructuralOptimizer,
   ... )
   >>> from examples.conditional import Transform, dataset, make_registry, metric
   >>> from examples.offline_provider import offline_decision_lm

   >>> with offline_decision_lm() as (decision_lm, _):
   ...     source = SourceCodeMiddleware(max_chars=1200)
   ...     sampler = DecisionSampler(
   ...         lm=decision_lm,
   ...         middleware=[ProgramDescriptionMiddleware(), source],
   ...         max_context_chars=24000,
   ...         seed=5,
   ...     )
   ...
   ...     optimizer = StructuralOptimizer(
   ...         registry=make_registry(),
   ...         metric=metric,
   ...         sampler=sampler,
   ...         max_full_evals=1,
   ...     )
   ...
   ...     compiled = optimizer.compile(
   ...         dspy.Predict(Transform),
   ...         trainset=dataset(),
   ...     )
   ...
   ...     configured_limits = source.max_chars, sampler.max_context_chars

   >>> configured_limits
   (1200, 24000)

Source is limited to 4,000 characters per candidate by default. The complete
serialized decision context is limited to 65,536 characters by default. These
are character limits, not token or monetary budgets. Oversize total context
raises an error rather than silently dropping required fields. Reduce history,
source size or custom enrichment, or explicitly increase the total bound.

Neither descriptions nor source are enabled by default. Opting in sends the
added application data to the configured decision provider on live calls.
Before a live run, review mandatory signature/context content and any supplied
enrichment for data you intend to disclose. The default context does not
include candidate source or execution traces.

Probability validation and reproducibility
------------------------------------------

Evidence must contain exactly the eligible labels, finite nonnegative numeric
values, and positive finite total mass. The sampler aligns labels with the
Optuna categorical order and normalizes the mass. Invalid evidence raises an
explicit error; there is no silent uniform fallback. A zero-probability
candidate cannot be drawn from that distribution. Use a native alternative
sampler when you want a different search policy.

``seed`` controls the sampler's local weighted RNG and inherited nonstructural
fallback RNG. It does not fix provider responses, task stochasticity, or
external state. Native DSPy cache and usage tracking remain available. A sampler
may be bound to only one compilation at a time, and architecture trials are
sequential. Internal binding and per-trial metadata are released on success
and failure. ``track_stats=True`` on the optimizer retains per-decision
probabilities and selected IDs in native trial user attributes; it does not
attach a selector or study object to deployed inference.

Configure a live LM explicitly
------------------------------

For the pinned DSPy revision, Jev uses the native model name
``typesafe:jev-latest`` and default ``model_type="auto"``. Generative models
also use native ``dspy.LM``. Constructing the LM does not itself execute a
provider request:

.. doctest:: semantic_lm_configuration

   >>> import dspy

   >>> jev = dspy.LM(
   ...     "typesafe:jev-latest",
   ...     engine="lm15",
   ... )

   >>> generative = dspy.LM(
   ...     "openai/gpt-4o-mini",
   ...     engine="lm15",
   ... )

   >>> jev.close()

   >>> generative.close()

Supply credentials through the provider's native environment setup, such as
``TYPESAFE_API_KEY`` or ``OPENAI_API_KEY``. Passing either LM to
``DecisionSampler`` and compiling can make billable provider requests. The
executable example requires explicit ``--allow-live`` for this path:

.. code-block:: console

   uv run python -m examples.conditional --sampler semantic-live --decision-model typesafe:jev-latest --allow-live --budget 3

The live command is optional and is not run by documentation or offline tests.
See :doc:`search` for native sampler configuration and the synthetic benchmark
limitations.
