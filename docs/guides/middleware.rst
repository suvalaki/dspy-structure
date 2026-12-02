Preparing decision calls with middleware
========================================

Read :doc:`semantic` first. ``DecisionSampler`` prepares a fresh DSPy decision
call before each nonsingleton structural choice, including nested choices.
Middleware changes the evidence and question presented to the decision model
and may restrict the model's eligible choices. Optuna's registered categorical
domain stays fixed; middleware cannot add choices or execute hidden evaluations.

The core library provides these interfaces in ``dspy_structure.decision``.
``DecisionCall`` groups a native ``dspy.Predict``, its active ``candidates``
metadata and typed ``DecisionEvidence``. Candidates are working metadata for
middleware, not another serialized copy of the native question's choices.
``DecisionContext`` is a detached optimization-state
snapshot available to preparation code. Middleware takes ``(call, context)`` and
returns a ``DecisionCall``. These are DSPy Structure types, not upstream DSPy
classes. The predictor itself is an existing DSPy object.

The preparation path
--------------------

.. code-block:: text

   Native Optuna asks for one registered categorical choice
     -> construct a fresh predictor and typed evidence
     -> run middleware in the supplied order
     -> validate the prepared call after each stage
     -> native DSPy Predict and DecisionAdapter
     -> native decision probabilities
     -> validated, seeded weighted draw

Context received by middleware is not automatically model input. The model sees
the prepared evidence, signature instructions, question configuration and any
explicit demonstrations. Typed evidence reaches the native request as an object
at ``state.inputs.evidence``; it is not a JSON-encoded string inside that object.

DSPy's Signature instructions become the shared state's instructions. The
selection output's description or per-field instructions become the native
question instructions. ``Predict.set_criteria`` changes descriptions for the
existing choice labels. DSPy owns this translation and the LM's normal caching,
history and tracing behavior.

There is no need to replace or subclass ``DecisionAdapter``. Its wrapped
``adapter`` serves generative-model formatting; native decision calls bypass
that wrapped adapter. Middleware here runs before the upstream decision adapter
and uses public ``Predict`` and Signature configuration.

Reusable middleware shipped in core
-----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 23 77

   * - Stage
     - Contribution
   * - ``ExcludeEvaluated``
     - Removes choices already selected in completed trials from the actual
       native Choice question, independently of the prompt's history window.
   * - ``ArchitectureContext``
     - Includes an explicit full-architecture ID to nested component-selection
       mapping, so the initial decision can see every complete alternative.
   * - ``ContractContext``
     - Contract fields and generic component criteria containing authored
       descriptions and direct child contracts once. Supplied descriptions are
       retained; no special case silently discards authored information.
   * - ``ObjectiveContext``
     - Native study direction and selection wording, with explicit optional
       metric name, scale and interpretation supplied by the application.
   * - ``TrialHistory``
     - All completed trials by default. An explicit window can retain recent
       trials and an older best. Whole-program scores are not causal child scores.
   * - ``TaskContext``
     - Explicit application task/rubric information.
   * - ``ContractExamples``
     - Bounded input/output examples selected by the current contract.
   * - ``TrialObservations``
     - Explicitly selected observation keys from the historical trial records.
   * - ``ImplementationContext``
     - All explicitly provided authored implementation details, such as bound
       prompt text, including definitions referenced by full architectures.
   * - ``ImplementationCode``
     - Inspected source for all component definitions in an explicitly supplied
       registry, without constructing those classes or executing adapters.
       One source entry per class is referenced by its implementation IDs.
   * - ``SummarizeEvidence``
     - Explicit model-assisted preparation using a separately supplied
       generative DSPy LM. It is not enabled by default.

Omitting ``middleware`` uses ``ExcludeEvaluated``, ``ContractContext``,
``ObjectiveContext`` and ``TrialHistory(recent=None, include_best=True)`` in that
order. ``None`` includes all completed results; zero disables prompt history.
Supplying a tuple defines the
complete composition; defaults are not silently appended. ``middleware=()``
keeps the required decision contract but adds neither exclusion nor history. To
retain exclusion while hiding scores from the prompt, include ``ExcludeEvaluated``
and use ``TrialHistory(recent=0)``. Exclusion still reads all native completed
trials, so shrinking the prompt window cannot make completed choices eligible.

.. code-block:: python

   from dspy_structure import DecisionSampler
   from dspy_structure.decision import (
       ContractContext, ExcludeEvaluated, ImplementationCode, ObjectiveContext,
       TaskContext, TrialHistory,
   )

   sampler = DecisionSampler(
       lm=decision_lm,
       seed=7,
       middleware=(
           ExcludeEvaluated(),
           ContractContext(),
           ObjectiveContext(
               metric="accuracy", scale=(0, 100),
               description="Percentage of selection examples answered correctly.",
           ),
           TaskContext({"task": "Classify the news article's main event."}),
           TrialHistory(),
           ImplementationCode(registry=registry),
       ),
   )

The library can obtain optimization direction from Optuna. It cannot infer what
a score means, the task's rubric or its scale. Supply those facts explicitly.
Source is cached as preparation material, not as a program result. Unavailable
or bounded source is reported explicitly. A class definition does not reveal all
imports/helpers or recover constructor settings. When several IDs use the same
class with different prompt strings, provide those authored differences through
``ImplementationContext``. Both stages retain the other stage's material, so
source references and authored descriptions can be composed in either order.

``evidence.implementations`` retains each ID's bound settings and a ``source_ref``
when code is enabled. ``evidence.sources`` maps those qualified class names to
typed ``ImplementationSource`` records with ``available``, ``source`` and
``truncated`` fields. Multiple IDs using one class share one source record.
Different bound prompts remain separate per implementation ID; source sharing
does not collapse their identities or behavior.

Complete architectures and choice restriction
---------------------------------------------

Register a complete program as one categorical alternative when no-repeat
selection should apply to complete programs. ``ArchitectureContext`` accepts an
explicit ID-to-component-map catalog. The catalog stays available in
``evidence.architectures`` even as ``call.candidates`` and the native Choice
shrink to the remaining eligible IDs. The complete-architecture examples omit
redundant outer registration descriptions: their native criteria contain ID keys
with null descriptions, referring to the complete shared catalog instead of
repeating architecture definitions. Unique authored descriptions remain supported
and appear once in native criteria. Provide all referenced component definitions
through ``ImplementationContext`` and optionally ``ImplementationCode``.

``ExcludeEvaluated`` acts on one native parameter identity. In a separately
sampled nested space, retiring a parent implementation also retires that branch
even if other child combinations remain unseen. It does not enumerate those
combinations. The complete-architecture examples explicitly declare their finite
catalog instead; ordinary adapters reconstruct a chosen architecture through
``FixedTrial`` replay, using the same nested modules with no second sampler.

A custom restriction stage uses ``call.restrict_choices(ids)``. IDs must form an
ordered subset of the current choices; later stages cannot restore removed IDs.
The helper updates the actual rich Choice output and criteria, while the native
Optuna categorical distribution retains its original domain. Failed or pruned
trials remain eligible because they have no completed evaluation. With one
remaining option, the sampler selects it without a decision-model call. With
none, ``ChoicesExhaustedError`` is raised before inference or construction.

This is a sequential proposal policy, not a concurrent reservation system.
Optuna's explicitly queued/fixed/already supplied parameter values bypass sampler
proposals, and native original-domain singletons need no inference. Exclusion
does not override those explicit native values. Applications should stop when
their completed catalog is covered rather than create an extra exhausted trial.

Writing one small stage
-----------------------

Middleware can be a plain Python callable or an object that composes DSPy
modules. It can update evidence, global instructions, question instructions,
choice descriptions and selection demonstrations. A fresh predictor belongs to
each decision; do not retain it for later trials.

.. code-block:: python

   from dataclasses import replace
   from dspy_structure.decision import DecisionCall, DecisionContext

   def describe_stage(call: DecisionCall, context: DecisionContext) -> DecisionCall:
       predictor = call.predictor
       predictor.signature = predictor.signature.with_instructions(
           predictor.signature.instructions + " Judge complete-program quality."
       )
       evidence = call.evidence.model_copy(update={
           "additional": {
               **call.evidence.additional,
               "current_choice": context.parameter_id,
           },
       })
       return replace(call, evidence=evidence)

The sampler validates the base call before the first stage and every returned
call before the next stage. Only monotonic ordered restriction of the eligible
Choice IDs is allowed. The input contract, selection output kind, native
decision LM and current decision identity remain protected.
Malformed evidence, invalid JSON, forbidden changes and oversized prepared
context fail before native inference or a later summarization stage. Middleware
errors propagate without fallback sampling. ``max_context_chars`` bounds
serialized preparation content before the first stage and after each stage,
in characters; it is not a token count.

Evidence, examples and summaries
--------------------------------

``TrialHistory`` reads native completed trials. ``TrialObservations`` uses the
keys requested by the caller from those records, with ``limit=None`` including
all included historical rows. An objective may write bounded
observations through ``trial.set_user_attr("observations", ...)`` after its
existing evaluation. Failed/pruned trials do not become completed quality
measurements. Repeated selections do not establish that an option is good;
unmeasured alternatives have unknown quality.

``ContractExamples`` adds examples of task/component behavior to evidence.
``Predict.demos`` instead demonstrates the selector's own decision task. Keep
those meanings distinct. The caller chooses eligible examples and provenance;
held-out assessment data must remain outside all preparation stages.

No stage loads evaluation logs, examples, source packages or task data
implicitly. In particular, ``TrialObservations`` does not query MLflow. An
application can retrieve explicitly authorized log material and pass a bounded
snapshot into a custom stage without adding a core tracking dependency.

``SummarizeEvidence`` makes an additional ordinary DSPy call at the point where
it appears in the composition. Its supplied LM must support text generation;
the sampler's native decision LM still returns choice probabilities. The
summary is stored in ``additional["summary"]`` alongside the retained raw
evidence. It does not silently discard canonical fields or promise a shorter
request. Native DSPy tracing records enabled calls.
To summarize implementation code, explicitly choose
``sections=("implementations", "sources")`` so the summarizer receives the
per-ID settings and the referenced class source together. ``"architectures"``
is also an available section when the full program mappings are relevant.
The default remains observations only and invokes no summarizer unless this
stage is explicitly supplied.

For static summaries, explicitly run a summarization module once before
optimization, then pass its output through ``TaskContext`` or
``ImplementationContext``. Dynamic summaries may run per decision when the
application explicitly configures them. No separate pipeline engine or
initialization lifecycle is introduced.

Complete offline lesson
------------------------

.. testcode::

   from examples.decision_middleware import run_example

   result = run_example()
   assert result["trials"] == 3
   assert result["architecture_choices"] == 11
   assert result["unique_architectures"] == 3
   assert result["nested_programs"] >= 1
   assert result["structured_evidence"] is True
   assert result["source_available"] is True
   assert result["unique_sources"] == 4

Run ``python -m examples.decision_middleware`` to inspect the commented source.
The first native decision sees eleven complete architectures and every supplied
component definition. Subsequent decisions exclude completed architectures. The
constructed programs remain nested; there is one sampled root architecture ID
per trial. The lesson is instructional, not a sampler-performance experiment.
All task execution is deterministic and
the final native decision HTTP boundary returns uniform mocked probabilities.
