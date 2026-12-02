Preparing decision calls with middleware
========================================

Read :doc:`semantic` first. ``DecisionSampler`` prepares a fresh DSPy decision
call before each nonsingleton structural choice, including nested choices.
Middleware changes the evidence and question presented to the decision model;
it does not change the registered search space or execute task evaluations.

The core library provides these interfaces in ``dspy_structure.decision``.
``DecisionCall`` groups a native ``dspy.Predict`` instance and typed
``DecisionEvidence``. ``DecisionContext`` is a detached optimization-state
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
   * - ``ContractContext``
     - Contract fields, declared child contracts, eligible descriptions and
       available same-trial selections. Descriptions also populate native choice
       criteria.
   * - ``ObjectiveContext``
     - Native study direction and selection wording, with explicit optional
       metric name, scale and interpretation supplied by the application.
   * - ``TrialHistory``
     - Bounded recent completed trials and optionally an older best completed
       trial. A full configuration's score is not a causal score for each child.
   * - ``TaskContext``
     - Explicit application task/rubric information.
   * - ``ContractExamples``
     - Bounded input/output examples selected by the current contract.
   * - ``TrialObservations``
     - Explicitly selected observation keys from the historical trial records.
   * - ``ImplementationContext``
     - Authored details indexed by implementation ID, such as bound prompt text.
   * - ``ImplementationCode``
     - Inspected source for the eligible classes in an explicitly supplied
       registry, without constructing those classes or executing adapters.
   * - ``SummarizeEvidence``
     - Explicit model-assisted preparation using a separately supplied
       generative DSPy LM. It is not enabled by default.

Omitting ``middleware`` uses ``ContractContext``, ``ObjectiveContext`` and
``TrialHistory(recent=20, include_best=True)``. Supplying a tuple defines the
complete composition; defaults are not silently appended. ``middleware=()``
keeps the required decision contract but adds no default history. To retain
the other default stages while disabling history, use ``TrialHistory(recent=0)``.

.. code-block:: python

   from dspy_structure import DecisionSampler
   from dspy_structure.decision import (
       ContractContext, ImplementationCode, ObjectiveContext,
       TaskContext, TrialHistory,
   )

   sampler = DecisionSampler(
       lm=decision_lm,
       seed=7,
       middleware=(
           ContractContext(),
           ObjectiveContext(
               metric="accuracy", scale=(0, 100),
               description="Percentage of selection examples answered correctly.",
           ),
           TaskContext({"task": "Classify the news article's main event."}),
           TrialHistory(recent=20, include_best=True),
           ImplementationCode(registry=registry),
       ),
   )

The library can obtain optimization direction from Optuna. It cannot infer what
a score means, the task's rubric or its scale. Supply those facts explicitly.
Source is cached as preparation material, not as a program result. Unavailable
or bounded source is reported explicitly. A class definition does not reveal all
imports/helpers or recover constructor settings. When several IDs use the same
class with different prompt strings, provide those authored differences through
``ImplementationContext``. Both stages retain the other stage's per-ID material,
so source and authored descriptions can be composed in either order.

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
call before the next stage. Eligible IDs, nominal input/output
contracts, native decision LM and current decision identity remain protected.
Malformed evidence, invalid JSON, forbidden changes and oversized prepared
context fail before native inference or a later summarization stage. Middleware
errors propagate without fallback sampling. ``max_context_chars`` bounds
serialized preparation content before the first stage and after each stage,
in characters; it is not a token count.

Evidence, examples and summaries
--------------------------------

``TrialHistory`` reads native completed trials. ``TrialObservations`` uses the
keys requested by the caller from those records. An objective may write bounded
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
   assert result["nested_decisions"] >= 2
   assert result["structured_evidence"] is True
   assert result["source_available"] is True

Run ``python -m examples.decision_middleware`` to inspect the commented source.
The lesson fixes its first parent choice to guarantee nested child decisions,
then performs ordinary native sampling. That initialization is instructional,
not a sampler-performance experiment. All task execution is deterministic and
the final native decision HTTP boundary returns uniform mocked probabilities.
