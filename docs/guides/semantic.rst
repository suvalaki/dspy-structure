A separate semantic probability sampler
=======================================

``DecisionSampler`` is an ordinary native Optuna sampler. Before each structural
categorical suggestion, selection stores JSON contract/candidate metadata in
the native trial's ``construction`` user attribute. The sampler requests rich
DSPy ``Choice`` probability evidence from its own decision LM, validates labels,
finite nonnegative values and positive mass, then performs a weighted draw.
It does not train a policy, generate implementations or choose only the largest
probability. Singleton choices need no decision-model request.

The supplied LM must declare native decision support
(``supports_decision_requests is True``). Ordinary chat LMs are rejected when
the sampler is constructed, before selection. The sampler consumes the native
decision endpoint's distribution; it never asks a chat model to write confidence
numbers and does not implement token-logprob scoring. DSPy's typed ``Choice``
translation builds the native System One request. Task inference can still use a
separate ordinary chat LM.

For example, the cookbook's explicit client settings keep the two protocols
separate:

.. code-block:: python

   from dspy_structure_cookbook.settings import DecisionLMSettings, build_decision_lm

   # This is opt-in live configuration, not executed by this guide.
   # Use an installed local decision model's API identifier here.
   decision_lm = build_decision_lm(DecisionLMSettings(
       model="YOUR_DECISION_MODEL",
       base_url="http://localhost:11434",
       cache=False,
   ))

The decision base is the service origin: DSPy's native transport appends
``/v1/systemone``. It is different from a task chat API base ending in ``/v1``.
Decision settings expose no generation temperature, seed or token limit because
those controls have no System One decision meaning. Client retries and request
timeouts remain explicit.

Each choice prepares a fresh ``dspy.Predict``, active candidate metadata and typed
evidence describing the exact nominal contract and same-trial selections. The
native question lists eligible IDs; candidate metadata is not repeated inside
the evidence. Generic component criteria describe their implementations and
direct children once. Complete architectures instead refer to the full shared
architecture/component catalogs; the examples omit redundant outer descriptions,
giving null native criteria. Unique authored descriptions remain supported.
The default middleware first excludes choices already completed for the current
parameter, then adds contract/objective context and all completed native trials.
History records whole
configurations and objective values. ``TrialObservations`` optionally selects
observation keys explicitly recorded by the objective; native ``Evaluate`` does
not automatically publish per-example evidence for the sampler. Constructor
values and resources remain excluded.

Middleware accepts ``(DecisionCall, DecisionContext)`` and returns a prepared
call. It can modify structured input evidence, signature instructions, question
instructions, option descriptions and selection demonstrations. DSPy handles
native translation without a custom decision-adapter subclass. The sampler
validates that candidate IDs remain an ordered subset of the original choices,
and that the output kind, input contract and LM remain unchanged.
The serialized context bound measures characters, not tokens. See
:doc:`middleware` for the packaged stages and complete commented lesson.
For an interchangeable ensemble sampler over presentation orders, or a custom
native ``predictor_factory``, see :doc:`decision_ensemble`.

.. code-block:: python

   from dspy_structure.decision import (
       ContractContext, ExcludeEvaluated, ObjectiveContext, TaskContext, TrialHistory,
   )

   sampler = DecisionSampler(
       lm=decision_lm,
       seed=7,
       middleware=(
           ExcludeEvaluated(),
           ContractContext(),
           ObjectiveContext(metric="accuracy", scale=(0, 100)),
           TaskContext({"task": "Select a program for the supplied validation objective."}),
           TrialHistory(),
       ),
   )
   study = optuna.create_study(direction="maximize", sampler=sampler)

Supplying middleware replaces the complete default composition. Use
``middleware=()`` for required evidence without enrichment or choice exclusion,
or retain the other stages and set ``TrialHistory(recent=0)`` for a history
ablation that still excludes completed choices. Positive history windows are
explicit opt-ins. The former
``context=`` callback and sampler-level ``history=`` arguments are deleted, with
no aliases. Keep held-out examples outside preparation.

For independently sampled nested parameters, completed-choice exclusion can
retire a parent branch before all its child combinations are visited. The
comparison lessons explicitly register complete architecture IDs as one fixed
root domain, with ``ArchitectureContext`` supplying their nested definitions.
Their constructor adapters replay fixed nested choices without another sampling
step. Native Random/TPE retain repeated proposals, so this comparison includes
the decision-only no-repeat policy. See :doc:`middleware` for its exact scope,
including Optuna's bypass of sampling for forced or queued values.

For ordinary nested construction, all direct sibling IDs are selected before
parent adapter dispatch. Thus
same-trial selections can include an already selected sibling while a descendant
is sampled. Component adapters execute only after the complete active structural selection
and dispatch pass; selector evidence includes no constructor argument values or
constructed module state.

The application can attach diagnostics after constructing a trial's program:

.. code-block:: python

   program = registry.build(RootSignature, trial)
   trial.set_user_attr("decision_probabilities", sampler.decisions.pop(trial.number, {}))
   trial.set_user_attr("observations", {"quality_percent": measured_quality})

``decisions`` is diagnostic data indexed by trial number and parameter. Draining
it into native trial attributes makes retention application-owned. The program
contains no sampler. The decision LM's lifetime is also caller-owned; close it
when the study is finished. Keep task and decision LMs independent.

Offline provider-boundary lesson
--------------------------------

.. testcode::

   from examples.nested import Task, architecture_catalog, make_architecture_registry
   from examples.offline_provider import offline_decision_lm
   from dspy_structure import DecisionSampler

   with offline_decision_lm() as (decision_lm, requests):
       assert decision_lm.supports_decision_requests is True
       sampler = DecisionSampler(lm=decision_lm, seed=0)
       study = optuna.create_study(direction="maximize", sampler=sampler)
       registry = make_architecture_registry()
       trial = study.ask()
       program = registry.build(Task, trial, base=0)
       study.tell(trial, float(program(x=2).y == 9))
       assert sampler.decision_calls >= 1
       assert len(requests) == sampler.decision_calls
       assert sampler.decisions[trial.number]["root"]["selected"] in architecture_catalog()

Only the final HTTP boundary is mocked, and it refuses requests outside
``/v1/systemone``. Native DSPy LM, decision translation, rich Choice, probability
validation and Optuna sampling execute. The fake probabilities are
uniform and ignore context, so this validates no semantic quality claim. Run
``python -m examples.semantic`` for the complete bounded lesson.

Named lazy dependency providers make no categorical suggestions and add no
selector calls. Shared resource values, provider settings and caches are not
automatically published as semantic evidence. They are construction inputs whose
lifetimes and costs remain application-owned.
