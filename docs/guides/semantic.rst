A separate semantic probability sampler
=======================================

``DecisionSampler`` is an ordinary native Optuna sampler. Before each structural
categorical suggestion, selection stores JSON contract/candidate metadata in
the native trial's ``construction`` user attribute. The sampler requests rich
DSPy ``Choice`` probability evidence from its own decision LM, validates labels,
finite nonnegative values and positive mass, then performs a weighted draw.
It does not train a policy, generate implementations or choose only the largest
probability. Singleton choices need no decision-model request.

The default payload includes the exact nominal signature's name, instructions,
field names/types/roles/descriptions, eligible IDs/descriptions, same-trial
selections and recent completed native trial history. History includes parameter
maps, objectives and ``observations`` supplied explicitly by the objective.
Native ``Evaluate`` does not automatically publish per-example outputs/traces.
Raw constructor values are not included by construction.

Use ``history=0`` for a no-history ablation. An ordinary JSON context callback can
add explicit task descriptions or public selection examples, or record the
payload. Keep held-out data outside that callback. It cannot change mandatory
choice metadata, trial identity or prior selections. The JSON size bound is in
characters, not tokens.

.. code-block:: python

   sampler = DecisionSampler(
       lm=decision_lm,
       seed=7,
       history=4,
       context=lambda payload: {**payload, "task": "Select a program for the supplied validation objective."},
   )
   study = optuna.create_study(direction="maximize", sampler=sampler)

All direct sibling IDs are selected before parent adapter dispatch. Thus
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

   from examples.nested import Task, make_registry
   from examples.offline_provider import offline_decision_lm
   from dspy_structure import DecisionSampler

   with offline_decision_lm() as (decision_lm, requests):
       sampler = DecisionSampler(lm=decision_lm, seed=0)
       study = optuna.create_study(direction="maximize", sampler=sampler)
       registry = make_registry()
       trial = study.ask()
       program = registry.build(Task, trial, base=0)
       study.tell(trial, float(program(x=2).y == 9))
       assert sampler.decision_calls >= 1
       assert len(requests) == sampler.decision_calls
       assert sampler.decisions[trial.number]["root"]["selected"] in {"identity", "double", "staged"}

Only the final HTTP boundary is mocked. Native DSPy LM, adapter, rich Choice,
probability validation and Optuna sampling execute. The fake probabilities are
uniform and ignore context, so this validates no semantic quality claim. Run
``python -m examples.semantic`` for the complete bounded lesson.

Named lazy dependency providers make no categorical suggestions and add no
selector calls. Shared resource values, provider settings and caches are not
automatically published as semantic evidence. They are construction inputs whose
lifetimes and costs remain application-owned.
